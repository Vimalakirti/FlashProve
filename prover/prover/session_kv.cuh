// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// Chunked sessions with KV tables (docs/chunked-sessions-design.md, 3.3.2; milestone 5b): under
// -session and a parameter file with a line lP, each chunk k commits to a KV table of its own keys
// and values before its first chain, its attention sub-proofs tie their keys and values to that
// table (prover/attn/front.cuh, the tie), and the claims that the ties leave are settled at the
// session's close, as LIN settles the claims on the weight table (blocks/frame/session_kv.h).
// Files: a chunk's proof file is blocks/frame/session_kv.h's chunk file; the session's file
// `session` goes to the -out folder at the close.
//
// The KV table's matrix: rows (x L + l) Gk + hk, x = 0 for keys (as qa holds them), 1 for values,
// layer l, key-value head hk; columns t 2^ldh + ch. Entries are the 16-bit integers of Ak and Av.
//
// Limits of this milestone: a chunk reads its own KV table only (KvMatrix::prefix_claims 0; the
// prefix attention of milestone 5c-2 reads earlier ones); the KV table is committed on the CPU
// (IndexCpu); its forward pass runs a second time (once here, once in the proof) and needs the
// weights on the GPU (no -memory streaming of rest-by-turns); no -overlap. None of this is proved in
// Lean (docs/chunked-sessions-design.md).
#pragma once
#include "frame/session_kv.h"
#include "frame/session_kv_cpu.h"
#include "prover/prover.h"

// The forward pass of the chunk in slot s, group by group, without a proof; then its KV table.
// Every group's keys and values go to the host. Call it before begin_request(s), which runs the
// forward pass again and wipes the working memory first. Returns 0, or 2 if the configuration
// cannot hold the chunk.
inline int Prover::session_kv_table(Slot &s) {
  const blk::SessionConfigured &sf = *session_frame;
  const int k = (int)kv_tables.size();
  if ((unsigned)k >= sf.most_chunks()) {
    printf("refused (cp-session): the session's configuration holds %u chunks\n", sf.most_chunks());
    return 2;
  }
  if (weight_stream.ends_by_turns) {
    printf("refused (cp-session): -memory rest-by-turns is not supported with KV tables\n");
    return 2;
  }
  const blk::LinShape &KS = sf.kv().lin.S;
  const int L = NGr * Lam;
  auto t = std::make_unique<KvTable>();
  t->M.rows = (blk::u64)2 * L * Gk, t->M.columns = (blk::u64)1 << (lt + ldh);
  t->M.a.assign(t->M.rows * t->M.columns, blk::F::zero());
  t->kx.assign((size_t)L * NT * dkv, 0), t->v.assign((size_t)L * NT * dkv, 0);
  CK(cudaMemcpy(tokd, s.tokens.data(), ((size_t)NT + 2) * 4, cudaMemcpyHostToDevice));
  for (auto &K : FK) K.g.raise_flags_in(errf);
  std::vector<i16> hk((size_t)Lam * NT * dkv), hv((size_t)Lam * NT * dkv);
  for (int g = 0; g < NGr; g++) {
    if (weights_ready) weights_ready(g);
    Fork &K = FK[g];
    fork_memory.run_begin(g);
    for (const ForkMemory::Write &w : fork_memory.shared_writes)
      CK(w.copy_of ? cudaMemcpyAsync(fork_memory.slab + w.offset, w.copy_of, w.bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread)
                   : cudaMemsetAsync(fork_memory.slab + w.offset, w.value, w.bytes, cudaStreamPerThread));
    if (g == 0)
      weights->embed(tokd, NT, xl, K.g.xs(0), XBv[0]);
    else
      CK(cudaMemcpyAsync(K.g.xs(0), xin[g], (size_t)d * NT * sizeof(ResidualInt), cudaMemcpyDeviceToDevice));
    session_prefix_load(g);
    K.g.forward(1);
    // This turn runs the group's forward computation and no row passes: the weight stream's order
    // of uses (start(), weight_stream.cuh) has the row passes' uses next, so they are passed by
    // here. Without it a model of two or more layer groups stops at the next group's first use.
    weight_stream.row_passes_passed_by(g);
    fork_memory.arena_idle();
    CK(cudaMemcpyAsync(xin[g + 1], K.g.xs(NW * Lam), (size_t)d * NT * sizeof(ResidualInt), cudaMemcpyDeviceToDevice));
    for (int lam = 0; lam < Lam; lam++) {
      k_c2t<<<grid_blocks((size_t)NT * dkv), 256>>>(K.g.qcell(1, 0, lam), K.g.qlst(1), NT, dkv, Ak + (size_t)lam * NT * dkv);
      k_c2t<<<grid_blocks((size_t)NT * dkv), 256>>>(K.g.qcell(2, 0, lam), K.g.qlst(2), NT, dkv, Av + (size_t)lam * NT * dkv);
    }
    CK(cudaGetLastError());
    CK(cudaMemcpy(hk.data(), Ak, hk.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), Av, hv.size() * 2, cudaMemcpyDeviceToHost));
    if (weights_done) {
      last_of_wave = true;
      if (experts_done) experts_done(g);
      weights_done(g);
    }
    // Kept for later chunks' prefix (session_prefix_load), layer g Lam + lam at [(g Lam + lam) T + t] dkv.
    std::copy(hk.begin(), hk.end(), t->kx.begin() + (size_t)g * Lam * NT * dkv);
    std::copy(hv.begin(), hv.end(), t->v.begin() + (size_t)g * Lam * NT * dkv);
    // X_x[lam][t][hk dh + ch] -> row (x L + g Lam + lam) Gk + hk, column t 2^ldh + ch.
    for (int x = 0; x < 2; x++) {
      const std::vector<i16> &X = x ? hv : hk;
      for (int lam = 0; lam < Lam; lam++)
        for (int h = 0; h < Gk; h++) {
          const blk::u64 row = ((blk::u64)x * L + (blk::u64)g * Lam + lam) * Gk + h;
          blk::F *out = t->M.a.data() + row * t->M.columns;
          for (int tk = 0; tk < NT; tk++)
            for (int ch = 0; ch < dh; ch++) {
              const i16 v = X[((size_t)lam * NT + tk) * dkv + (size_t)h * dh + ch];
              out[((size_t)tk << ldh) + ch] = blk::from_i64((blk::i64)v);
            }
        }
    }
  }
  explicit_bzero(hk.data(), hk.size() * 2), explicit_bzero(hv.data(), hv.size() * 2);
  CK(cudaMemset(Ak, 0, hk.size() * 2));
  CK(cudaMemset(Av, 0, hv.size() * 2));
  CK(cudaMemset(errf, 0, 4));
  // The commitment, on the CPU. The batch's generator draws its random tails, pads and salts.
  const double t0 = epoch();
  t->index = std::make_unique<blk::IndexCpu>(KS.fold.index, blk::kv_table_rows(KS, t->M), *batch.coins, frame->fixed().configuration);
  const blk::IndexKey key = t->index->key();
  t->name = blk::IndexName{key.commitment(), key.rec};
  {
    blk::Writer w;
    blk::write_head(w, blk::TAG_CHUNK, batch.leaf);
    blk::write_kv_name(w, key.root, key.rec);
    t->head = w.bytes();
  }
  if (!blk::lin_begin(*t->index, KS, t->begun)) {
    printf("internal error: a KV table bears no test\n");
    exit(4);
  }
  t->binding = std::make_unique<blk::LinBinding>(blk::kv_binding_shape(sf), frame->fixed().configuration, *batch.coins);
  kv_names.push_back(t->name);
  kv_tables.push_back(std::move(t));
  s.part.chunk = k;
  if (args.measure) (void)closed_front.say_closed("measure: session chunk %d: its KV table (%llu x %llu) committed in %.3f s\n", k,
                                                  (unsigned long long)kv_tables.back()->M.rows, (unsigned long long)kv_tables.back()->M.columns, epoch() - t0);
  return 0;
}

// The pending row that attention sub-proof g's tie leaves on the chunk's KV table:
//   < Gamma (x) eq(psi, .), KV > + beta c = fv + beta c,
// Gamma[(x L + g Lam + lam) Gk + hk] = rho[x Lam + lam] eq(pt, rm) eq(zg, hk), psi[i] = rm[lk - 1 - i].
// verifier/src/vf_segments.inc, tiePendingH, builds the same row.
inline blk::TensorRow session_tie_row(const blk::LinShape &S, const AFront::TieHost &h, blk::MaskSlot &&c, int g, int L, int Lam, int Gk) {
  auto el = [](const T &x) {
    blk::E e;
    for (int k = 0; k < EDEG; k++) e.c[k].v = coord(x, k);
    return e;
  };
  const blk::E ka = el(h.ka);
  std::vector<blk::Tensor> gs;
  for (int x = 0; x < 2; x++) {
    auto values = std::make_shared<std::vector<blk::E>>((size_t)Lam * Gk);
    for (int lam = 0; lam < Lam; lam++)
      for (int hk = 0; hk < Gk; hk++) (*values)[(size_t)lam * Gk + hk] = el(h.rho.at((size_t)x * Lam + lam)) * ka * el(h.eg.at((size_t)hk));
    std::vector<blk::Tensor> part = blk::member_weights_on_rows(S, ((blk::u64)x * L + (blk::u64)g * Lam) * Gk, std::move(values));
    gs.insert(gs.end(), part.begin(), part.end());
  }
  const size_t lk = h.rm.size();
  std::vector<blk::E> psi(lk);
  for (size_t i = 0; i < lk; i++) psi[i] = el(h.rm[lk - 1 - i]);
  const blk::E beta = el(h.beta);
  return blk::member_pending_row(std::move(gs), std::move(psi), std::move(c), beta, el(h.fv) + beta * el(h.c));
}

// The pending row that attention sub-proof g's merge of step 7b leaves on an earlier chunk's table
// (milestone 5c-2): Gamma[(x_n L + g Lam + lam) Gk + hk] summed over the points n of kind x_n:
// rho[n Lam + lam] eps[n] eg[n G + hk], eps[n] = eq(col_n, rm). vf_segments.inc, prefixPendingH.
inline blk::TensorRow session_prefix_row(const blk::LinShape &S, const AFront::PrefixHost &h, blk::MaskSlot &&c, int g, int L, int Lam, int Gk) {
  auto el = [](const T &x) {
    blk::E e;
    for (int k = 0; k < EDEG; k++) e.c[k].v = coord(x, k);
    return e;
  };
  const size_t np = h.x.size();
  std::vector<std::vector<blk::E>> v(2, std::vector<blk::E>((size_t)Lam * Gk, blk::E::zero()));
  for (size_t n = 0; n < np; n++)
    for (int lam = 0; lam < Lam; lam++)
      for (int hk = 0; hk < Gk; hk++) {
        blk::E &o = v[(size_t)h.x[n]][(size_t)lam * Gk + hk];
        o = o + el(h.rho.at(n * Lam + lam)) * el(h.eps.at(n)) * el(h.eg.at(n * Gk + hk));
      }
  std::vector<blk::Tensor> gs;
  for (int x = 0; x < 2; x++) {
    auto values = std::make_shared<std::vector<blk::E>>(std::move(v[(size_t)x]));
    std::vector<blk::Tensor> part = blk::member_weights_on_rows(S, ((blk::u64)x * L + (blk::u64)g * Lam) * Gk, std::move(values));
    gs.insert(gs.end(), part.begin(), part.end());
  }
  const size_t lk = h.rm.size();
  std::vector<blk::E> psi(lk);
  for (size_t i = 0; i < lk; i++) psi[i] = el(h.rm[lk - 1 - i]);
  const blk::E beta = el(h.beta);
  return blk::member_pending_row(std::move(gs), std::move(psi), std::move(c), beta, el(h.fv) + beta * el(h.c));
}

// At the end of a chunk's first chain, behind the rows on the weight table: on each KV table t <= k
// that chunk k reads, its attention sub-proofs' rows (merges for t < k, ties for t = k) and the first
// part of LIN on that table.
inline void Prover::session_member_kv(Slot &s) {
  ChainRun &run = *chain.request;
  blk::ProverContext &P = run.context();
  const int k = s.part.chunk;
  BLK_REQUIRE(s.part.kv_lin.size() == (size_t)k + 1, "the chunk's end: not one LIN instance for each KV table it reads");
  BLK_REQUIRE(run.kv_slots().size() == (size_t)k + 1, "the chunk's end: not one list of KV mask entries for each table it reads");
  s.part.kv_first.clear();
  for (int t = 0; t <= k; t++) {
    const blk::LinShape &KS = run.channel().get(s.part.kv_lin[(size_t)t].shape);
    std::vector<blk::MaskSlot> &slots = run.kv_slots()[(size_t)t];
    BLK_REQUIRE(slots.size() == (size_t)NGr, "the chunk's end: not one KV mask entry per attention sub-proof on a table");
    std::vector<blk::TensorRow> rows;
    for (int g = 0; g < NGr; g++) {
      if (t < k) {
        AFront::PrefixHost &h = prefix_hosts.at((size_t)g).at((size_t)t);
        rows.push_back(session_prefix_row(KS, h, std::move(slots[(size_t)g]), g, NGr * Lam, Lam, Gk));
        h.wipe();
      } else {
        AFront::TieHost &h = tie_hosts.at((size_t)g);
        rows.push_back(session_tie_row(KS, h, std::move(slots[(size_t)g]), g, NGr * Lam, Lam, Gk));
        h.wipe();
      }
    }
    blk::KvHeavyCpu heavy(KS, kv_tables.at((size_t)t)->M);
    // With a joint test (blk::kv_joint()) the later tables' claims join the first table's own group.
    const blk::GroupId into = blk::kv_joint(session_frame->kv(), (unsigned)k) && t ? s.part.kv_first[0].own : blk::NONE_ID;
    s.part.kv_first.push_back(blk::member_first_prove(P, s.part.kv_lin[(size_t)t], run.frame().at_start().at(1 + (size_t)t), std::move(rows), heavy, into));
  }
  run.kv_slots().clear();
}

// The batch's second chains as a session's chunks have them (blocks/frame/session_kv.h).
inline void Prover::session_binds(BatchBinds &binds, const blk::IndexName *table) {
  const blk::SessionConfigured *sf = session_frame.get();
  binds.shared = [sf, table](blk::Binder &b, const blk::LinBindingRoot &root) { return blk::bind_session_weight_shared(b, *sf, *table, root); };
  binds.second_label = blk::LABEL_CHUNK_SECOND_CHAIN;
  binds.second_plan = [sf](const RequestPart &r) -> const blk::Planned & { return sf->chunk((unsigned)r.chunk).second; };
  binds.second_of = [this, sf](blk::Binder &b, const RequestPart &r, const blk::Sealed &shared) {
    std::vector<blk::Sealed> seals;
    if (blk::kv_one_shared_chain(sf->kv()))
      seals.push_back(kv_tables.at(0)->seal);  // the one shared chain of all tables
    else
      for (int t = 0; t <= r.chunk; t++) seals.push_back(kv_tables.at((size_t)t)->seal);
    blk::bind_chunk_second(b, *sf, r.seal, shared, seals);
  };
  binds.second_more = [this, sf](blk::ProverContext &P, RequestPart &r) {
    const blk::u64 jm = blk::kv_joint(sf->kv(), (unsigned)r.chunk);
    std::vector<blk::LinFirst *> firsts;
    for (int t = 0; t <= r.chunk; t++) {
      KvTable &q = *kv_tables.at((size_t)t);
      blk::ProverContext &shared_P = blk::kv_one_shared_chain(sf->kv()) ? *kv_tables.at(0)->P : *q.P;
      const blk::LinSecond x = blk::lin_second_prove(P, r.kv_lin.at((size_t)t), r.kv_first.at((size_t)t), shared_P, q.shared);
      if (jm)
        firsts.push_back(&r.kv_first.at((size_t)t));
      else
        blk::lin_second_tests_prove(P, r.kv_lin.at((size_t)t), r.kv_first.at((size_t)t), x);
    }
    // One proximity test for the chunk's claims on all the tables that it reads.
    if (jm) blk::lin_joint_tests_prove(P, sf->kv().lin.test_joint[jm], sf->kv().lin.S.choice, firsts);
  };
}

// At the session's close, after every chunk's first chain: each KV table's binding tree (chunk k at
// place k) and shared chain. The session's file: header | the weight table's shared chain (once for
// all chunks, not in their files) | these chains (session_file_bytes()).
inline int Prover::session_kv_close() {
  const blk::SessionConfigured &sf = *session_frame;
  const double t0 = epoch();
  blk::Writer sfile;  // the KV shared chains; end_the_batch() puts the header and the weight table's shared chain before them
  const size_t J = kv_tables.size();
  double work_s = 0;  // seconds in the proof-of-work search, for -measure
  unsigned work_rounds = 0;
  for (size_t k = 0; k < J; k++)
    if (batch.slot[k].part.chunk != (int)k) {
      printf("internal error: slot %zu does not hold chunk %zu\n", k, k);
      exit(4);
    }
  // Table k is read by chunks k .. J - 1, each at its own place.
  for (size_t k = 0; k < J; k++)
    for (size_t r = k; r < J; r++) kv_tables[k]->binding->put(r, batch.slot[r].part.seal.digest());
  // Proof of work on the batch's GPU engine, as the weight table's chains do (prover/prover/isk.cuh).
  blk::EngineGpu *const engine = opening_of_the_batch->engine.get();
  auto search = [engine, &work_s, &work_rounds](const blk::ChainPrefix &p, unsigned bits) {
    const double w0 = epoch();
    const auto nonce = engine->search_nonce(p, bits);
    work_s += epoch() - w0, work_rounds++;
    return nonce;
  };
  // With the joint tests: one shared chain for all tables, held by table 0, and one proximity test
  // on their folded rows (blocks/frame/session_kv.h, kv_one_shared_chain()).
  const bool one_chain = blk::kv_one_shared_chain(sf.kv());
  if (one_chain) {
    KvTable &q = *kv_tables[0];
    std::vector<blk::IndexName> names;
    std::vector<blk::LinBindingRoot> roots;
    for (size_t k = 0; k < J; k++) names.push_back(kv_tables[k]->name), roots.push_back(kv_tables[k]->binding->root());
    blk::Public<std::vector<blk::IoppStage>> test;
    q.b = std::make_unique<blk::Binder>(blk::LABEL_KV_SHARED_CHAIN, sf.kv_shared_of(J));
    const std::vector<blk::LinPublic> xs = blk::bind_kv_shared_all(*q.b, sf, names, roots, test);
    q.chn = std::make_unique<blk::ProverRounds>(*q.b, blk::Digest{}, sfile, search);
    q.P = std::make_unique<blk::ProverContext>(xs[0].codes, *q.chn, *engine, *batch.coins);
    std::vector<blk::LinShared *> all;
    for (size_t k = 0; k < J; k++) {
      KvTable &t = *kv_tables[k];
      blk::lin_shared_prove(*q.P, xs[k], blk::TableTest::ONE_TIME, *t.index, std::move(t.begun), t.shared, k ? q.shared.group_u : blk::NONE_ID);
      all.push_back(&t.shared);
    }
    blk::lin_shared_joint_tests_prove(*q.P, q.P->ch.get(test), sf.kv().lin.S.choice, all);
    BLK_REQUIRE(q.chn->seal(blk::R_SEAL, q.seal), "a prover's channel does not refuse");
    q.chn->finish_inside_a_file();
  }
  for (size_t k = 0; k < J && !one_chain; k++) {
    KvTable &t = *kv_tables[k];
    t.b = std::make_unique<blk::Binder>(blk::LABEL_KV_SHARED_CHAIN, sf.kv_shared());
    const blk::LinPublic x = blk::bind_kv_shared(*t.b, sf, t.name, t.binding->root());
    t.chn = std::make_unique<blk::ProverRounds>(*t.b, blk::Digest{}, sfile, search);
    t.P = std::make_unique<blk::ProverContext>(x.codes, *t.chn, *opening_of_the_batch->engine, *batch.coins);
    blk::lin_shared_prove(*t.P, x, blk::TableTest::ONE_TIME, *t.index, std::move(t.begun), t.shared);
    blk::lin_shared_tests_prove(*t.P, x, t.shared);
    BLK_REQUIRE(t.chn->seal(blk::R_SEAL, t.seal), "a prover's channel does not refuse");
    t.chn->finish_inside_a_file();
  }
  // Chunk r's paths: in each table t <= r that it reads, in that order.
  for (size_t r = 0; r < J; r++) {
    blk::Writer path;
    for (size_t t = 0; t <= r; t++) kv_tables[t]->binding->write_path(path, r);
    batch.slot[r].part.kv_path = path.bytes();
  }
  session_file = sfile.bytes();
  if (args.measure)
    (void)closed_front.say_closed("measure: session close: %zu KV shared chains in %.3f s (of it %.3f s in %u proof-of-work searches), their bytes %zu\n", kv_tables.size(), epoch() - t0, work_s,
                                  work_rounds, session_file.size());
  return 0;
}

// The session's file (blocks/frame/session_kv.h): header, the weight table's shared chain, the KV
// tables' shared chains.
inline std::vector<blk::u8> Prover::session_file_bytes(const std::vector<blk::u8> &weight_shared) const {
  blk::Writer w;
  blk::write_head(w, blk::TAG_SESSION);
  w.put_bytes(weight_shared.data(), weight_shared.size());
  w.put_bytes(session_file.data(), session_file.size());
  return w.bytes();
}

// A chunk's tables and trees on the batch's engine go to host memory once its first chain has ended
// (EngineGpu::park()): a session then holds one chunk's in GPU memory, not every chunk's until the
// close. `again`: after its second chain, for what that chain left. The close brings them back,
// chunk by chunk, before each second chain (session_unpark()).
inline void Prover::session_park(RequestPart &r, bool again) {
  if (!session_frame || !opening_of_the_batch || !opening_of_the_batch->engine) return;
  blk::EngineGpu &e = *opening_of_the_batch->engine;
  if (!again) {
    const blk::EngineGpu::Mark m = e.mark();
    r.park_to[0] = m.tables, r.park_to[1] = m.trees;
  }
  const double t0 = epoch();
  // Again, in the close after the chunk's second chain: nothing reads its state any more, so it is
  // freed, not copied (`let_go` then drops its context).
  const size_t bytes = e.park(blk::EngineGpu::Mark{r.park_from[0], r.park_from[1]}, blk::EngineGpu::Mark{r.park_to[0], r.park_to[1]}, !again);
  // After a first chain the next chunk's sub-proofs need the memory; in the close, the next slot's
  // unpark reuses the pool's memory, and session_trim() returns it once after the last slot.
  if (!again) e.release_work_space();
  r.parked = true;
  if (args.measure && !again)
    (void)closed_front.say_closed("measure: session chunk %d: %.3f GB of its proof's state moved to host memory in %.3f s\n", r.chunk, bytes / 1e9, epoch() - t0);
}
inline void Prover::session_trim() {
  if (session_frame && opening_of_the_batch && opening_of_the_batch->engine) opening_of_the_batch->engine->release_work_space();
}
inline void Prover::session_unpark(RequestPart &r) {
  if (!session_frame || !r.parked || !opening_of_the_batch || !opening_of_the_batch->engine) return;
  opening_of_the_batch->engine->unpark(blk::EngineGpu::Mark{r.park_from[0], r.park_from[1]}, blk::EngineGpu::Mark{r.park_to[0], r.park_to[1]});
  r.parked = false;
}

// Frees the KV tables at the batch's end; zeroes their matrices.
inline void Prover::session_kv_end() {
  for (auto &t : kv_tables) {
    if (t->P || (!kv_tables.empty() && kv_tables[0]->P && blk::kv_one_shared_chain(session_frame->kv())))
      blk::lin_release(t->P ? *t->P : *kv_tables[0]->P, t->shared);
    t->M.wipe();
    if (!t->kx.empty()) explicit_bzero(t->kx.data(), t->kx.size() * 2);
    if (!t->v.empty()) explicit_bzero(t->v.data(), t->v.size() * 2);
  }
  session_chunk = 0;
  // The tables' CPU indexes hold their encoded rows (gigabytes a table at T = 1024): their wipe
  // (~IndexCpu()) and their memory's return run on a thread of their own, not before the proofs'
  // release. Nothing else reads them.
  kv_freeing.join();
  kv_freeing.thread = std::thread([gone = std::move(kv_tables)]() mutable { gone.clear(); });
  kv_tables.clear(), kv_names.clear();
  if (!session_file.empty()) explicit_bzero(session_file.data(), session_file.size());
  session_file.clear();
}

// Switches the attention sub-proofs to those of chunk k (p0 = k T): AG, and, unless only the chain
// is planned (configure_session()'s before_chunk), the attention links' first moments and the chunk's
// first message (one index-mask message per KV table it reads). session_prefix_load() sets RoPE.
inline void Prover::session_use_chunk(int k, bool for_planning) {
  if (k < 0 || (size_t)k >= AGv.size()) {
    printf("internal error: a session's chunk %d has no attention sub-proofs\n", k);
    exit(4);
  }
  session_chunk = k;
  AG = AGv[(size_t)k];
  if (for_planning) return;
  for (int g = 0; g < NGr; g++) {
    AForkHid &Hd = *AG[g].o;
    chain_first_moment(chain.attention(g), "A" + std::to_string(g), (u32)(2 + NGr + g), Hd.HT, Hd.slot_pads(), Hd.door.ns);
  }
  chain.fixed.shape.at_start = session_frame->chunk((unsigned)k).shape.at_start;
}

// Group g's RoPE tables and prefix for the current chunk k: the keys and values of chunks 0 .. k - 1
// at positions 0 .. p0 - 1 (p0 = k T), 0 above, as [lam][PR][dkv] on the GPU, with their limb planes;
// the attention sub-proof and the forward pass's attention output then read them.
inline void Prover::session_prefix_load(int g) {
  const int k = session_chunk, PR = 1 << (int)policy.value("lP");
  AForkHid &Hd = *AG[g].o;
  Fork &K = FK[g];
  // RoPE at the chunk's positions p0 .. p0 + T - 1. The tables lie in memory whose set-up contents
  // ForkMemory writes again before a run (positions 0 .. T - 1): call this after those writes.
  K.g.rope_tables((double)(policy["theta0_lo"] | ((u64)policy["theta0_hi"] << 32)), k * NT);
  if (k == 0) {
    Hd.A.kP = nullptr, Hd.A.vP = nullptr;
    Hd.A.rgR.K0 = Hd.A.rgR.K1 = Hd.A.rgR.vt = nullptr;
    K.g.attention = nullptr;
    return;
  }
  if ((size_t)k > kv_tables.size() || k * NT > PR) {
    printf("internal error: chunk %d reads %zu earlier KV tables\n", k, kv_tables.size());
    exit(4);
  }
  const size_t n = (size_t)Lam * PR * dkv, row = (size_t)NT * dkv;
  std::vector<i16> hk(n, 0), hv(n, 0);
  for (int lam = 0; lam < Lam; lam++)
    for (int t = 0; t < k; t++) {
      const KvTable &q = *kv_tables[(size_t)t];
      const size_t from = (size_t)(g * Lam + lam) * row, to = ((size_t)lam * PR + (size_t)t * NT) * dkv;
      std::copy(q.kx.begin() + from, q.kx.begin() + from + row, hk.begin() + to);
      std::copy(q.v.begin() + from, q.v.begin() + from + row, hv.begin() + to);
    }
  CK(cudaMemcpy(pfK, hk.data(), n * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(pfV, hv.data(), n * 2, cudaMemcpyHostToDevice));
  explicit_bzero(hk.data(), n * 2), explicit_bzero(hv.data(), n * 2);
  k_prefix_planes<<<nbk(n), 256>>>(Lam, PR, dkv, pfK, pfV, pfK0, pfK1, pfVt);
  CK(cudaGetLastError());
  Hd.A.kP = pfK, Hd.A.vP = pfV;
  Hd.A.rgR.K0 = pfK0, Hd.A.rgR.K1 = pfK1, Hd.A.rgR.vt = pfVt;
  const int p0 = k * NT;
  K.g.attention = [this, g, PR, p0](int l, const int16_t *q, const int16_t *kk, const int16_t *v, int sh, int16_t *o, cudaStream_t st) {
    const size_t lam = (size_t)(l - g * Lam);
    attF.run_prefix(q, kk, v, sh, o, st, pfK + lam * PR * dkv, pfV + lam * PR * dkv, p0);
  };
}
