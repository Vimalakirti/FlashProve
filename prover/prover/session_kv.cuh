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
    K.g.forward(1);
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

// At the end of a chunk's first chain, behind the rows on the weight table: the ties' rows on the
// chunk's KV table and the first part of LIN on it.
inline void Prover::session_member_kv(Slot &s) {
  ChainRun &run = *chain.request;
  blk::ProverContext &P = run.context();
  KvTable &t = *kv_tables.at((size_t)s.part.chunk);
  const blk::LinShape &KS = run.channel().get(s.part.kv_lin.shape);
  BLK_REQUIRE(run.kv_slots().size() == (size_t)NGr, "the chunk's end: not one KV mask entry for each attention sub-proof");
  std::vector<blk::TensorRow> rows;
  for (int g = 0; g < NGr; g++) {
    AFront::TieHost &h = tie_hosts.at((size_t)g);
    rows.push_back(session_tie_row(KS, h, std::move(run.kv_slots()[(size_t)g]), g, NGr * Lam, Lam, Gk));
    h.wipe();
  }
  run.kv_slots().clear();
  blk::KvHeavyCpu heavy(KS, t.M);
  s.part.kv_first = blk::member_first_prove(P, s.part.kv_lin, run.frame().at_start().at(1), std::move(rows), heavy);
}

// The batch's second chains as a session's chunks have them (blocks/frame/session_kv.h).
inline void Prover::session_binds(BatchBinds &binds, const blk::IndexName *table) {
  const blk::SessionConfigured *sf = session_frame.get();
  binds.shared = [sf, table](blk::Binder &b, const blk::LinBindingRoot &root) { return blk::bind_session_weight_shared(b, *sf, *table, root); };
  binds.second_label = blk::LABEL_CHUNK_SECOND_CHAIN;
  binds.second_plan = [sf](const RequestPart &r) -> const blk::Planned & { return sf->chunk((unsigned)r.chunk).second; };
  binds.second_of = [this, sf](blk::Binder &b, const RequestPart &r, const blk::Sealed &shared) {
    blk::bind_chunk_second(b, *sf, r.seal, shared, {kv_tables.at((size_t)r.chunk)->seal});
  };
  binds.second_more = [this](blk::ProverContext &P, RequestPart &r) {
    KvTable &t = *kv_tables.at((size_t)r.chunk);
    const blk::LinSecond x = blk::lin_second_prove(P, r.kv_lin, r.kv_first, *t.P, t.shared);
    blk::lin_second_tests_prove(P, r.kv_lin, r.kv_first, x);
  };
}

// At the session's close, after every chunk's first chain: each KV table's binding tree (chunk k at
// place k) and shared chain, which together make the session's file.
inline int Prover::session_kv_close() {
  const blk::SessionConfigured &sf = *session_frame;
  const double t0 = epoch();
  blk::Writer sfile;
  blk::write_head(sfile, blk::TAG_SESSION);
  for (size_t k = 0; k < kv_tables.size(); k++) {
    KvTable &t = *kv_tables[k];
    Slot &s = batch.slot[k];
    if (s.part.chunk != (int)k) {
      printf("internal error: slot %zu does not hold chunk %zu\n", k, k);
      exit(4);
    }
    t.binding->put(k, s.part.seal.digest());
    t.b = std::make_unique<blk::Binder>(blk::LABEL_KV_SHARED_CHAIN, sf.kv_shared());
    const blk::LinPublic x = blk::bind_kv_shared(*t.b, sf, t.name, t.binding->root());
    t.chn = std::make_unique<blk::ProverRounds>(*t.b, blk::Digest{}, sfile);
    t.P = std::make_unique<blk::ProverContext>(x.codes, *t.chn, *opening_of_the_batch->engine, *batch.coins);
    blk::lin_shared_prove(*t.P, x, blk::TableTest::ONE_TIME, *t.index, std::move(t.begun), t.shared);
    blk::lin_shared_tests_prove(*t.P, x, t.shared);
    BLK_REQUIRE(t.chn->seal(blk::R_SEAL, t.seal), "a prover's channel does not refuse");
    t.chn->finish_inside_a_file();
    blk::Writer path;
    t.binding->write_path(path, k);
    s.part.kv_path = path.bytes();
  }
  session_file = sfile.bytes();
  if (args.measure) (void)closed_front.say_closed("measure: session close: %zu KV shared chains in %.3f s, the session's file %zu bytes\n", kv_tables.size(), epoch() - t0, session_file.size());
  return 0;
}

// Frees the KV tables at the batch's end; zeroes their matrices.
inline void Prover::session_kv_end() {
  for (auto &t : kv_tables) {
    if (t->P) blk::lin_release(*t->P, t->shared);
    t->M.wipe();
  }
  kv_tables.clear(), kv_names.clear();
  if (!session_file.empty()) explicit_bzero(session_file.data(), session_file.size());
  session_file.clear();
}
