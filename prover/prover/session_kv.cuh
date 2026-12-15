// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// Chunked sessions with KV tables (docs/chunked-sessions-design.md, 3.3.2; milestone 5b): under
// -session and a parameter file with a line lP, each chunk k commits to one KV table for each layer
// group g, of that group's keys and values, during its own proving pass: right after group g's
// forward pass (session_kv_group()), beside layer sub-proof G_g. The table's name (root, record)
// goes into the chunk's first chain as plain scalars of attention sub-proof A_g, before A_g's first
// message and so before any challenge of A_g (session_kv_name(); blk::KvMatrix::names_in_chain).
// A_g ties its keys and values to that table (prover/attn/front.cuh, the tie) and its prefix
// attention to group g's tables of earlier chunks; the claims are settled at the session's close,
// as LIN settles the claims on the weight table (blocks/frame/session_kv.h). Files: a chunk's proof
// file is blocks/frame/session_kv.h's chunk file; the session's file `session` goes to the -out
// folder at the close.
//
// A KV table's matrix: rows (x Lam + lam) Gk + hk, x = 0 for keys (as qa holds them), 1 for values,
// layer lam of the group, key-value head hk; columns t 2^ldh + ch. Entries are the 16-bit integers
// of Ak and Av. Chunk t's table of group g is the session's table t NGr + g.
//
// The commitment: the tree's leaves on the GPU (prover/engine/encode.cuh), the rest of the table
// (messages, random tails, salts, record) as IndexCpu (blocks/iop/index_cpu.h) has them, with the
// same coins in the same order; the codewords, which only the close's openings read, are encoded
// again on the host after the name. Limits: no -memory streaming of rest-by-turns; no -overlap.
// None of this is proved in Lean (docs/chunked-sessions-design.md).
#pragma once
#include "frame/session_kv.h"
#include "frame/session_kv_cpu.h"
#include "prover/prover.h"

// Before chunk k (k = the tables so far / NGr): room for it in the session's configuration. Its
// file's head (TAG_CHUNK, the leaf) names no table: each is named in its first chain.
inline int Prover::session_kv_check(Slot &s) {
  const blk::SessionConfigured &sf = *session_frame;
  if (kv_tables.size() % (size_t)NGr) {
    printf("internal error: a session holds %zu KV tables, not one for each layer group of each chunk\n", kv_tables.size());
    exit(4);
  }
  const int k = (int)(kv_tables.size() / (size_t)NGr);
  if ((unsigned)k >= sf.most_chunks()) {
    printf("refused (cp-session): the session's configuration holds %u chunks\n", sf.most_chunks());
    return 2;
  }
  if (weight_stream.ends_by_turns) {
    printf("refused (cp-session): -memory rest-by-turns is not supported with KV tables\n");
    return 2;
  }
  blk::Writer w;
  blk::write_head(w, blk::TAG_CHUNK, batch.leaf);
  session_head = w.bytes();
  s.part.chunk = k;
  return 0;
}

// After layer group g's forward pass in the proof of chunk k: the group's keys (after RoPE, as qa
// holds them) and values, from the cells that the forward pass wrote, go to the host, and its KV
// table kv_tables[k NGr + g] is committed on a thread of its own while the layer sub-proof G_g runs.
// session_kv_name(g) waits for it before A_g's first message. Matrix: rows (x Lam + lam) Gk + hk,
// columns t 2^ldh + ch, the 16-bit integers.
// A KV table's rows in GPU memory, for the encoder (prover/engine/encode.cuh), on the calling
// thread's default stream: messages and tails copied from the host, zeroed before they are freed.
struct KvGpuRows {
  blk::SlabEncoder enc;
  blk::CardTable tables;
  blk::Card<blk::u64> dm, dt;
  std::vector<blk::RowSource> rs;
  KvGpuRows(const blk::IndexShape &I, const blk::F *message, const blk::F *tail) {
    const blk::Code &code = I.code;
    static_assert(sizeof(blk::F) == sizeof(blk::u64), "an F is its word");
    dm.from_host(reinterpret_cast<const blk::u64 *>(message), I.rows() * code.ell);
    dt.from_host(reinterpret_cast<const blk::u64 *>(tail), I.rows() * code.r);
    for (blk::u64 r = 0; r < I.rows(); r++)
      rs.push_back(blk::RowSource{dm.get() + r * code.ell, dt.get() + r * code.r, 1, 1, blk::Cell::WORD, code.ell, code.r, code.message_at(), code.tail_at()});
  }
  ~KvGpuRows() {
    dm.spent(), dt.spent();
    ENGINE_CK(cudaStreamSynchronize(0));
  }
};

inline void Prover::session_kv_group(int g) {
  const blk::SessionConfigured &sf = *session_frame;
  const blk::LinShape &KS = sf.kv().lin.S;
  const int k = session_chunk;
  if (kv_tables.size() != (size_t)k * NGr + (size_t)g) {
    printf("internal error: chunk %d, group %d: its KV table comes after %zu others\n", k, g, kv_tables.size());
    exit(4);
  }
  auto t = std::make_unique<KvTable>();
  Fork &K = FK[g];
  const size_t n = (size_t)Lam * NT * dkv;
  t->kx.assign(n, 0), t->v.assign(n, 0);
  for (int lam = 0; lam < Lam; lam++) {
    k_c2t<<<grid_blocks((size_t)NT * dkv), 256>>>(K.g.qcell(1, 0, lam), K.g.qlst(1), NT, dkv, kvK + (size_t)lam * NT * dkv);
    k_c2t<<<grid_blocks((size_t)NT * dkv), 256>>>(K.g.qcell(2, 0, lam), K.g.qlst(2), NT, dkv, kvV + (size_t)lam * NT * dkv);
  }
  CK(cudaGetLastError());
  CK(cudaMemcpyAsync(t->kx.data(), kvK, n * 2, cudaMemcpyDeviceToHost, cudaStreamPerThread));
  CK(cudaMemcpyAsync(t->v.data(), kvV, n * 2, cudaMemcpyDeviceToHost, cudaStreamPerThread));
  CK(cudaMemsetAsync(kvK, 0, n * 2, cudaStreamPerThread));
  CK(cudaMemsetAsync(kvV, 0, n * 2, cudaStreamPerThread));
  CK(cudaStreamSynchronize(cudaStreamPerThread));
  // The thread's coins: a generator of its own under 32 fresh bytes of the batch's (a generator
  // serves one thread), drawn here, where the batch's order of draws follows the public shapes.
  blk::CoinKey key;
  batch.coins->bytes((blk::u8 *)key.w, sizeof key.w);
  t->binding = std::make_unique<blk::LinBinding>(blk::kv_binding_shape(sf), frame->fixed().configuration, *batch.coins);
  KvTable *q = t.get();
  const blk::Digest configuration = frame->fixed().configuration;
  const int lam_n = Lam, gk = Gk, nt = NT, lg_dh = ldh, dh_n = dh, dkv_n = dkv;
  std::promise<void> named;
  q->named = named.get_future();
  q->making.thread = std::thread([q, key, &KS, configuration, lam_n, gk, nt, lg_dh, dh_n, dkv_n, named = std::move(named)]() mutable {
    const double t0 = epoch();
    const blk::IndexShape &I = KS.fold.index;
    const blk::Code &code = I.code;
    const blk::u64 rows = I.rows(), plain = I.plain(), n = code.n(), k_lo = KS.k_lo, mrows = (blk::u64)2 * lam_n * gk, columns = (blk::u64)nt << lg_dh;
    BLK_REQUIRE(mrows <= KS.matrix_rows && columns == ((blk::u64)1 << KS.k_col()) && plain == mrows << k_lo, "keys and values: the matrix does not fit the test's shape");
    // X_x[lam][t][hk dh + ch], at M's row y = (x Lam + lam) Gk + hk and column c = t 2^ldh + ch, is
    // entry j + (y << k_lo) of the table's row r for c = j + (r << k_lo) (blk::kv_table_rows()).
    auto entry = [&](blk::u64 y, blk::u64 c) -> blk::F {
      const blk::u64 hk = y % gk, xl = y / gk, lam = xl % lam_n, x = xl / lam_n, tk = c >> lg_dh, ch = c & (((blk::u64)1 << lg_dh) - 1);
      if (ch >= (blk::u64)dh_n) return blk::F::zero();
      const std::vector<i16> &X = x ? q->v : q->kx;
      return blk::from_i64((blk::i64)X[((size_t)lam * nt + tk) * dkv_n + (size_t)hk * dh_n + ch]);
    };
    blk::Table T(1, rows, plain);
    blk::index_cpu_pieces(rows, 1, [&](blk::u64 from, blk::u64 to) {
      for (blk::u64 r = from; r < to; r++)
        for (blk::u64 y = 0; y < mrows; y++)
          for (blk::u64 j = 0; j < ((blk::u64)1 << k_lo); j++) T.a[r * plain + j + (y << k_lo)] = entry(y, j + (r << k_lo));
    });
    // The rows' codewords and the tree's leaves on the GPU (prover/engine/encode.cuh), on the
    // calling thread's own default stream: the messages, tails and salts are drawn on the host as
    // IndexCpu draws them, in its order, and copied over. The codewords, which only the close's
    // openings read, are encoded again on the host after the name, by IndexCpu::encode_words().
    blk::StreamCoins coins(key, blk::CoinContext{});
    blk::wipe(key);
    q->index = std::make_unique<blk::IndexCpu>(I, T, coins, configuration, [&](const blk::F *message, const blk::F *tail, const blk::u8 *salts, blk::Digest *out) {
      KvGpuRows g(I, message, tail);
      const blk::OracleTreeShape ts = blk::index_tree(I, configuration);
      const size_t salt_words = ts.salt_bytes / 8;
      blk::Card<blk::u64> ds;
      ds.from_host(reinterpret_cast<const blk::u64 *>(salts), n * salt_words);
      blk::Card<blk::Digest> dl(n);
      const blk::LeafHash leaf(ts); // only its tag is used
      blk::LeafChain chain{nullptr, ds.get(), dl.get(), (blk::u32)salt_words, leaf.tag, (blk::u32)rows, (blk::u32)(blk::leaf_salt_at<blk::HashFn>(rows, ts.salt_bytes) / 8), nullptr, 0, 0};
      g.enc.leaves(g.rs, code.log_n, g.tables, chain, 0);
      dl.to_host(out); // waits for the stream
    });
    T.a.assign(T.a.size(), blk::F::zero());
    q->key = q->index->key();
    q->name = blk::IndexName{q->key.commitment(), q->key.rec};
    if (!blk::lin_begin(*q->index, KS, q->begun)) {
      printf("internal error: a KV table bears no test\n");
      exit(4);
    }
    q->made_s = epoch() - t0;
    named.set_value();
    // The rest, beside A_g and what follows: the codewords, for the close's openings, and M, for the
    // chunk's claims.
    const double t1 = epoch();
    q->index->encode_words();
    q->M.rows = mrows, q->M.columns = columns;
    q->M.a.resize(mrows * columns);
    blk::index_cpu_pieces(mrows, 1, [&](blk::u64 from, blk::u64 to) {
      for (blk::u64 y = from; y < to; y++)
        for (blk::u64 c = 0; c < columns; c++) q->M.a[y * columns + c] = entry(y, c);
    });
    q->rest_s = epoch() - t1;
  });
  blk::wipe(key);
  kv_tables.push_back(std::move(t));
}

// Before A_g's first message: waits for group g's KV table and has the chain send its name (root,
// record) as the link's plain scalars behind its own (blocks/frame/session_kv.h, names_in_chain).
inline void Prover::session_kv_name(int g) {
  const size_t u = (size_t)session_chunk * NGr + (size_t)g;
  KvTable &q = *kv_tables.at(u);
  const double t0 = epoch();
  q.named.get();
  if (args.measure)
    (void)closed_front.say_closed("measure: session chunk %d: group %d's KV table (%llu x %llu) named in %.3f s, waited for %.3f s\n", session_chunk, g,
                                  (unsigned long long)(2 * Lam * Gk), (unsigned long long)NT << ldh, q.made_s, epoch() - t0);
  kv_names.push_back(q.name);
  chain.request->more_plain((size_t)chain.attention(g), blk::kv_name_to_scalars(q.key.root, q.key.rec));
}

// The pending row that attention sub-proof g's tie leaves on the chunk's KV table g:
//   < Gamma (x) eq(psi, .), KV > + beta c = fv + beta c,
// Gamma[(x Lam + lam) Gk + hk] = rho[x Lam + lam] eq(pt, rm) eq(zg, hk), psi[i] = rm[lk - 1 - i]
// (callers pass g = 0, L = Lam: the table holds group g's layers only).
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

// The pending row that attention sub-proof g's merge of step 7b leaves on an earlier chunk's table g
// (milestone 5c-2): Gamma[(x_n Lam + lam) Gk + hk] summed over the points n of kind x_n:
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

// At the end of a chunk's first chain, behind the rows on the weight table: on each KV table that
// chunk k reads (table t NGr + g: chunk t's for group g, t <= k), the row that A_g left on it (its
// merge for t < k, its tie for t = k) and the first part of LIN on that table.
inline void Prover::session_member_kv(Slot &s) {
  ChainRun &run = *chain.request;
  blk::ProverContext &P = run.context();
  const int k = s.part.chunk;
  const size_t nt = (size_t)(k + 1) * NGr;
  BLK_REQUIRE(s.part.kv_lin.size() == nt, "the chunk's end: not one LIN instance for each KV table it reads");
  BLK_REQUIRE(run.kv_slots().size() == nt, "the chunk's end: not one list of KV mask entries for each table it reads");
  s.part.kv_first.clear();
  for (size_t u = 0; u < nt; u++) {
    const int t = (int)(u / (size_t)NGr), g = (int)(u % (size_t)NGr);
    const blk::LinShape &KS = run.channel().get(s.part.kv_lin[u].shape);
    std::vector<blk::MaskSlot> &slots = run.kv_slots()[u];
    BLK_REQUIRE(slots.size() == 1, "the chunk's end: not one KV mask entry on a table");
    std::vector<blk::TensorRow> rows;
    if (t < k) {
      AFront::PrefixHost &h = prefix_hosts.at((size_t)g).at((size_t)t);
      rows.push_back(session_prefix_row(KS, h, std::move(slots[0]), 0, Lam, Lam, Gk));
      h.wipe();
    } else {
      AFront::TieHost &h = tie_hosts.at((size_t)g);
      rows.push_back(session_tie_row(KS, h, std::move(slots[0]), 0, Lam, Lam, Gk));
      h.wipe();
    }
    kv_tables.at(u)->making.join(); // its codewords and M (session_kv_group())
    if (args.measure && t == k)
      (void)closed_front.say_closed("measure: session chunk %d: group %d's KV table: its codewords and M in %.3f s\n", k, g, kv_tables.at(u)->rest_s);
    blk::KvHeavyCpu heavy(KS, kv_tables.at(u)->M);
    // With a joint test (blk::kv_joint()) the later tables' claims join the first table's own group.
    const blk::GroupId into = blk::kv_joint(session_frame->kv(), (unsigned)k) && u ? s.part.kv_first[0].own : blk::NONE_ID;
    s.part.kv_first.push_back(blk::member_first_prove(P, s.part.kv_lin[u], run.frame().at_start().at(1 + u), std::move(rows), heavy, into));
  }
  run.kv_slots().clear();
}

// The batch's second chains as a session's chunks have them (blocks/frame/session_kv.h).
inline void Prover::session_binds(BatchBinds &binds, const blk::IndexName *table) {
  const blk::SessionConfigured *sf = session_frame.get();
  binds.shared = [sf, table](blk::Binder &b, const blk::LinBindingRoot &root) { return blk::bind_session_weight_shared(b, *sf, *table, root); };
  binds.second_label = blk::LABEL_CHUNK_SECOND_CHAIN;
  binds.second_plan = [sf](const RequestPart &r) -> const blk::Planned & { return sf->chunk((unsigned)r.chunk).second; };
  binds.second_of = [this, sf](blk::Binder &b, RequestPart &r, const blk::Sealed &shared) {
    const size_t nt = (size_t)(r.chunk + 1) * NGr;
    std::vector<blk::Sealed> seals;
    if (blk::kv_one_shared_chain(sf->kv()))
      seals.push_back(kv_tables.at(0)->seal);  // the one shared chain of all tables
    else
      for (size_t u = 0; u < nt; u++) seals.push_back(kv_tables.at(u)->seal);
    std::vector<blk::IndexName> own;
    for (int g = 0; g < NGr; g++) own.push_back(kv_tables.at((size_t)r.chunk * NGr + (size_t)g)->name);
    blk::bind_chunk_second(b, *sf, r.seal, shared, seals, (unsigned)r.chunk, &r.kv_lin, own);
  };
  binds.second_more = [this, sf](blk::ProverContext &P, RequestPart &r) {
    const blk::u64 jm = blk::kv_joint(sf->kv(), (unsigned)r.chunk);
    const size_t nt = (size_t)(r.chunk + 1) * NGr;
    std::vector<blk::LinFirst *> firsts;
    for (size_t u = 0; u < nt; u++) {
      KvTable &q = *kv_tables.at(u);
      blk::ProverContext &shared_P = blk::kv_one_shared_chain(sf->kv()) ? *kv_tables.at(0)->P : *q.P;
      const blk::LinSecond x = blk::lin_second_prove(P, r.kv_lin.at(u), r.kv_first.at(u), shared_P, q.shared);
      if (jm)
        firsts.push_back(&r.kv_first.at(u));
      else
        blk::lin_second_tests_prove(P, r.kv_lin.at(u), r.kv_first.at(u), x);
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
  const size_t J = kv_tables.size(), Jc = J / (size_t)NGr;  // the tables, the chunks
  double work_s = 0;  // seconds in the proof-of-work search, for -measure
  unsigned work_rounds = 0;
  for (size_t k = 0; k < Jc; k++)
    if (batch.slot[k].part.chunk != (int)k) {
      printf("internal error: slot %zu does not hold chunk %zu\n", k, k);
      exit(4);
    }
  // Table u (chunk u / NGr's) is read by chunks u / NGr .. Jc - 1, each at its own place.
  for (size_t u = 0; u < J; u++)
    for (size_t r = u / (size_t)NGr; r < Jc; r++) kv_tables[u]->binding->put(r, batch.slot[r].part.seal.digest());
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
  // Chunk r's paths: in each table that it reads (0 .. (r + 1) NGr - 1), in that order.
  for (size_t r = 0; r < Jc; r++) {
    blk::Writer path;
    for (size_t u = 0; u < (r + 1) * (size_t)NGr; u++) kv_tables[u]->binding->write_path(path, r);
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
inline void Prover::session_park(RequestPart &r, bool again, bool may_keep) {
  if (!session_frame || !opening_of_the_batch || !opening_of_the_batch->engine) return;
  blk::EngineGpu &e = *opening_of_the_batch->engine;
  if (!again && !r.kept) {
    const blk::EngineGpu::Mark m = e.mark();
    r.park_to[0] = m.tables, r.park_to[1] = m.trees;
  }
  const double t0 = epoch();
  // The session's last chunk (the batch has no slot after it, or `close` is already there): the
  // close reads its state next and has room for it (the opening needs a fraction of the GPU memory
  // lent to it), so it stays on the GPU, with no copy to host memory and back. If a chunk comes
  // after all, it is parked then, before that chunk begins (may_keep false).
  if (!again && may_keep && (r.chunk + 1 >= batch.B || spool.session_closes_at(r.chunk + 1))) {
    e.release_work_space();
    r.kept = true;
    if (args.measure) (void)closed_front.say_closed("measure: session chunk %d: the last; its proof's state stays on the GPU\n", r.chunk);
    return;
  }
  r.kept = false;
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
    t->making.join();
    if (t->P || (!kv_tables.empty() && kv_tables[0]->P && blk::kv_one_shared_chain(session_frame->kv())))
      blk::lin_release(t->P ? *t->P : *kv_tables[0]->P, t->shared);
  }
  session_chunk = 0;
  // The tables' hidden values (M, the keys and values) and CPU indexes, which hold their encoded rows
  // (gigabytes a table at T = 1024): their wipe (~IndexCpu() and below) and their memory's return
  // run on a thread of their own, not before the proofs' release. Nothing else reads them; what is
  // on the engine was let go above, before the engine goes.
  kv_freeing.join();
  kv_freeing.thread = std::thread([gone = std::move(kv_tables)]() mutable {
    for (auto &t : gone) {
      t->M.wipe();
      if (!t->kx.empty()) explicit_bzero(t->kx.data(), t->kx.size() * 2);
      if (!t->v.empty()) explicit_bzero(t->v.data(), t->v.size() * 2);
    }
    gone.clear();
  });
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
  if ((size_t)k * NGr > kv_tables.size() || k * NT > PR) {
    printf("internal error: chunk %d reads %zu earlier KV tables\n", k, kv_tables.size());
    exit(4);
  }
  const size_t n = (size_t)Lam * PR * dkv, row = (size_t)NT * dkv;
  std::vector<i16> hk(n, 0), hv(n, 0);
  for (int lam = 0; lam < Lam; lam++)
    for (int t = 0; t < k; t++) {
      const KvTable &q = *kv_tables[(size_t)t * NGr + (size_t)g];  // chunk t's table of group g
      const size_t from = (size_t)lam * row, to = ((size_t)lam * PR + (size_t)t * NT) * dkv;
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
