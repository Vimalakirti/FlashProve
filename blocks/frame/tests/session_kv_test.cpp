// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

/* A whole session (blocks/frame/session_kv.h) at toy sizes: three chunks, each with the toy's
   segments (blocks/toy/segments.h, as in check_test.cpp), its own table of keys and values (a
   random matrix in an IndexCpu) and `claims` claims on the weight table and on each KV table up to
   its own. The prover is written out here, as check_test.cpp writes out a batch's.

   Checks: the honest session is accepted; refused are a session whose last chunk reads values that
   are not in an earlier chunk's KV table or in its own, a chunk's file from another session,
   another session's file, files in another order, a session without its last chunk's file but
   with its session file, damage at a sample of places of a chunk's file and of the session's file.
   No malicious prover runs. */
#define BLK_PLANS_BY_HAND_FOR_A_TEST
#define BLK_TESTED_TABLE_FOR_A_TEST
#include <cstdio>

#include "engine/engine_cpu.h"
#include "frame/session_kv.h"
#include "frame/tests/toy_shapes.h"
#include "iop/tests/member_world.h"
#include "tests/damage.h"
#include "toy/segments.h"

using namespace blk;


static const u64 KV_CLAIMS = 2;
// PREFIX: the claims on each earlier table; 0, a second run: each chunk reads its own table only.
static u64 PREFIX = KV_CLAIMS;
// JOINT: a chunk tests its claims on all the tables that it reads in one joint test (a third run).
static bool JOINT = false;
// GROUPS: the tables that each chunk commits; IN_CHAIN: their names ride in the chunk's first chain,
// table g in the plain scalars of link NAME_LINKS[g] (KvMatrix::names_in_chain), not in its head.
static u64 GROUPS = 1;
static bool IN_CHAIN = false;
static const std::vector<size_t> NAME_LINKS = {0, 1};
static KvShapes toy_kv(const std::vector<std::string> &, const Parameters &) {
  KvShapes k;
  k.joint = JOINT;
  k.m = KvMatrix{6, 8, KV_CLAIMS, PREFIX, GROUPS, IN_CHAIN};
  if (IN_CHAIN) k.name_links.assign(NAME_LINKS.begin(), NAME_LINKS.begin() + GROUPS);
  k.after_links = [](Plan &p, unsigned chunk) { plan_scalars(p, "the targets of the rows on keys and values", "stand-in", (PREFIX ? chunk + 1 : 1) * GROUPS * KV_CLAIMS); };
  return k;
}

static u64 seed_of(const std::vector<u8> &request) {
  u64 x = 7;
  for (u8 b : request) x = x * 131 + b;
  return x % 1000;
}

struct Session {
  std::vector<std::vector<u8>> files;
  std::vector<u8> session_file;
};

// lie: if not negative, chunk 2 reads KV table `lie` (the session's number: chunk t's table g is
// t GROUPS + g) as if one entry of its matrix were other than committed: its claims and their
// batching (BATT) agree with that matrix, so only the table's test at the close can refuse them.
static Session prove_session(const SessionConfigured &c, IndexHolder &index, const IndexName &table, const LinMatrix &M, u32 entry, const std::vector<std::vector<u8>> &requests,
                             const std::vector<E> &replies, u64 coin_seed, int lie = -1) {
  const Configured &w = c.base();
  const LinShape &S = w.fixed().lin, &K = c.kv().lin.S;
  TestCoins coins(coin_seed);
  EngineCpu engine;
  const size_t J = requests.size();
  struct Chunk {
    Writer head_and_name, first, places, second;
    std::unique_ptr<Binder> b;
    std::unique_ptr<ProverRounds> ch;
    std::unique_ptr<ProverContext> P;
    ChunkPublic x;
    LinFirst lin;
    std::vector<LinFirst> kv_lin;
    Sealed seal;
  };
  std::vector<Chunk> ch(J);
  // The KV tables: chunk k's matrix and table, made before its first chain.
  std::vector<LinMatrix> KM;
  std::vector<std::unique_ptr<IndexCpu>> KT;
  std::vector<IndexName> names;
  const KvMatrix &m = c.kv().m;
  const u64 G = kv_groups(m), NT = J * G;
  std::vector<std::unique_ptr<LinBegun>> kv_begun(NT);
  std::vector<std::unique_ptr<LinBinding>> kv_binding;
  std::vector<std::vector<IndexName>> own_names(J);
  LinBinding binding(w.fixed().binding, w.fixed().configuration, coins);
  std::unique_ptr<LinBegun> begun;
  if (!lin_begin(index, S, begun)) return {};
  const Summand<E> summand = toy_summand();
  // Table u: made and named; with IN_CHAIN its name's scalars are returned for a link's plain ones.
  auto make_table = [&](u64 u) {
    KM.push_back(lin_matrix(K, coin_seed * 17 + u));
    KT.emplace_back(new IndexCpu(K.fold.index, lin_table_rows(K, KM[u]), coins, w.fixed().configuration));
    const IndexKey key = KT[u]->key();
    names.push_back(IndexName{key.commitment(), key.rec});
    BLK_REQUIRE(lin_begin(*KT[u], K, kv_begun[u]), "a KV table bears no test");
    kv_binding.emplace_back(new LinBinding(kv_binding_shape(c), w.fixed().configuration, coins));
    return key;
  };
  for (unsigned k = 0; k < J; k++) {
    Chunk &r = ch[k];
    write_head(r.head_and_name, TAG_CHUNK, entry);
    if (!IN_CHAIN)
      for (u64 g = 0; g < G; g++) {
        const IndexKey key = make_table(k * G + g);
        write_kv_name(r.head_and_name, key.root, key.rec);
      }
    r.b.reset(new Binder(LABEL_CHUNK_FIRST_CHAIN, c.chunk(k).first));
    r.x = bind_chunk(*r.b, c, k, table, entry, requests[k], requests[k], names, nullptr);
    r.ch.reset(new ProverRounds(*r.b, toy_random_bytes(coin_seed + 100 + k), r.first));
    r.P.reset(new ProverContext(r.x.r.lin.codes, *r.ch, engine, coins));
    ProverContext &P = *r.P;
    ReqProver frame(P, r.x.r.shape);
    const Codes &codes = P.st.codes();
    const ReqShape &shape = r.ch->get(r.x.r.shape);
    const unsigned vars = codes.base[shape.code].log_ell() - 1;
    const size_t len = size_t(1) << vars, ell = codes.base[shape.code].ell;
    std::vector<F> x(len);
    coins.fill(x.data(), len);
    for (size_t l = 0; l < shape.link.size(); l++) {
      std::vector<F> bl(len), cl(len);
      coins.fill(bl.data(), len);
      for (size_t i = 0; i < len; i++) cl[i] = x[i] * bl[i];
      Table own(1, l == 0 ? 2 : 1, ell), product(1, 1, ell);
      for (size_t i = 0; i < len; i++) {
        if (l == 0) own.set(0, i, E::from(x[i]));
        own.set(l == 0 ? 1 : 0, i, E::from(bl[i]));
        product.set(0, i, E::from(cl[i]));
      }
      std::vector<OracleDraft> at_start;
      if (l == 0)
        for (const OracleNotice &n : shape.at_start) at_start.push_back(lin_draft(P, n.shape, false, n.leaf_class, {}));
      std::vector<E> plain;
      if (w.fixed().shape.link[l].plain) plain.push_back(replies[k]);
      for (u64 g = 0; IN_CHAIN && g < G; g++)
        if (NAME_LINKS[g] == l) {  // table g is made now, after the links before this one
          const IndexKey key = make_table(k * G + g);
          own_names[k].push_back(names.back());
          const std::vector<E> v = kv_name_to_scalars(key.root, key.rec);
          plain.insert(plain.end(), v.begin(), v.end());
        }
      const std::vector<OracleId> ids = frame.first({engine.put(own), engine.put(product)}, std::move(at_start), Table(), plain);
      const SegmentPlaces at = segments_places(frame, ids);
      std::vector<E> zeta(vars);
      {
        AlgebraicDraw from = r.ch->close_algebraic(R_ZERO);
        for (E &v : zeta) v = from.draw();
      }
      SumClaim<E> claim = toy_claim(zeta);
      std::vector<std::vector<E>> maps(3, std::vector<E>(len));
      for (size_t i = 0; i < len; i++) maps[0][i] = E::from(x[i]), maps[1][i] = E::from(bl[i]), maps[2][i] = E::from(cl[i]);
      SumcheckCpu<E> inner(summand, claim.vars, std::move(maps));
      std::vector<MaskSlot> fresh = P.st.masks(ids[0]).take(psc_masks(claim, summand));
      const ProverContext *p = &P;
      PscOutput<E> out = psc_prove<E>(*r.ch, std::move(claim), summand, inner, std::move(fresh), [p](u32 oracle, u32 i) { return p->behind[oracle].mask.entry(i); });
      segments_rows(P.st, frame.group(), at, std::move(out));
      frame.close();
      x = std::move(cl);
    }
    frame.finish();
    const std::vector<OracleId> starts = frame.at_start();
    // The stand-in claims: first those on the weight table, then those on each KV table.
    std::vector<TensorRow> rows;
    for (size_t j = 0; j < r.ch->get(r.x.r.pending_rows); j++) {
      TensorRow row = member_row_form(S, seed_of(requests[k]), 0, j);
      LinClaim f;
      f.g = row.g;
      const std::vector<E> wj = lin_w(S, f, M);
      MaskSlot slot = P.st.masks(starts[0]).take();
      row.target = mle_eval(wj.data(), wj.size(), row.psi.data(), S.k_col()) + P.mask_value(slot);
      row.masks.push_back({std::move(slot), E::one()});
      r.ch->send(row.target);
      rows.push_back(std::move(row));
    }
    const u64 u0 = kv_first_table(m, k), u1 = kv_end_table(m, k);
    std::vector<std::vector<TensorRow>> kv_rows(u1);
    std::vector<LinMatrix> read(KM.begin(), KM.end());  // the matrices as chunk k reads them
    if (k == 2 && lie >= 0) read[(size_t)lie].a[0] += F::one();
    for (u64 u = u0; u < u1; u++)
      for (u64 j = 0; j < kv_claims_on_table(m, u, k); j++) {
        TensorRow row = member_row_form(K, seed_of(requests[k]) + 31 * u, 1, j);
        LinClaim f;
        f.g = row.g;
        const std::vector<E> wj = lin_w(K, f, read[u]);
        MaskSlot slot = P.st.masks(starts[1 + u - u0]).take();
        row.target = mle_eval(wj.data(), wj.size(), row.psi.data(), K.k_col()) + P.mask_value(slot);
        row.masks.push_back({std::move(slot), E::one()});
        r.ch->send(row.target);
        kv_rows[u].push_back(std::move(row));
      }
    HeavyCpu heavy(S, M);
    r.lin = member_first_prove(P, r.x.r.lin, starts[0], std::move(rows), heavy);
    for (u64 u = u0; u < u1; u++) {
      HeavyCpu kv_heavy(K, read[u]);
      const GroupId into = kv_joint(c.kv(), k) && u > u0 ? r.kv_lin[0].own : NONE_ID;
      r.kv_lin.push_back(member_first_prove(P, r.x.kv[u - u0], starts[1 + u - u0], std::move(kv_rows[u]), kv_heavy, into));
    }
    BLK_REQUIRE(r.ch->seal(R_SEAL, r.seal), "a prover's channel does not refuse");
    r.ch->finish_inside_a_file();
    binding.put(k, r.seal.digest());
    for (u64 u = u0; u < u1; u++) kv_binding[u]->put(k, r.seal.digest());
  }
  // The close: the weight table's shared chain, then each KV table's.
  Writer shared_bytes;
  Binder shared_b(LABEL_PROOF_SHARED_CHAIN, c.weight_shared());
  const LinPublic shared_x = bind_session_weight_shared(shared_b, c, table, binding.root());
  ProverRounds shared_ch(shared_b, Digest{}, shared_bytes);
  ProverContext shared_P(shared_x.codes, shared_ch, engine, coins);
  LinShared shared;
  lin_shared_prove(shared_P, shared_x, TableTest::LATER, index, std::move(begun), shared);
  lin_shared_tests_prove(shared_P, shared_x, shared);
  Sealed shared_seal;
  BLK_REQUIRE(shared_ch.seal(R_SEAL, shared_seal), "a prover's channel does not refuse");
  shared_ch.finish_inside_a_file();
  Session out;
  Writer sfile;
  write_head(sfile, TAG_SESSION);
  sfile.put_bytes(shared_bytes.bytes().data(), shared_bytes.bytes().size());  // once for all chunks
  struct KvShared {
    std::unique_ptr<Binder> b;
    std::unique_ptr<ProverRounds> chn;
    std::unique_ptr<ProverContext> P;
    LinShared shared;
    Sealed seal;
  };
  std::vector<KvShared> ks(NT);
  // With the joint tests: one shared chain for all tables (ks[0] holds it), one test of their folded rows.
  const bool one_chain = kv_one_shared_chain(c.kv());
  if (one_chain) {
    KvShared &q = ks[0];
    std::vector<LinBindingRoot> roots;
    for (u64 t = 0; t < NT; t++) roots.push_back(kv_binding[t]->root());
    Public<std::vector<IoppStage>> test;
    q.b.reset(new Binder(LABEL_KV_SHARED_CHAIN, c.kv_shared_of(NT)));
    const std::vector<LinPublic> xs = bind_kv_shared_all(*q.b, c, std::vector<IndexName>(names.begin(), names.begin() + NT), roots, test);
    q.chn.reset(new ProverRounds(*q.b, Digest{}, sfile));
    q.P.reset(new ProverContext(xs[0].codes, *q.chn, engine, coins));
    std::vector<LinShared *> all;
    for (u64 t = 0; t < NT; t++) {
      lin_shared_prove(*q.P, xs[t], TableTest::ONE_TIME, *KT[t], std::move(kv_begun[t]), ks[t].shared, t ? ks[0].shared.group_u : NONE_ID);
      all.push_back(&ks[t].shared);
    }
    lin_shared_joint_tests_prove(*q.P, q.P->ch.get(test), c.kv().lin.S.choice, all);
    BLK_REQUIRE(q.chn->seal(R_SEAL, q.seal), "a prover's channel does not refuse");
    q.chn->finish_inside_a_file();
  }
  for (u64 t = 0; t < NT && !one_chain; t++) {
    KvShared &q = ks[t];
    q.b.reset(new Binder(LABEL_KV_SHARED_CHAIN, c.kv_shared()));
    const LinPublic x = bind_kv_shared(*q.b, c, names[t], kv_binding[t]->root());
    q.chn.reset(new ProverRounds(*q.b, Digest{}, sfile));
    q.P.reset(new ProverContext(x.codes, *q.chn, engine, coins));
    lin_shared_prove(*q.P, x, TableTest::ONE_TIME, *KT[t], std::move(kv_begun[t]), q.shared);
    lin_shared_tests_prove(*q.P, x, q.shared);
    BLK_REQUIRE(q.chn->seal(R_SEAL, q.seal), "a prover's channel does not refuse");
    q.chn->finish_inside_a_file();
  }
  out.session_file = sfile.bytes();
  for (unsigned k = 0; k < J; k++) {
    Chunk &r = ch[k];
    const u64 u0 = kv_first_table(m, k), u1 = kv_end_table(m, k);
    std::vector<Sealed> kv_seals;
    if (one_chain)
      kv_seals.push_back(ks[0].seal);
    else
      for (u64 u = u0; u < u1; u++) kv_seals.push_back(ks[u].seal);
    Binder b(LABEL_CHUNK_SECOND_CHAIN, c.chunk(k).second);
    bind_chunk_second(b, c, r.seal, shared_seal, kv_seals, k, &r.x.kv, own_names[k]);
    ProverRounds chn(b, toy_random_bytes(coin_seed + 200 + k), r.second);
    ProverContext P = lin_go_on(std::move(*r.P), chn);
    const LinSecond second = lin_second_prove(P, r.x.r.lin, r.lin, shared_P, shared);
    lin_second_tests_prove(P, r.x.r.lin, r.lin, second);
    const u64 jm = kv_joint(c.kv(), k);
    std::vector<LinFirst *> firsts;
    for (u64 u = u0; u < u1; u++) {
      const LinSecond s2 = lin_second_prove(P, r.x.kv[u - u0], r.kv_lin[u - u0], *ks[one_chain ? 0 : u].P, ks[u].shared);
      if (jm)
        firsts.push_back(&r.kv_lin[u - u0]);
      else
        lin_second_tests_prove(P, r.x.kv[u - u0], r.kv_lin[u - u0], s2);
    }
    if (jm) lin_joint_tests_prove(P, c.kv().lin.test_joint[jm], c.kv().lin.S.choice, firsts);
    chn.finish();
    P.st.require_all_tested();
    Writer place, file;
    binding.write_path(place, k);
    Writer kv_places;
    for (u64 u = u0; u < u1; u++) kv_binding[u]->write_path(kv_places, k);
    for (const std::vector<u8> &part : {r.head_and_name.bytes(), r.first.bytes(), place.bytes(), kv_places.bytes(), r.second.bytes()})
      file.put_bytes(part.data(), part.size());
    out.files.push_back(file.bytes());
  }
  lin_release(shared_P, shared);
  for (u64 t = 0; t < NT; t++) lin_release(*ks[one_chain ? 0 : t].P, ks[t].shared);
  return out;
}

// The verifier's links: the toy's segments, the reply, then the stand-in claims' values.
static bool toy_kv_links(VerifierContext &V, const ChunkPublic &cx, unsigned k, KvLinksResult &out) {
  const RequestPublic &x = cx.r;
  VerifierRounds &ch = V.ch;
  ReqVerifier frame(V, x.shape);
  const ReqShape &shape = ch.get(x.shape);
  const unsigned vars = V.st.codes().base[shape.code].log_ell() - 1;
  const Summand<E> summand = toy_summand();
  const u64 G = ch.get(cx.kv_groups);
  const bool in_chain = ch.get(cx.kv_names_in_chain) != 0;
  out.kv_own_names.assign(in_chain ? G : 0, {});
  for (size_t l = 0; l < shape.link.size(); l++) {
    std::vector<OracleId> ids;
    if (!frame.first(ids)) return false;
    // The link's own plain scalar (the reply), if any, then the names of the tables that it names.
    size_t at_plain = 0;
    u64 named = 0;
    for (u64 g = 0; in_chain && g < G; g++) named += NAME_LINKS[g] == l;
    const IndexShape &kvi = ch.get(cx.kv_shape).fold.index;
    const size_t name_len = 8 + kvi.rows() * kvi.answers;
    if (frame.plain().size() < named * name_len) return false;
    if (frame.plain().size() > named * name_len) out.reply = frame.plain()[0], out.replied = true, at_plain = 1;
    for (u64 g = 0; in_chain && g < G; g++)
      if (NAME_LINKS[g] == l) {
        out.kv_own_names[g].assign(frame.plain().begin() + at_plain, frame.plain().begin() + at_plain + name_len);
        at_plain += name_len;
      }
    const SegmentPlaces at = segments_places(frame, ids);
    std::vector<E> zeta(vars);
    {
      AlgebraicDraw from = ch.close_algebraic(R_ZERO);
      for (E &v : zeta) v = from.draw();
    }
    SumClaim<E> claim = toy_claim(zeta);
    std::vector<MaskSlot> fresh = V.st.masks(ids[0]).take(psc_masks(claim, summand));
    PscOutput<E> psc;
    if (!psc_verify<E>(ch, std::move(claim), summand, std::move(fresh), psc)) return false;
    segments_rows(V.st, frame.group(), at, std::move(psc));
    if (!frame.close()) return false;
  }
  if (!frame.finish()) return false;
  out.index_masks = frame.at_start()[0];
  const u64 seed = seed_of(ch.get(x.request));
  for (size_t j = 0; j < ch.get(x.pending_rows); j++) {
    TensorRow row = member_row_form(ch.get(x.lin.shape), seed, 0, j);
    if (!ch.recv(row.target)) return false;
    row.masks.push_back({V.st.masks(out.index_masks).take(), E::one()});
    out.pending.push_back(std::move(row));
  }
  const LinShape &K = ch.get(cx.kv_shape);
  const u64 u0 = ch.get(cx.kv_prefix_claims) ? 0 : (u64)k * G, u1 = (u64)(k + 1) * G;
  out.kv_pending.resize(u1 - u0);
  for (u64 u = u0; u < u1; u++) {
    out.kv_masks.push_back(frame.at_start()[1 + u - u0]);
    for (u64 j = 0; j < (u / G == k ? ch.get(cx.kv_claims) : ch.get(cx.kv_prefix_claims)); j++) {
      TensorRow row = member_row_form(K, seed + 31 * u, 1, j);
      if (!ch.recv(row.target)) return false;
      row.masks.push_back({V.st.masks(out.kv_masks[u - u0]).take(), E::one()});
      out.kv_pending[u - u0].push_back(std::move(row));
    }
  }
  return true;
}

static int run_all();
// Own tables only (PREFIX = 0): an honest session is accepted, and a lie on chunk 2's own table is
// refused. The checks of the full run below are not repeated.
static int own_only() {
  PREFIX = 0;
  std::string text = toy_file();
  const size_t at = text.find("\nslots 2\n");
  text.replace(at, 9, "\nslots 4\n");
  const SessionConfigured c = configure_session({text, toy_model()}, toy_shapes, toy_kv);
  if (!c.refused().empty()) return std::printf("FAILED (own tables only): %s\n", c.refused().c_str()), 1;
  const Configured &w = c.base();
  const LinMatrix M = lin_matrix(w.fixed().lin, 11);
  TestCoins commit_coins(21);
  IndexCpu index(w.fixed().lin.fold.index, lin_table_rows(w.fixed().lin, M), commit_coins, w.fixed().configuration);
  const IndexKey key = index.key();
  const IndexName table{key.commitment(), key.rec};
  const TestedTable tested = on_a_tests_word(w, key);
  const std::vector<std::vector<u8>> requests = {{1, 2, 3}, {4, 5}, {6, 7, 8, 9}};
  const std::vector<E> replies = {E::from(from_u64(11)), E::from(from_u64(12)), E::from(from_u64(13))};
  const Session s = prove_session(c, index, table, M, 3, requests, replies, 61);
  std::vector<ChunkInput> in;
  for (size_t i = 0; i < 3; i++) in.push_back(ChunkInput{requests[i], requests[i], replies[i], &s.files[i]});
  const char *why = nullptr;
  int bad = 0;
  CHECK(check_session(c, tested, 3, in, s.session_file, toy_kv_links, nullptr, why, &bad) != ProofVerdict::NO, "own tables only: an honest session is refused");
  if (why) std::printf("why: %s (chunk %d)\n", why, bad);
  const Session l = prove_session(c, index, table, M, 3, requests, replies, 61, (int)(2 * GROUPS + GROUPS - 1));
  std::vector<ChunkInput> in2;
  for (size_t i = 0; i < 3; i++) in2.push_back(ChunkInput{requests[i], requests[i], replies[i], &l.files[i]});
  CHECK(check_session(c, tested, 3, in2, l.session_file, toy_kv_links, nullptr, why, &bad) == ProofVerdict::NO && bad == 2, "own tables only: a false value on the own table is accepted");
  std::printf("own tables only: honest accepted; a false value on chunk 2's own table refused at chunk %d: %s\n", bad, why ? why : "");
  PREFIX = KV_CLAIMS;
  return failures != 0;
}

int main() {
  if (own_only()) return std::printf("FAILED\n"), 1;
  if (run_all()) return 1;
  // Again with one joint test per chunk (KvShapes::joint): the same checks.
  JOINT = true;
  std::printf("with a joint test per chunk:\n");
  if (run_all()) return 1;
  // Two tables per chunk, named in the head; then named inside the first chain, one in each of its
  // first two links (KvMatrix::groups, names_in_chain).
  GROUPS = 2;
  std::printf("with two tables per chunk:\n");
  if (own_only() || run_all()) return 1;
  IN_CHAIN = true;
  std::printf("with two tables per chunk, named in the first chain:\n");
  if (own_only() || run_all()) return 1;
  return 0;
}

static int run_all() {
  std::string text = toy_file();  // with 4 slots: a session of 1 to 4 chunks; this test proves 3
  const size_t at = text.find("\nslots 2\n");
  CHECK(at != std::string::npos, "the toy file has another line for its slots");
  text.replace(at, 9, "\nslots 4\n");
  const SessionConfigured c = configure_session({text, toy_model()}, toy_shapes, toy_kv);
  if (!c.refused().empty()) return std::printf("FAILED: %s\n", c.refused().c_str()), 1;
  const Configured &w = c.base();
  const LinMatrix M = lin_matrix(w.fixed().lin, 11);
  TestCoins commit_coins(21);
  IndexCpu index(w.fixed().lin.fold.index, lin_table_rows(w.fixed().lin, M), commit_coins, w.fixed().configuration);
  const IndexKey key = index.key();
  const IndexName table{key.commitment(), key.rec};
  const TestedTable tested = on_a_tests_word(w, key);
  const std::vector<std::vector<u8>> requests = {{1, 2, 3}, {4, 5}, {6, 7, 8, 9}};
  const std::vector<E> replies = {E::from(from_u64(11)), E::from(from_u64(12)), E::from(from_u64(13))};
  const u32 entry = 3;
  const Session s = prove_session(c, index, table, M, entry, requests, replies, 51);
  CHECK(s.files.size() == 3, "the session was not proved");
  if (failures) return 1;
  auto inputs = [&](const Session &x, std::vector<size_t> order) {
    std::vector<ChunkInput> in;
    for (size_t i = 0; i < order.size(); i++) in.push_back(ChunkInput{requests[i], requests[i], replies[i], &x.files[order[i]]});
    return in;
  };
  const char *why = nullptr;
  int bad = 0;
  auto verdict = [&](const std::vector<ChunkInput> &in, const std::vector<u8> &sfile) { return check_session(c, tested, entry, in, sfile, toy_kv_links, nullptr, why, &bad); };
  CHECK(verdict(inputs(s, {0, 1, 2}), s.session_file) != ProofVerdict::NO, "an honest session is refused");
  if (why) std::printf("why: %s (chunk %d)\n", why, bad);
  // A false value on an earlier chunk's table, and on the chunk's own.
  for (int lie : {0, (int)(2 * GROUPS + GROUPS - 1)}) {
    const Session l = prove_session(c, index, table, M, entry, requests, replies, 51, lie);
    CHECK(verdict(inputs(l, {0, 1, 2}), l.session_file) == ProofVerdict::NO && bad == 2, "values that are not in a table of keys and values are accepted");
    std::printf("chunk 2 reads values not in KV table %d: refused at chunk %d: %s\n", lie, bad, why ? why : "");
  }
  // Another session's chunk, another order, a missing chunk.
  const Session other = prove_session(c, index, table, M, entry, requests, replies, 52);
  CHECK(verdict(inputs(other, {0, 1, 2}), other.session_file) != ProofVerdict::NO, "a second honest session is refused");
  {
    std::vector<ChunkInput> in = inputs(s, {0, 1, 2});
    in[1].file = &other.files[1];
    CHECK(verdict(in, s.session_file) == ProofVerdict::NO, "a chunk of another session is accepted");
  }
  CHECK(verdict(inputs(s, {1, 0, 2}), s.session_file) == ProofVerdict::NO, "chunks in another order are accepted");
  CHECK(verdict(inputs(s, {0, 1}), s.session_file) == ProofVerdict::NO, "a session without its last chunk is accepted");
  CHECK(verdict(inputs(s, {0, 1, 2}), other.session_file) == ProofVerdict::NO, "another session's file is accepted");
  // Damage.
  {
    const DamageChoice how = damage_choice(s.files[2].size(), 120);
    const DamageCount d = damage("a chunk's file", s.files[2], how, [&](const u8 *b, size_t n) {
      const std::vector<u8> bytes(b, b + n);
      std::vector<ChunkInput> in = inputs(s, {0, 1, 2});
      in[2].file = &bytes;
      return verdict(in, s.session_file) != ProofVerdict::NO;
    });
    CHECK(!d.bad, "a damaged chunk file is accepted");
    const DamageChoice how2 = damage_choice(s.session_file.size(), 120);
    const DamageCount d2 = damage("the session's file", s.session_file, how2, [&](const u8 *b, size_t n) {
      return verdict(inputs(s, {0, 1, 2}), std::vector<u8>(b, b + n)) != ProofVerdict::NO;
    });
    CHECK(!d2.bad, "a damaged session file is accepted");
    std::printf("damage refused: chunk file %s; session file %s\n", d.text(how).c_str(), d2.text(how2).c_str());
  }
  std::printf("chunk files: %zu, %zu, %zu bytes; the session's file: %zu bytes\n", s.files[0].size(), s.files[1].size(), s.files[2].size(), s.session_file.size());
  std::printf("%s\n", failures ? "FAILED" : "ok");
  return failures != 0;
}
