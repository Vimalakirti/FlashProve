// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

/* A session: a batch whose requests ("chunks") are proved one after the other, each knowing only
   the chunks before it, and whose tables of keys and values ("KV tables") are settled at its close
   (docs/chunked-sessions-design.md, section 3.3).

   Chunk k commits KV tables of its own, KvMatrix::groups of them (one for each layer group, or one
   for all): committed tables (`Index`, blocks/iop/foldeq.h) made by the prover. The session numbers
   them chunk by chunk: chunk k's table g is table k G + g. Each is named (root and record) either
   in the chunk's file before its first chain, or, with KvMatrix::names_in_chain, as plain scalars
   of link KvShapes::name_links[g] of that chain, behind the link's own, before the link's first
   message: so before every challenge of that link and of the links after it. Its first chain then
   leaves, beside the pending claims on the weight table (LIN, blocks/iop/lin.h), pending claims on
   every KV table that it reads (`kv_claims_on_table`; tables kv_first_table() .. kv_end_table() - 1,
   its own the last G), in the same form (`TensorRow`), and runs LIN's first part once for the weight
   table and once for each KV table.
   The claims on KV table t take their masks from an index-mask message of their own, sent at the
   start of the chunk's first chain (`ReqShape::at_start`): each such message is tested in one LIN
   only, as each mask message must be.

   At the close each KV table t gets one LIN shared chain, with the chunks t, t + 1, .. as its
   batch: its fold point is drawn from the root of a binding tree over their first chains' seals.
   That test is the table's only one, so it is priced as a one-time test (TableTest::ONE_TIME, at
   the distance `size_session_table` (blocks/numbers/blocks.h) sizes for a fold point shared by up to
   `slots` members), with the scopes of a batch. Each chunk's second chain follows its own seal, the
   weight table's shared chain and the KV shared chains of its tables, and runs LIN's second part on
   each.

   Files. A chunk's file: header (TAG_CHUNK, version, leaf table) | unless names_in_chain, its KV
   tables' roots and records | first chain | place in the weight table's binding tree | for each KV
   table that it reads its place in that table's binding tree | second chain. The session's file:
   header (TAG_SESSION, version) | the weight table's shared chain | for each KV table, in order, its
   shared chain. The weight table's shared chain is the same for every chunk (all chunks stand in
   one binding tree), so it is stored and checked once, in the session's file.

   The verifier (`check_session`) needs all chunks' files of the session and the session's file.
   What a chunk's claims on a KV table mean is the caller's: the links callback receives the
   claims' order and builds them. Not covered: the Lean proofs, the hiding conditions of a KV
   table (its random tails are sized as the weight table's), and the GPU prover. */
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "frame/check.h"
#include "frame/files.h"

namespace blk {

inline constexpr u32 TAG_CHUNK = tag_of('C', 'P', 'C', 'K'), TAG_SESSION = tag_of('C', 'P', 'S', 'N');
inline constexpr u64 LABEL_CHUNK_FIRST_CHAIN = 0x46524d11, LABEL_KV_SHARED_CHAIN = 0x46524d13, LABEL_CHUNK_SECOND_CHAIN = 0x46524d14;

// One chunk's KV table: a matrix of `rows` rows and 2^k_col columns; the number of claims that a
// chunk leaves on its own KV table (`claims`) and on each earlier one (`prefix_claims`). With
// prefix_claims = 0 a chunk reads no earlier table: chunk k reads only table k, whose binding tree
// then has the one leaf of chunk k (a step before the prefix attention of milestone 5c-2).
// groups: the tables that each chunk commits, all of this shape: chunk k's table g is the
// session's table k groups + g, and each table that a chunk reads is a table of its own in what
// follows (its index-mask message, its claims, its place in its binding tree, its shared chain).
// names_in_chain: a chunk's own tables are named not before its first chain but inside it, table g
// in the plain scalars of link KvShapes::name_links[g] (kv_name_scalars() of them, behind the
// link's own), so that the chunk can commit table g after the links before that one have run. A
// table's name is then in the transcript before every challenge of its link and of the links after
// it; the chunk's second chain, the later chunks' first chains and the shared chains bind it as a
// statement.
struct KvMatrix {
  u64 rows = 0;
  unsigned k_col = 0;
  u64 claims = 1;
  u64 prefix_claims = 0;
  u64 groups = 1;
  bool names_in_chain = false;
};
// The first KV table that chunk k reads (it reads tables first .. k), and its claims on table t.
inline unsigned kv_first_read(const KvMatrix &m, unsigned k) { return m.prefix_claims ? 0 : k; }
inline u64 kv_claims_on(const KvMatrix &m, unsigned t, unsigned k) { return t == k ? m.claims : m.prefix_claims; }
// The tables, numbered as the session numbers them (table t groups + g is chunk t's table g): chunk
// k reads tables kv_first_table() .. kv_end_table() - 1, its own the last `groups` of them.
inline u64 kv_groups(const KvMatrix &m) { return m.groups ? m.groups : 1; }
inline u64 kv_first_table(const KvMatrix &m, unsigned k) { return (u64)kv_first_read(m, k) * kv_groups(m); }
inline u64 kv_end_table(const KvMatrix &m, unsigned k) { return (u64)(k + 1) * kv_groups(m); }
inline u64 kv_own_table(const KvMatrix &m, unsigned k) { return (u64)k * kv_groups(m); }
inline unsigned kv_chunk_of(const KvMatrix &m, u64 table) { return (unsigned)(table / kv_groups(m)); }
inline u64 kv_claims_on_table(const KvMatrix &m, u64 table, unsigned k) { return kv_claims_on(m, kv_chunk_of(m, table), k); }
// What the caller's function reads of the public files for a session: the KV matrix, and the
// rounds that a chunk's links add for its claims on KV tables, if they are planned after the links.
struct KvShapes {
  KvMatrix m;
  std::function<void(Plan &, unsigned chunk)> after_links;  // may be empty
  // May be empty: called before chunk k's chains are planned, and with 0 once all are, for planners
  // whose sub-proofs' rounds depend on the chunk (an attention sub-proof's reads of earlier tables).
  std::function<void(unsigned chunk)> before_chunk;
  // With KvMatrix::names_in_chain: for each g < groups, the link in whose plain scalars a chunk's
  // table g is named.
  std::vector<size_t> name_links;
  unsigned most_chunks = 0;  // 0: `slots`; else at most this many chunks (a prefix of 2^lP positions holds 2^lP / T + 1)
  // For tests (blocks/frame/tests/session_kv_test.cpp): a joint test (kv_joint()) without the lines
  // kv-folded etc., which turn it on in the programs.
  bool joint = false;
  std::string refused;
};
using KvOf = KvShapes (*)(const std::vector<std::string> &files, const Parameters &par);

struct KvSized {
  KvMatrix m;
  TableSize table;
  LinSized lin;
  Codes codes;    // the proof file's codes, then those of LIN on a KV table: one numbering for a chunk's chains
  TreeSize tree;  // how a KV table's columns are hashed
  std::string refused;
};

// 0, or the number of KV tables whose claims chunk k tests in one joint test (LinSized::joint).
inline u64 kv_joint(const KvSized &kv, unsigned k) { return kv.lin.joint.empty() ? 0 : kv_end_table(kv.m, k) - kv_first_table(kv.m, k); }

// A table's name in the plain scalars of a link (KvMatrix::names_in_chain): the root's eight 32-bit
// words, one element each (E::from of the word), then the record's answers, as a chunk's file
// would hold them (write_kv_name()).
inline u64 kv_name_scalars(const KvSized &kv) { return 8 + kv.lin.S.fold.index.rows() * kv.lin.S.fold.index.answers; }
inline std::vector<E> kv_name_to_scalars(const Digest &root, const IndexRecord &rec) {
  std::vector<E> v;
  for (int i = 0; i < 8; i++) v.push_back(E::from(from_u64(root.w[i])));
  v.insert(v.end(), rec.y.begin(), rec.y.end());
  return v;
}
// False if the scalars are no table's name: a word that is not an element E::from(w) of a 32-bit w,
// another number of answers, or a key that contradicts itself (index_key_fault()).
inline bool kv_name_from_scalars(const std::vector<E> &v, const KvSized &kv, const Digest &configuration, IndexKey &key) {
  const IndexShape &shape = kv.lin.S.fold.index;
  if (v.size() != kv_name_scalars(kv)) return false;
  IndexKey read(shape, configuration, Digest{}, IndexRecord());
  for (int i = 0; i < 8; i++) {
    const u32 w = (u32)v[(size_t)i].c[0].v;
    const E back = E::from(from_u64(w));
    if (!(back.c[0] == v[(size_t)i].c[0] && back.c[1] == v[(size_t)i].c[1] && back.c[2] == v[(size_t)i].c[2])) return false;
    read.root.w[i] = w;
  }
  read.rec.y.assign(v.begin() + 8, v.end());
  if (index_key_fault(read)) return false;
  key = read;
  return true;
}
// With the joint tests: the session's close runs one shared chain for all its KV tables, with one
// proximity test on their folded rows (LinSized::joint_u), not one chain a table.
inline bool kv_one_shared_chain(const KvSized &kv) { return !kv.lin.joint_u.empty(); }

// A KV table's code has the rate of the weight table's code; 2^v rows, v at most the weight table's.
// Its random tail hides the columns that are ever opened on it: a KV table is read by one test only,
// its shared chain's (one-time, at the session's close), which opens S.fold.columns columns. The tail
// is sized to that number, found upward from 0 (more random coordinates lengthen the code, and the
// number of columns follows the code's rate and distances), and checked at the end.
// The setting of a KV table's test: the run's, but with the line kv-work (blocks/frame/parameters.h),
// if present, as the work bits of the positions drawn in its shared chain. Its request parts, on the
// chunks' chains, draw no positions at the shared scope, so they are priced as under the run's.
inline Setting kv_setting(const Sized &z) {
  Setting s = z.d.set;
  if (z.par.kv_lines) s.set_work(ErrorKind::QUERY, Scope::SHARED, z.par.kv_work);
  return s;
}

// joint: 0, or the most KV tables that one chunk reads: then a chunk's claims on them are tested
// by one joint test (kv_joint()), not by one test on each table.
inline KvSized kv_sized(const Sized &z, const KvMatrix &m, u64 joint = 0) {
  KvSized k;
  k.m = m, k.codes = z.proof_codes;
  if (!(k.refused = z.refused).empty()) return k;
  const Setting s = kv_setting(z);
  const Parameters &par = z.par;
  if (!m.rows || !m.claims || m.k_col < 1 || m.k_col > 40) return k.refused = "keys and values: the matrix has no rows, no claims, or no or too many columns", k;
  const unsigned v = std::min(par.table_rows_log, m.k_col - 1), k_lo = m.k_col - v;
  const unsigned rate_bits = par.table_log_n - ceil_log2(par.table_data + par.table_random);
  LinLines L;
  L.k_lo = k_lo, L.matrix_rows = m.rows;
  // The optional lines kv-folded, kv-omega, kv-own (blocks/frame/parameters.h) size the test's codes
  // to a KV table's short messages; without them it borrows the weight table's lines.
  if (par.kv_lines)
    L.folded = par.kv_folded, L.omega = par.kv_omega, L.own = par.kv_own;
  else
    L.folded = par.folded, L.omega = par.omega, L.own = par.own;
  L.requests = par.slots, L.one_time = true, L.batch_scopes = true;
  if (joint) L.joint = joint, L.masks_ahead = false;  // each claim's first fold has a fresh mask of the joint test
  const u64 most = std::max(m.claims, m.prefix_claims);
  L.input_mask_rows = Send::mask_rows_for(most + (most > 1 ? batt_masks(m.k_col) : 0), (size_t)1 << L.own.mask_log_ell, par.answers);
  if (!L.input_mask_rows) return k.refused = "keys and values: no number of mask rows holds the entries of a chunk's claims", k;
  u64 tail = 0;
  for (int turn = 0;; ++turn) {
    if (turn == 16) return k.refused = "keys and values: no random tail covers the columns that the table's test opens", k;
    TableSize &T = k.table;
    T = TableSize{};
    T.code.name = "keys and values";
    T.code.ell = (m.rows << k_lo) + (u64)E_DEGREE * par.answers;
    T.code.r = tail;
    T.code.log_n = ceil_log2(T.code.ell + T.code.r) + rate_bits;
    T.v = v, T.answers = par.answers;
    if (T.code.log_n > 32 || T.code.dim(s) > T.code.n()) return k.refused = "keys and values: data and random coordinates exceed the code's length", k;
    if (!size_session_table(s, T, par.slots, T.v + k_lo)) return k.refused = "keys and values: no distance holds the fold point's round at the target", k;
    KvSized x = k;
    x.lin = lin_sized(s, L, T, x.codes);
    if (!x.lin.refused.empty()) return k.refused = "keys and values: " + x.lin.refused, k;
    const u64 need = x.lin.S.fold.columns;
    if (hiding_positions(x.lin.S.fold.index.code) >= need) {
      k.lin = x.lin, k.codes = x.codes;
      break;
    }
    tail = std::max(tail + 1, tail_for(s, need));
  }
  const TableSize &T = k.table;
  // The weight table's conditions on pads (blocks/frame/hiding_conditions.h, "padding-entries"),
  // for a KV table: a row has room for the matrix's entries and the pads of its OOD answers; the
  // folded row's, Omega's and W's messages have room for their entries and their answers' pads.
  {
    const LinShape &S = k.lin.S;
    const u64 answers = par.answers, in_a_row = T.code.ell + T.code.r;
    const u64 room_u = (u64)S.fold.u.main_rows * k.codes.base[S.fold.u.code].ell, room_omega = (u64)S.omega.main_rows * k.codes.base[S.omega.code].ell;
    const u64 room_w = (u64)S.w.main_rows * k.codes.base[S.w.code].ell, columns = (u64)1 << S.k_col();
    if (T.code.ell < (S.matrix_rows << S.k_lo) + 3 * answers || room_u < in_a_row + answers || room_omega < S.matrix_rows + answers ||
        room_w < columns + (S.w.mask_rows ? 0 : answers))
      return k.refused = "keys and values: padding-entries: a message has no room for its entries and its answers' pads", k;
  }
  k.tree.name = "keys and values", k.tree.log_n = T.code.log_n, k.tree.leaf_bytes = ((u64)s.f_bytes) << T.v;
  return k;
}

// What is fixed for chunk number `chunk` of a session.
struct ChunkFixed {
  unsigned chunk = 0;
  ReqShape shape;  // the request's, with one index-mask message more at the start for each KV table that the chunk reads
  Planned first, second;
};

/* A plain value, like `Configured`, which it contains: the public files read for sessions. */
class SessionConfigured {
 public:
  const std::string &refused() const { return refused_; }
  const Configured &base() const { return *base_; }
  const KvSized &kv() const { return kv_; }
  unsigned most_chunks() const { return (unsigned)chunks_.size(); }
  const ChunkFixed &chunk(unsigned k) const {
    BLK_REQUIRE(k < chunks_.size(), "session: no such chunk");
    return chunks_[k];
  }
  const Planned &kv_shared() const { return kv_shared_; }
  // With kv_one_shared_chain(): the plan of the one shared chain of J tables, 1 <= J <= most_chunks().
  const Planned &kv_shared_of(size_t J) const {
    BLK_REQUIRE(J >= 1 && J < kv_shared_joint_.size(), "session: no shared chain of that many tables");
    return kv_shared_joint_[J];
  }
  const Planned &weight_shared() const { return base_->proof().chains[1].plan; }

 private:
  friend SessionConfigured configure_session(const std::vector<std::string> &files, ShapesOf shapes, KvOf kv_of);
  std::string refused_;
  std::shared_ptr<const Configured> base_;  // `Configured` has no default constructor for us
  KvSized kv_;
  std::vector<ChunkFixed> chunks_;
  Planned kv_shared_;
  std::vector<Planned> kv_shared_joint_;  // index J; [0] is kv_shared_, unused
};

inline SessionConfigured configure_session(const std::vector<std::string> &files, ShapesOf shapes, KvOf kv_of) {
  SessionConfigured c;
  c.base_ = std::make_shared<const Configured>(configure(files, shapes));
  if (!(c.refused_ = c.base_->refused()).empty()) return c;
  const Sized &z = c.base_->sized();
  const Parameters &par = z.par;
  const Setting &s = z.d.set;
  const Shapes sh = shapes(files, par);  // again, for the sub-proofs' planner, which `Configured` does not keep
  const Subproofs &sub = sh.sub;
  const KvShapes kvs = kv_of(files, par);
  if (!(c.refused_ = kvs.refused).empty()) return c;
  const unsigned most = kvs.most_chunks ? std::min<unsigned>(kvs.most_chunks, (unsigned)par.slots) : (unsigned)par.slots;
  // With the lines kv-folded etc. (a format of their own) a chunk that reads earlier tables tests
  // its claims on all the tables that it reads in one joint test.
  const u64 G = kv_groups(kvs.m);
  if (kvs.m.names_in_chain && kvs.name_links.size() != G) return c.refused_ = "keys and values: not one link for each table's name", c;
  c.kv_ = kv_sized(z, kvs.m, (par.kv_lines || kvs.joint) && kvs.m.prefix_claims ? most * G : 0);
  if (!(c.refused_ = c.kv_.refused).empty()) return c;
  const KvSized &kv = c.kv_;
  {
    Plan p = new_chain(kv_setting(z), Scope::SHARED, false);
    plan_chain_start(p, "keys and values: shared chain", false);
    lin_plan_shared(p, kv.codes, kv.lin, kv.tree);
    plan_seal(p, "keys and values: shared chain");
    c.kv_shared_ = p.finish();
    if (!c.kv_shared_->holds()) return c.refused_ = "keys and values: shared chain: " + c.kv_shared_->why_not(), c;
  }
  if (kv_one_shared_chain(kv)) {
    c.kv_shared_joint_.push_back(c.kv_shared_);
    for (unsigned J = 1; J <= most * G; J++) {
      Plan p = new_chain(kv_setting(z), Scope::SHARED, false);
      plan_chain_start(p, "keys and values: the shared chain", false);
      for (unsigned t = 0; t < J; t++) lin_plan_shared_fold(p, kv.codes, kv.lin, J, kv.tree);
      lin_plan_shared_joint(p, kv.codes, kv.lin, J);
      plan_seal(p, "keys and values: the shared chain");
      c.kv_shared_joint_.push_back(p.finish());
      if (!c.kv_shared_joint_.back()->holds()) return c.refused_ = "keys and values: the shared chain of " + std::to_string(J) + " tables: " + c.kv_shared_joint_.back()->why_not(), c;
    }
  }
  const ReqShape &base = c.base_->fixed().shape;
  unsigned leaf_class = 0;
  for (const ReqLink &l : base.link)
    for (const ReqMessage &m : l.messages) leaf_class = std::max(leaf_class, m.leaf_class + 1);
  for (const OracleNotice &n : base.at_start) leaf_class = std::max(leaf_class, n.leaf_class + 1);
  for (unsigned k = 0; k < most; k++) {
    if (kvs.before_chunk) kvs.before_chunk(k);
    ChunkFixed f;
    f.chunk = k, f.shape = base;
    const u64 u0 = kv_first_table(kv.m, k), u1 = kv_end_table(kv.m, k);
    const u64 jm = kv_joint(kv, k);
    const GroupSize &kv_own = jm ? kv.lin.joint[jm].stages[0].g : kv.lin.own.stages[0].g;
    for (u64 u = u0; u < u1; u++) {
      OracleNotice n = kv.lin.input;
      n.leaf_class = leaf_class + (unsigned)(u - u0);  // so a chunk that reads its own tables only has chunk 0's shape
      f.shape.at_start.push_back(n);
    }
    if (kv.m.names_in_chain)
      for (size_t g = 0; g < G; g++) {
        if (kvs.name_links[g] >= f.shape.link.size()) return c.refused_ = "keys and values: a table's name in a link that is not there", c;
        f.shape.link[kvs.name_links[g]].plain += (unsigned)kv_name_scalars(kv);
      }
    if (const char *fault = req_fault(kv.codes, f.shape)) return c.refused_ = std::string("chunk ") + std::to_string(k) + ": " + fault, c;
    {
      Plan p = new_chain(s, Scope::REQUEST, false);
      if (!kv.m.names_in_chain)
        for (u64 g = 0; g < G; g++) plan_table_name(p, "keys and values", kv.table);
      plan_chain_start(p, "first chain", true);
      ReqSizes rz{z.d.link.group, z.d.last.stages, sub.open_rows, z.batch.own.stages[0].g, {}};
      rz.at_start_each.push_back(z.batch.own.stages[0].g);
      for (u64 u = u0; u < u1; u++) rz.at_start_each.push_back(kv_own);
      req_plan(p, kv.codes, f.shape, rz, sub.plan);
      if (sub.after_links) sub.after_links(p), p.begin_scope(Scope::REQUEST);
      if (kvs.after_links) kvs.after_links(p, k), p.begin_scope(Scope::REQUEST);
      plan_member_rows(p, "rows on the table", sub.pending_rows, z.batch.S.k_col());
      lin_plan_first(p, kv.codes, z.batch);
      for (u64 u = u0; u < u1; u++) {
        plan_member_rows(p, "rows on keys and values", kv_claims_on_table(kv.m, u, k), kv.lin.S.k_col());
        lin_plan_first(p, kv.codes, kv.lin, jm);
      }
      plan_seal(p, "first chain");
      f.first = p.finish();
    }
    {
      Plan p = new_chain(s, Scope::REQUEST, false);
      plan_chain_start(p, "second chain", true);
      lin_plan_second(p, kv.codes, z.batch, tree_sizes(kv.codes, {z.batch.input}));
      if (jm)
        lin_plan_joint(p, kv.codes, kv.lin, jm, tree_sizes(kv.codes, {kv.lin.input}));
      else
        for (u64 u = u0; u < u1; u++) lin_plan_second(p, kv.codes, kv.lin, tree_sizes(kv.codes, {kv.lin.input}));
      f.second = p.finish();
    }
    for (const Planned *pl : {&f.first, &f.second})
      if (!(*pl)->holds()) return c.refused_ = "chunk " + std::to_string(k) + ": " + (*pl)->why_not(), c;
    c.chunks_.push_back(std::move(f));
  }
  if (kvs.before_chunk) kvs.before_chunk(0);
  return c;
}

// A chunk's first chain's public inputs: those of a proof file's first chain, with the session's
// codes, and LIN's on each KV table that it reads (kv[i]: table kv_first_table() + i). With
// KvMatrix::names_in_chain the chunk's own tables' `table` is empty here: bind_chunk_second() binds
// it, from the names that the chain carried.
struct ChunkPublic {
  RequestPublic r;
  Public<LinShape> kv_shape;
  Public<u64> kv_claims, kv_prefix_claims, kv_groups, kv_names_in_chain;
  Public<u64> chunk;
  std::vector<LinPublic> kv;
  Public<std::vector<IoppStage>> kv_joint;  // bound only if the chunk has a joint test (kv_joint())
};
// Parameters, then statement: the weight table, the leaf table's number, the request, its file's
// words, the chunk's number and the names of the KV tables that it reads (`kv_names`, numbered as
// the session numbers its tables): all of them, or with KvMatrix::names_in_chain those before its
// own (kv_own_table()).
inline ChunkPublic bind_chunk(Binder &b, const SessionConfigured &c, unsigned k, const IndexName &weights, u32 entry, const std::vector<u8> &request,
                              const std::vector<u8> &file_words, const std::vector<IndexName> &kv_names, const MoreParameters &more) {
  const KvMatrix &m = c.kv().m;
  const u64 named_end = m.names_in_chain ? kv_own_table(m, k) : kv_end_table(m, k);
  BLK_REQUIRE(kv_names.size() >= named_end, "session: a chunk is bound without the KV tables before it");
  const RequestFixed &f = c.base().fixed();
  ChunkPublic x;
  x.r.configuration = b.configuration(f.configuration);
  lin_bind_parameters(b, c.kv().codes, f.lin, x.r.lin);
  x.r.shape = b.parameter("request's shape", c.chunk(k).shape);
  x.r.layout = b.parameter("layout", f.layout);
  x.r.identifiers = b.parameter("links' identifiers", f.identifiers);
  x.r.pending_rows = b.parameter("pending rows", f.pending_rows);
  x.r.binding = b.parameter("binding tree", f.binding);
  x.kv_shape = b.parameter("the test on a table of keys and values", c.kv().lin.S);
  x.kv_claims = b.parameter("rows on a table of keys and values", c.kv().m.claims);
  x.kv_prefix_claims = b.parameter("rows on an earlier table of keys and values", c.kv().m.prefix_claims);
  x.kv_groups = b.parameter("tables of keys and values of a chunk", kv_groups(m));
  x.kv_names_in_chain = b.parameter("a chunk's tables named in its first chain", (u64)m.names_in_chain);
  if (const u64 jm = kv_joint(c.kv(), k)) x.kv_joint = b.parameter("the joint test on tables of keys and values", c.kv().lin.test_joint[jm]);
  if (more) more(b);
  bind_request_statement(b, x.r, weights, entry, request, file_words);
  x.chunk = b.statement("chunk", (u64)k);
  for (u64 u = kv_first_table(m, k); u < kv_end_table(m, k); u++) {
    LinPublic l;
    l.codes = x.r.lin.codes, l.shape = x.kv_shape;
    if (u < named_end) l.table = b.statement("a table of keys and values", kv_names[u]);  // in order: table 0 first
    x.kv.push_back(l);
  }
  return x;
}
// The weight table's shared chain of a session: as a proof file's, with the session's codes.
inline LinPublic bind_session_weight_shared(Binder &b, const SessionConfigured &c, const IndexName &weights, const LinBindingRoot &root) {
  b.configuration(c.base().fixed().configuration);
  return lin_bind_shared(b, c.kv().codes, c.base().fixed().lin, weights, root);
}
inline LinPublic bind_kv_shared(Binder &b, const SessionConfigured &c, const IndexName &table, const LinBindingRoot &root) {
  b.configuration(c.base().fixed().configuration);
  return lin_bind_shared(b, c.kv().codes, c.kv().lin.S, table, root);
}
// With kv_one_shared_chain(): the one shared chain of the tables names[0 .. J - 1], each with the
// root of its binding tree. The chain's random bytes are table 0's root, whose tree holds every
// chunk's seal. `test`: the joint test of their folded rows (LinSized::test_joint_u[J]).
inline std::vector<LinPublic> bind_kv_shared_all(Binder &b, const SessionConfigured &c, const std::vector<IndexName> &names, const std::vector<LinBindingRoot> &roots,
                                                 Public<std::vector<IoppStage>> &test) {
  const size_t J = names.size();
  BLK_REQUIRE(J >= 1 && roots.size() == J && J < c.kv().lin.test_joint_u.size(), "session: a shared chain of keys and values without its tables");
  b.configuration(c.base().fixed().configuration);
  LinPublic x0;
  lin_bind_parameters(b, c.kv().codes, c.kv().lin.S, x0);
  test = b.parameter("the joint test of the tables' folded rows", c.kv().lin.test_joint_u[J]);
  std::vector<LinPublic> xs;
  for (size_t t = 0; t < J; t++) {
    LinPublic x = x0;
    lin_bind_table(b, names[t], x);
    const Public<Digest> root = b.statement("the binding tree's root", roots[t].digest());
    if (!t) b.random_bytes_are(root);
    x.places = roots[t].places();
    xs.push_back(x);
  }
  return xs;
}
// A chunk's second chain follows its own seal, the weight table's shared chain and the KV shared
// chains of the tables that it reads, in order (with kv_one_shared_chain(), the one chain). With
// KvMatrix::names_in_chain it then binds the names of the chunk's own tables (`own_names`, in
// order, as its first chain carried them) into its LIN instances on them (x: ChunkPublic::kv).
inline void bind_chunk_second(Binder &b, const SessionConfigured &c, const Sealed &own, const Sealed &weights, const std::vector<Sealed> &kv, unsigned k = 0,
                              std::vector<LinPublic> *x = nullptr, const std::vector<IndexName> &own_names = {}) {
  b.configuration(c.base().fixed().configuration);
  b.follows(own), b.follows(weights);
  for (const Sealed &s : kv) b.follows(s);
  const KvMatrix &m = c.kv().m;
  if (!m.names_in_chain) return;
  BLK_REQUIRE(x && own_names.size() == kv_groups(m) && x->size() == kv_end_table(m, k) - kv_first_table(m, k), "session: a chunk's second chain without its own tables' names");
  const size_t first_own = (size_t)(kv_own_table(m, k) - kv_first_table(m, k));
  for (size_t g = 0; g < own_names.size(); g++) (*x)[first_own + g].table = b.statement("a table of keys and values of this chunk", own_names[g]);
}
// The binding tree of a KV table: as the weight table's (`slots` places); chunk k stands at place k.
inline LinBindingShape kv_binding_shape(const SessionConfigured &c) { return c.base().fixed().binding; }

// A KV table's name as a chunk's file holds it: root, then the record's answers.
inline void write_kv_name(Writer &w, const Digest &root, const IndexRecord &rec) {
  w.put(root);
  for (const E &y : rec.y) w.put(y);
}
inline bool read_kv_name(Reader &r, const SessionConfigured &c, IndexKey &key) {
  const IndexShape &shape = c.kv().lin.S.fold.index;
  IndexKey read(shape, c.base().fixed().configuration, Digest{}, IndexRecord());
  if (!r.get(read.root)) return false;
  read.rec.y.resize(shape.rows() * shape.answers);
  for (E &y : read.rec.y)
    if (!r.get(y)) return false;
  if (index_key_fault(read)) return r.refuse(), false;
  key = read;
  return true;
}

/* The links' callback for a chunk: as `LinksCheck` (blocks/frame/check.h), and it also hands out
   the masks' messages of the claims on KV tables (`kv_masks`, ids of the at_start messages, one for
   each table t that the chunk reads, from kv_first_read() on) and those claims (`kv_pending[i]` on
   table kv_first_read() + i, kv_claims_on() each). */
struct KvLinksResult : LinksResult {
  std::vector<OracleId> kv_masks;
  std::vector<std::vector<TensorRow>> kv_pending;
  // With KvMatrix::names_in_chain: for each of the chunk's own tables, in order, the plain scalars
  // that name it (kv_name_scalars() of them), as the link KvShapes::name_links[g] received them.
  std::vector<std::vector<E>> kv_own_names;
};
using KvLinksCheck = std::function<bool(VerifierContext &, const ChunkPublic &, unsigned chunk, KvLinksResult &)>;

struct ChunkInput {
  std::vector<u8> request, file_words;
  E reply = E::zero();
  const std::vector<u8> *file = nullptr;  // the chunk's file, whole
};

/* Checks a whole session: chunks 0 .. J - 1 (J = chunks.size(), 1 to most_chunks()) and the
   session's file. YES or YES_WITH_WORK as `check_proof` gives them, for every chunk; otherwise NO,
   `why` the first reason and `*bad` the chunk (-1: the session's file or the session as a whole).
   `tested`: the weight table, as for `check_proof`. */
[[nodiscard]] inline ProofVerdict check_session(const SessionConfigured &c, const TestedTable &tested, u32 entry, const std::vector<ChunkInput> &chunks, const std::vector<u8> &session_file,
                                                const KvLinksCheck &links, const MoreParameters &more, const char *&why, int *bad = nullptr) {
  int dummy = 0;
  int &at = bad ? *bad : dummy;
  at = -1;
  if (!c.refused().empty()) return why = "the public files are not admitted for sessions", ProofVerdict::NO;
  if (!tested.tested_under()) return why = "the weight table has passed no check", ProofVerdict::NO;
  const size_t J = chunks.size();
  if (J < 1 || J > c.most_chunks()) return why = "a session has 1 to slots chunks", ProofVerdict::NO;
  const IndexReader &table = tested.reader();
  const IndexName weights{table.commitment(), table.record()};
  const KvSized &kv = c.kv();
  const KvMatrix &m = kv.m;
  const u64 G = kv_groups(m), NT = J * G;  // the session's tables: chunk t's table g is t G + g
  const Digest configuration = c.base().fixed().configuration;
  VerifierSession session;
  struct Chunk {
    std::unique_ptr<Reader> file;
    std::unique_ptr<Binder> first_b;
    std::unique_ptr<VerifierRounds> first_ch;
    std::unique_ptr<VerifierContext> first_V;
    ChunkPublic x;
    LinFirst w_first;
    std::vector<LinFirst> kv_first;
    Sealed seal;
    LinBindingRoot w_root;
    std::vector<LinBindingRoot> kv_root;  // index: the session's table number
    std::vector<IndexName> own_names;
  };
  std::vector<Chunk> ch(J);
  std::vector<IndexKey> keys;  // index: the session's table number, as the chunks name them
  std::vector<IndexName> names;
  auto no = [&](int where, const VerifierRounds *r, const char *text) { return at = where, why = r && r->why() ? r->why() : text, ProofVerdict::NO; };
  for (size_t k = 0; k < J; k++) {
    Chunk &q = ch[k];
    if (!chunks[k].file) return no((int)k, nullptr, "a chunk's file is missing");
    q.file.reset(new Reader(chunks[k].file->data(), chunks[k].file->size()));
    u32 made_on = 0;
    if ((why = read_head(*q.file, TAG_CHUNK, made_on))) return at = (int)k, ProofVerdict::NO;
    if (made_on != entry) return no((int)k, nullptr, "the chunk was made on another stored copy of the table");
    if (!m.names_in_chain)
      for (u64 g = 0; g < G; g++) {
        IndexKey key;
        if (!read_kv_name(*q.file, c, key)) return no((int)k, nullptr, "the chunk's table of keys and values: its root and record");
        keys.push_back(key), names.push_back(IndexName{key.commitment(), key.rec});
      }
    q.first_b.reset(new Binder(LABEL_CHUNK_FIRST_CHAIN, c.chunk((unsigned)k).first));
    q.x = bind_chunk(*q.first_b, c, (unsigned)k, weights, entry, chunks[k].request, chunks[k].file_words, names, more);
    q.first_ch.reset(new VerifierRounds(*q.first_b, *q.file, session));
    q.first_V.reset(new VerifierContext(q.x.r.lin.codes, *q.first_ch));
    KvLinksResult r;
    if (!links(*q.first_V, q.x, (unsigned)k, r)) return no((int)k, q.first_ch.get(), "first chain: the links");
    BLK_REQUIRE(r.replied, "session: the links hand out no reply");
    if (!(r.reply == chunks[k].reply)) return no((int)k, nullptr, "the chunk's proof is about another reply");
    BLK_REQUIRE(r.pending.size() == q.first_ch->get(q.x.r.pending_rows), "session: the links leave another number of rows on the table than the first query says");
    if (m.names_in_chain) {
      BLK_REQUIRE(r.kv_own_names.size() == G, "session: the links hand out another number of names of the chunk's tables");
      for (u64 g = 0; g < G; g++) {
        IndexKey key;
        if (!kv_name_from_scalars(r.kv_own_names[g], kv, configuration, key)) return no((int)k, nullptr, "first chain: the name of a table of keys and values");
        keys.push_back(key), names.push_back(IndexName{key.commitment(), key.rec});
        q.own_names.push_back(names.back());
      }
    }
    const u64 u0 = kv_first_table(m, (unsigned)k), u1 = kv_end_table(m, (unsigned)k);
    const size_t nt = (size_t)(u1 - u0);
    BLK_REQUIRE(r.kv_masks.size() == nt && r.kv_pending.size() == nt, "session: the links leave claims on another number of tables of keys and values");
    for (size_t i = 0; i < nt; i++)
      BLK_REQUIRE(r.kv_pending[i].size() == kv_claims_on_table(m, u0 + i, (unsigned)k), "session: the links leave another number of claims on a table of keys and values");
    if (!member_first_verify(*q.first_V, q.x.r.lin, r.index_masks, std::move(r.pending), q.w_first)) return no((int)k, q.first_ch.get(), "first chain: the rows on the table");
    q.kv_first.resize(nt);
    const bool joint = kv_joint(kv, (unsigned)k) != 0;
    for (size_t i = 0; i < nt; i++)
      if (!member_first_verify(*q.first_V, q.x.kv[i], r.kv_masks[i], std::move(r.kv_pending[i]), q.kv_first[i], joint && i ? q.kv_first[0].own : NONE_ID))
        return no((int)k, q.first_ch.get(), "first chain: the rows on keys and values");
    if (!q.first_ch->seal(R_SEAL, q.seal) || !q.first_ch->finish_inside_a_file()) return no((int)k, q.first_ch.get(), "first chain: its end");
    // A chunk stands at place k of every binding tree: in the weight table's, and in that of each KV
    // table that it reads. So no two chunks share a leaf, and no chunk stands for another.
    auto at_own_place = [&](const Reader &file) {
      Reader ahead = file;
      u64 place = 0;
      return ahead.get_u64(place) && place == k;
    };
    if (!at_own_place(*q.file)) return no((int)k, nullptr, "the chunk's place in the weight table's binding tree is not its number");
    if (!lin_binding_root(*q.file, q.first_ch->get(q.x.r.binding), q.first_ch->configuration(), q.seal.digest(), q.w_root)) return no((int)k, nullptr, "the chunk's place in its batch");
    if (k && !(q.w_root.digest() == ch[0].w_root.digest())) return no((int)k, nullptr, "the chunks lead to different binding trees of the weight table");
    q.kv_root.resize((size_t)u1);  // filled for the tables that the chunk reads
    for (u64 u = u0; u < u1; u++) {
      if (!at_own_place(*q.file)) return no((int)k, nullptr, "the chunk's place in the binding tree of a table of keys and values is not its number");
      if (!lin_binding_root(*q.file, kv_binding_shape(c), q.first_ch->configuration(), q.seal.digest(), q.kv_root[(size_t)u])) return no((int)k, nullptr, "the chunk's place in the binding tree of a table of keys and values");
    }
  }
  BLK_REQUIRE(keys.size() == NT && names.size() == NT, "session: not one name for each table");
  // Table u's binding tree, as its own chunk leads to it.
  auto root_of = [&](u64 u) -> const LinBindingRoot & { return ch[kv_chunk_of(m, u)].kv_root[(size_t)u]; };
  // The session's file: the weight table's shared chain, once for all chunks, then the KV tables'.
  Reader sfile(session_file.data(), session_file.size());
  if ((why = read_head(sfile, TAG_SESSION))) return ProofVerdict::NO;
  Binder w_b(LABEL_PROOF_SHARED_CHAIN, c.weight_shared());
  const LinPublic w_x = bind_session_weight_shared(w_b, c, weights, ch[0].w_root);
  VerifierRounds w_ch(w_b, sfile, session);
  VerifierContext w_V(w_x.codes, w_ch);
  LinShared w_shared;
  Sealed w_seal;
  if (!lin_shared_verify(w_V, w_x, TableTest::LATER, tested, w_shared)) return no(-1, &w_ch, "the weight table's shared chain");
  if (!lin_shared_tests_verify(w_V, w_x, w_shared)) return no(-1, &w_ch, "the weight table's shared chain: a proximity test");
  if (!w_ch.seal(R_SEAL, w_seal) || !w_ch.finish_inside_a_file()) return no(-1, &w_ch, "the weight table's shared chain: its end");
  w_V.st.require_all_tested();
  struct Table {
    std::unique_ptr<Binder> b;
    std::unique_ptr<VerifierRounds> chn;
    std::unique_ptr<VerifierContext> V;
    LinPublic x;
    LinShared shared;
    Sealed seal;
  };
  std::vector<Table> tb((size_t)NT);
  for (u64 u = 0; u < NT; u++)
    for (size_t k = kv_chunk_of(m, u) + 1; k < J; k++)
      if (kv_first_table(m, (unsigned)k) <= u && !(ch[k].kv_root[(size_t)u].digest() == root_of(u).digest()))
        return no((int)k, nullptr, "the chunks lead to different binding trees of a table of keys and values");
  // With one shared chain for all tables: tb[0] holds its binder, rounds, context and seal; every
  // table's LinShared is in tb[u].shared, and its context is tb[0].V.
  const bool one_chain = kv_one_shared_chain(kv);
  if (one_chain) {
    Table &q = tb[0];
    std::vector<LinBindingRoot> roots_j;
    for (u64 u = 0; u < NT; u++) roots_j.push_back(root_of(u));
    Public<std::vector<IoppStage>> test;
    q.b.reset(new Binder(LABEL_KV_SHARED_CHAIN, c.kv_shared_of((size_t)NT)));
    const std::vector<LinPublic> xs = bind_kv_shared_all(*q.b, c, names, roots_j, test);
    q.chn.reset(new VerifierRounds(*q.b, sfile, session));
    q.V.reset(new VerifierContext(xs[0].codes, *q.chn));
    std::vector<LinShared *> all;
    for (u64 u = 0; u < NT; u++) {
      tb[(size_t)u].x = xs[(size_t)u];
      if (!lin_shared_verify(*q.V, xs[(size_t)u], TableTest::ONE_TIME, TableRead(keys[(size_t)u]), tb[(size_t)u].shared, u ? tb[0].shared.group_u : NONE_ID))
        return no(-1, q.chn.get(), "the shared chain of keys and values");
      all.push_back(&tb[(size_t)u].shared);
    }
    if (!lin_shared_joint_tests_verify(*q.V, q.V->ch.get(test), kv.lin.S.choice, all)) return no(-1, q.chn.get(), "the shared chain of keys and values: the joint test");
    if (!q.chn->seal(R_SEAL, q.seal) || !q.chn->finish_inside_a_file()) return no(-1, q.chn.get(), "the shared chain of keys and values: its end");
    q.V->st.require_all_tested();
  }
  for (u64 u = 0; u < NT && !one_chain; u++) {
    Table &q = tb[(size_t)u];
    q.b.reset(new Binder(LABEL_KV_SHARED_CHAIN, c.kv_shared()));
    q.x = bind_kv_shared(*q.b, c, names[(size_t)u], root_of(u));
    q.chn.reset(new VerifierRounds(*q.b, sfile, session));
    q.V.reset(new VerifierContext(q.x.codes, *q.chn));
    if (!lin_shared_verify(*q.V, q.x, TableTest::ONE_TIME, TableRead(keys[(size_t)u]), q.shared)) return no(-1, q.chn.get(), "a shared chain of keys and values");
    if (!lin_shared_tests_verify(*q.V, q.x, q.shared)) return no(-1, q.chn.get(), "a shared chain of keys and values: a proximity test");
    if (!q.chn->seal(R_SEAL, q.seal) || !q.chn->finish_inside_a_file()) return no(-1, q.chn.get(), "a shared chain of keys and values: its end");
    q.V->st.require_all_tested();
  }
  if (!sfile.at_end()) return no(-1, nullptr, "the session's file has bytes behind its last chain");
  for (size_t k = 0; k < J; k++) {
    Chunk &q = ch[k];
    const u64 u0 = kv_first_table(m, (unsigned)k), u1 = kv_end_table(m, (unsigned)k);
    std::vector<Sealed> kv_seals;
    if (one_chain)
      kv_seals.push_back(tb[0].seal);
    else
      for (u64 u = u0; u < u1; u++) kv_seals.push_back(tb[(size_t)u].seal);
    Binder b(LABEL_CHUNK_SECOND_CHAIN, c.chunk((unsigned)k).second);
    bind_chunk_second(b, c, q.seal, w_seal, kv_seals, (unsigned)k, &q.x.kv, q.own_names);
    VerifierRounds second_ch(b, *q.file, session);
    VerifierContext V = lin_go_on(std::move(*q.first_V), second_ch);
    LinSecond second;
    if (!lin_second_verify(V, q.x.r.lin, q.w_first, w_V, w_shared, second)) return no((int)k, &second_ch, "second chain");
    if (!lin_second_tests_verify(V, q.x.r.lin, q.w_first, second)) return no((int)k, &second_ch, "second chain: a proximity test");
    const bool joint = kv_joint(kv, (unsigned)k) != 0;
    std::vector<LinFirst *> firsts;
    for (u64 u = u0; u < u1; u++) {
      const size_t i = (size_t)(u - u0);
      LinSecond s2;
      if (!lin_second_verify(V, q.x.kv[i], q.kv_first[i], *tb[one_chain ? 0 : (size_t)u].V, tb[(size_t)u].shared, s2)) return no((int)k, &second_ch, "second chain: keys and values");
      if (joint)
        firsts.push_back(&q.kv_first[i]);
      else if (!lin_second_tests_verify(V, q.x.kv[i], q.kv_first[i], s2))
        return no((int)k, &second_ch, "second chain: keys and values, a proximity test");
    }
    if (joint && !lin_joint_tests_verify(V, V.ch.get(q.x.kv_joint), kv.lin.S.choice, firsts))
      return no((int)k, &second_ch, "second chain: keys and values, the joint test");
    if (!second_ch.finish()) return no((int)k, &second_ch, "second chain: its end");
    V.st.require_all_tested();
  }
  if (!session.accepted()) return no(-1, nullptr, "a chain of the session was refused");
  why = nullptr;
  return c.base().needs_work() ? ProofVerdict::YES_WITH_WORK : ProofVerdict::YES;
}

// For a stage that does not test the weight table itself (as check_proof_if_tested(),
// blocks/frame/check.h): the session's verdict holds only if the table passes its own test.
inline TestedTable session_table_as_if_tested(const UnprovedTable &t) { return t.as_if_tested(); }
[[nodiscard]] inline IfTested check_session_if_tested(const SessionConfigured &c, const UnprovedTable &table, u32 entry, const std::vector<ChunkInput> &chunks, const std::vector<u8> &session_file,
                                                      const KvLinksCheck &links, const MoreParameters &more, const char *&why, int *bad = nullptr) {
  const ProofVerdict verdict = check_session(c, session_table_as_if_tested(table), entry, chunks, session_file, links, more, why, bad);
  if (verdict == ProofVerdict::NO) return IfTested::NO;
  why = IF_TESTED_WHY;
  return verdict == ProofVerdict::YES ? IfTested::YES_IF_THE_TABLE_IS_TESTED : IfTested::YES_WITH_WORK_IF_THE_TABLE_IS_TESTED;
}

}  // namespace blk
