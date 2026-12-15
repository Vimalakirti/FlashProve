// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// IndexCpu keeps a committed table (`Index` in identifiers) entirely in memory. It implements the
// prover's interface to such tables, `IndexHolder` (blocks/iop/foldeq.h). For toy sizes, and as the
// reference for GPU implementations (compared in prover/hash_commitment/tests/hf_lin_side_test.cu).
#pragma once
#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "base.h"
#include "code/code.h"
#include "engine/table.h"
#include "field/field.h"
#include "field/mle.h"
#include "iop/foldeq.h"
#include "tree/opening.h"

namespace blk {

// Stand-in for the configuration digest (the hash of the public files) in runs without them. It is
// part of the table's name(). Hash chains (Fiat-Shamir transcripts) that read the table must use
// the same digest.
inline Digest toy_configuration() {
  Digest d{};
  d.w[0] = 0x00796f74;
  return d;
}

// Runs body(from, to) over [0, n) in pieces whose bounds are multiples of `align`, on up to 32
// threads (one if n is small). Each piece writes only its own range; nothing draws from Coins.
template <class Body> inline void index_cpu_pieces(u64 n, u64 align, Body body) {
  const u64 most = std::max<u64>(1, std::min<u64>(32, std::thread::hardware_concurrency()));
  const u64 per = std::max<u64>(align, (n / most + align - 1) / align * align);
  if (n <= per) return body((u64)0, n);
  std::vector<std::thread> threads;
  for (u64 from = 0; from < n; from += per) threads.emplace_back([&body, from, n, per] { body(from, std::min(n, from + per)); });
  for (std::thread &t : threads) t.join();
}

// An allocator whose resize() leaves trivially constructible entries unset: IndexCpu writes every
// entry of its rows itself, and the encoding threads, not one thread's zero fill, then touch the
// codewords' pages first (gigabytes at T = 1024).
template <class T> struct IndexCpuNoFill : std::allocator<T> {
  template <class U> struct rebind {
    using other = IndexCpuNoFill<U>;
  };
  IndexCpuNoFill() = default;
  template <class U> IndexCpuNoFill(const IndexCpuNoFill<U> &) noexcept {}
  template <class U> void construct(U *p) noexcept { ::new ((void *)p) U; }
  template <class U, class... A> void construct(U *p, A &&...a) { ::new ((void *)p) U(std::forward<A>(a)...); }
};

class IndexCpu : public IndexHolder {
 public:
  // rows: s.rows() = 2^s.v rows of s.plain() entries over F. Draws from `coins`, in this order:
  // random tails (the random entries encoded with each row's message), pads (they mask the answers
  // of record(), the committer's answers to out-of-domain samples of each row), the tree's salts.
  IndexCpu(const IndexShape &s, const Table &rows, Coins &coins, const Digest &configuration = toy_configuration())
      : shape_(s) {
    side_.push_back(encode_side(rows, coins));
    commit(coins, configuration);
  }
  // The same table with its tree's leaves made elsewhere (a GPU), and its codewords later, by
  // encode_words(), which must be called before the first open(). The coins are drawn as by the
  // constructor above, in the same order. leaves(message, tail, salts, out) is handed the rows'
  // messages (pads included) and random tails, row by row, and the tree's salts, salt_bytes for each
  // position; it must write out[x] for each of the n positions x as OracleTree::set_leaf() hashes
  // the column of the codewords at x.
  using Leaves = std::function<void(const F *message, const F *tail, const u8 *salts, Digest *out)>;
  IndexCpu(const IndexShape &s, const Table &rows, Coins &coins, const Digest &configuration, const Leaves &leaves) : shape_(s) {
    side_.push_back(draw_side(rows, coins));
    tree_.reset(new OracleTree(index_tree(shape_, configuration), coins));
    std::vector<Digest> out(shape_.code.n());
    leaves(side_[0].message.data(), side_[0].tail.data(), tree_->salts(), out.data());
    root_ = tree_->finish_with(std::move(out));
  }
  // After the second constructor: the codewords, on up to 32 threads (index_cpu_pieces()).
  void encode_words() {
    Side &s = side_[0];
    if (!s.word.empty()) return;
    s.word.resize(shape_.rows() * shape_.code.n());
    encode_rows(s);
  }
  // The rows' messages (the table's entries, pads), random tails and codewords are private.
  ~IndexCpu() override {
    for (Side &s : side_)
      for (Row *v : {&s.message, &s.tail, &s.word})
        if (!v->empty()) explicit_bzero(v->data(), v->size() * sizeof(F));
  }

  const IndexShape &shape() const override { return shape_; }
  std::vector<u8> commitment() const override { return digest_bytes(root_); }
  std::vector<u8> name() const override { return index_name(root_, shape_, tree_->shape().parameters); }
  Digest configuration() const override { return tree_->shape().parameters; }
  const Digest &root() const { return root_; }
  // For tests: entry p of row r's message, pads included.
  F message_entry(u64 r, size_t p) const { return side_[0].message[r * shape_.code.ell + p]; }
  // What a verifier has of this table. This key counts as untested. That is enough for the table's
  // one-time test (the proximity test of the committed word) and for a LINK proof in which this is
  // the further table: the proof ties it to a tested one. A later test on the table, and a LINK
  // proof in which this is the first table, need a `TestedTable` (foldeq.h) from check_key(),
  // check_entry() or, for tests, on_a_tests_word(). Given this key instead, no such run is
  // accepted: foldeq_columns_verify() ends the process, unless the proof was rejected before.
  IndexKey key() { return IndexKey(shape_, tree_->shape().parameters, root_, record()); }

  IndexRecord record() override { return record_at(record_seeds(shape_, name())); }

  // Counts the columns that proofs open, up to the limit hiding_positions(shape_.code), as
  // IndexHolder::begin() (foldeq.h) asks; false: these columns would pass the limit. The count is
  // kept in this object only, not durably. open() and fold() do not check that begin() was called.
  bool begin(u64 columns) override {
    if (columns > hiding_positions(shape_.code) - spent_) return false;
    spent_ += columns;
    return true;
  }
  u64 columns_left() const { return hiding_positions(shape_.code) - spent_; }

  void fold(const E *gamma, std::vector<E> &message, std::vector<E> &tail, BlockSums *blocks) override {
    const Side &s = side_[speaker_];
    std::vector<E> w(shape_.rows());
    eq_table(gamma, shape_.v, w.data());
    message.assign(shape_.code.ell, E::zero());
    tail.assign(shape_.code.r, E::zero());
    // Entry by entry on up to 32 threads, each summing its own entries over the rows in order.
    const size_t ell = shape_.code.ell, rr = shape_.code.r;
    index_cpu_pieces(ell, 64, [&](u64 from, u64 to) {
      for (u64 r = 0; r < shape_.rows(); r++)
        for (u64 j = from; j < to; j++) message[j] += w[r] * s.message[r * ell + j];
    });
    index_cpu_pieces(rr, 64, [&](u64 from, u64 to) {
      for (u64 r = 0; r < shape_.rows(); r++)
        for (u64 j = from; j < to; j++) tail[j] += w[r] * s.tail[r * rr + j];
    });
    if (blocks) block_sums(message, *blocks);
  }

  void open(const PositionList &at, Writer &file, std::vector<F> &columns) override {
    Opening o;
    BLK_REQUIRE(!side_[0].word.empty(), "table: opened before its codewords were made (encode_words())");
    tree_->open(at, o, [this](u64 x, std::vector<F> &column) { column = column_at(x); });
    write_opening(file, tree_->shape(), at, o);
    columns = std::move(o.columns);  // the table has no mask rows: a column is its main symbols
  }

 private:
  IndexRecord record_at(std::vector<SampleSeed> seed) const {
    IndexRecord rec;
    // Row by row on up to 32 threads; rec.y keeps the order row, then answer.
    const unsigned A = shape_.answers;
    rec.y.assign(shape_.rows() * A, E::zero());
    index_cpu_pieces(shape_.rows(), 1, [&](u64 from, u64 to) {
      for (u64 r = from; r < to; r++)
        for (unsigned i = 0; i < A; i++) rec.y[r * A + i] = record_value(shape_, seed[i], i, &side_[0].message[r * shape_.code.ell]);
    });
    return rec;
  }
  using Row = std::vector<F, IndexCpuNoFill<F>>;
  struct Side {
    Row message, tail, word;  // row by row; every entry is written in encode_side()
  };
  // The messages, pads drawn, and the random tails; no codewords.
  Side draw_side(const Table &rows, Coins &coins) const {
    const Code &c = shape_.code;
    BLK_REQUIRE(!index_fault(shape_), "table: not a shape");
    BLK_REQUIRE(rows.deg == 1 && rows.rows == shape_.rows() && rows.len == shape_.plain(), "table: the rows do not fit the shape");
    Side s;
    s.message.resize(shape_.rows() * c.ell), s.tail.resize(shape_.rows() * c.r);
    coins.fill(s.tail.data(), s.tail.size());
    // The coins are drawn in one order, row by row, before the rows are encoded side by side.
    for (u64 r = 0; r < shape_.rows(); r++) {
      F *m = &s.message[r * c.ell];
      std::copy(&rows.a[r * rows.len], &rows.a[r * rows.len] + rows.len, m);
      coins.fill(m + shape_.plain(), shape_.pads());
    }
    return s;
  }
  Side encode_side(const Table &rows, Coins &coins) const {
    const Code &c = shape_.code;
    Side s = draw_side(rows, coins);
    s.word.resize(shape_.rows() * c.n());
    encode_rows(s);
    return s;
  }
  void encode_rows(Side &s) const {
    const Code &c = shape_.code;
    const Encoder enc(c);
    index_cpu_pieces(shape_.rows(), 1, [&](u64 from, u64 to) {
      for (u64 r = from; r < to; r++) enc.encode(&s.message[r * c.ell], s.tail.data() + r * c.r, &s.word[r * c.n()]);
    });
  }
  std::vector<F> column_at(u64 x) const {
    const Side &s = side_[0];
    std::vector<F> column(shape_.rows());
    for (u64 r = 0; r < shape_.rows(); r++) column[r] = s.word[r * shape_.code.n() + x];
    return column;
  }
  void commit(Coins &coins, const Digest &configuration) {
    tree_.reset(new OracleTree(index_tree(shape_, configuration), coins));
    // Pieces of whole multiples of 64 leaves: OracleTree marks set leaves in a std::vector<bool>.
    index_cpu_pieces(shape_.code.n(), 64, [&](u64 from, u64 to) {
      for (u64 x = from; x < to; x++) {
        const std::vector<F> column = column_at(x);
        tree_->set_leaf(x, column.data(), column.size());
      }
    });
    root_ = tree_->finish();
  }

  IndexShape shape_;
  std::vector<Side> side_;
  size_t speaker_ = 0;
  std::unique_ptr<OracleTree> tree_;
  Digest root_{};
  u64 spent_ = 0;
};

}  // namespace blk
