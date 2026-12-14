// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

/* A chunk's KV table on the CPU, for a prover of chunked sessions (blocks/frame/session_kv.h;
   docs/chunked-sessions-design.md, 3.3.2): the matrix, the rows that IndexCpu (blocks/iop/
   index_cpu.h) commits to, and `MemberHeavy` (blocks/iop/member.h) for a chunk's claims on it.
   The matrix's entries are hidden values: KvHeavyCpu keeps the W_j = g_j^T M until it is destroyed
   and zeroes them then; the caller owns and erases the matrix. Not covered: the hiding of a KV
   table (its random tails are sized as the weight table's: session_kv.h), and a GPU version. */
#pragma once
#include <cstring>
#include <memory>
#include <vector>

#include "engine/sumcheck_cpu.h"
#include "iop/index_cpu.h"
#include "iop/lin.h"
#include "iop/member.h"

namespace blk {

// rows x 2^k_col entries over F; a[y * columns + c].
struct KvEntries {
  u64 rows = 0, columns = 0;
  std::vector<F> a;
  void wipe() {
    if (!a.empty()) explicit_bzero(a.data(), a.size() * sizeof a[0]);
    a.clear();
  }
};

// The rows of the committed table that stores M, without the record's pads: IndexCpu's input. The
// matrix's column c = j + (r << k_lo) of row y is entry j + (y << k_lo) of the table's row r.
inline Table kv_table_rows(const LinShape &S, const KvEntries &M) {
  BLK_REQUIRE(M.rows <= S.matrix_rows && M.columns == (u64(1) << S.k_col()), "keys and values: the matrix does not fit the test's shape");
  Table t(1, S.fold.index.rows(), S.fold.index.plain());
  for (u64 r = 0; r < t.rows; r++)
    for (u64 y = 0; y < M.rows; y++)
      for (u64 j = 0; j < (u64(1) << S.k_lo); j++) t.set(r, j + (y << S.k_lo), E::from(M.a[y * M.columns + j + (r << S.k_lo)]));
  return t;
}

class KvHeavyCpu : public MemberHeavy {
 public:
  KvHeavyCpu(const LinShape &S, const KvEntries &M) : S_(S), M_(M) {}
  ~KvHeavyCpu() override { wipe(); }
  void begin(const std::vector<std::vector<Tensor>> &g) override {
    wipe();
    for (const std::vector<Tensor> &x : g) {
      std::vector<E> rows(size_t(1) << S_.k_row(), E::zero());
      for (const Tensor &t : x) t.add_to(rows.data());
      std::vector<E> w(M_.columns, E::zero());
      // Columns side by side (index_cpu_pieces(), blocks/iop/index_cpu.h): each piece writes its own.
      index_cpu_pieces(M_.columns, 64, [&](u64 from, u64 to) {
        for (u64 y = 0; y < M_.rows; y++) {
          if (rows[y] == E::zero()) continue;  // public: the weights follow from public challenges
          const F *m = M_.a.data() + y * M_.columns;
          for (u64 c = from; c < to; c++) w[c] += rows[y] * E::from(m[c]);
        }
      });
      w_.push_back(std::move(w));
    }
  }
  std::unique_ptr<SumcheckProver<E>> sumcheck(const Summand<E> &s, const std::vector<Weight<E>> &vars, const std::vector<E> &,
                                              const std::vector<std::vector<E>> &) override {
    return std::unique_ptr<SumcheckProver<E>>(new SumcheckCpu<E>(s, vars, w_));
  }
  std::vector<E> combine(const std::vector<E> &a) override {
    std::vector<E> w(M_.columns, E::zero());
    for (size_t j = 0; j < a.size(); j++)
      for (u64 c = 0; c < M_.columns; c++) w[c] += a[j] * w_[j][c];
    return w;
  }

 private:
  void wipe() {
    for (std::vector<E> &w : w_)
      if (!w.empty()) explicit_bzero(w.data(), w.size() * sizeof w[0]);
    w_.clear();
  }
  const LinShape &S_;
  const KvEntries &M_;
  std::vector<std::vector<E>> w_;
};

}  // namespace blk
