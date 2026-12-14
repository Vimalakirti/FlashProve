// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// Reference CPU implementation of SumcheckProver (blocks/iop/summand.h), straight from the
// definition, for maps that are multilinear extensions of tables. It adds no masks and hides
// nothing. Every variable must be summed over {0,1}, plainly or under equality weights: its
// `Weight` (blocks/iop/hp.h) sums g(X) as (`moment[0]` - `moment[1]`) g(0) + `moment[1]` g(1).
#pragma once
#include <algorithm>
#include <functional>
#include <thread>
#include <utility>
#include <vector>

#include "base.h"
#include "iop/summand.h"

namespace blk {

template <class K>
class SumcheckCpu : public SumcheckProver<K> {
public:
  // maps: Summand::shown maps, then Summand::kept ones; 2^k values each, k = vars.size();
  // index bit t is vars[t].
  SumcheckCpu(const Summand<K> &summand, const std::vector<Weight<K>> &vars, std::vector<std::vector<K>> maps)
      : s_(summand), vars_(vars), maps_(std::move(maps)) {
    BLK_REQUIRE(maps_.size() == size_t(s_.shown) + s_.kept, "sum-check: one table for each map");
    for (const auto &m : maps_) BLK_REQUIRE(m.size() == size_t(1) << vars_.size(), "sum-check: a table of 2^k values for each map");
    for (const Weight<K> &w : vars_)
      for (unsigned t = 2; t < w.d; t++) BLK_REQUIRE(w.moment[t] == w.moment[1], "sum-check: a variable is not summed over {0,1}");
  }
  // Evaluates the summand vars_[j].d * 2^(k-j-1) times. Not checked: the round polynomial has
  // degree below vars_[j].d; if not, the result is wrong.
  std::vector<K> round() override {
    const size_t j = point_.size(), k = vars_.size();
    BLK_REQUIRE(j < k, "sum-check: no variable is left");
    const size_t rest = size_t(1) << (k - j - 1);
    // wt[b]: the product, in order t = j + 1 .. k - 1, of the moments that bit t - j - 1 of b picks.
    std::vector<K> wt(1, K::one());
    wt.reserve(rest);
    for (size_t t = j + 1; t < k; t++) {
      const K f0 = vars_[t].moment[0] - vars_[t].moment[1], f1 = vars_[t].moment[1];
      const size_t h = wt.size();
      wt.resize(2 * h);
      for (size_t c = 0; c < h; c++) wt[c + h] = wt[c] * f1, wt[c] = wt[c] * f0;
    }
    const unsigned d = vars_[j].d;
    auto part = [&](size_t from, size_t to, std::vector<K> &values) {
      std::vector<K> point(point_), y(s_.shown), u(s_.kept);
      point.resize(k, K::zero());
      for (unsigned node = 0; node < d; node++) {
        const K x = small_int<K>(node);
        point[j] = x;
        for (size_t b = from; b < to; b++) {
          for (size_t t = j + 1; t < k; t++) point[t] = (b >> (t - j - 1)) & 1 ? K::one() : K::zero();
          for (size_t i = 0; i < maps_.size(); i++) {
            const K lo = maps_[i][2 * b], hi = maps_[i][2 * b + 1], v = lo + x * (hi - lo);
            (i < s_.shown ? y[i] : u[i - s_.shown]) = v;
          }
          values[node] = values[node] + wt[b] * s_.at_values(point, y, u);
        }
      }
    };
    // A long round on up to 32 threads, each summing its own range of b; the sums are exact, so
    // the order in which the parts are added changes nothing.
    const size_t most = rest < 4096 ? 1 : std::max<size_t>(1, std::min<size_t>(32, std::thread::hardware_concurrency()));
    const size_t per = (rest + most - 1) / most;
    std::vector<std::vector<K>> parts((rest + per - 1) / per, std::vector<K>(d, K::zero()));
    if (parts.size() == 1)
      part(0, rest, parts[0]);
    else {
      std::vector<std::thread> threads;
      for (size_t q = 0; q < parts.size(); q++) threads.emplace_back(part, q * per, std::min(rest, (q + 1) * per), std::ref(parts[q]));
      for (std::thread &t : threads) t.join();
    }
    std::vector<K> values(d, K::zero());
    for (const std::vector<K> &v : parts)
      for (unsigned node = 0; node < d; node++) values[node] = values[node] + v[node];
    return poly_from_values_at_0_1_2<K>(std::move(values));
  }
  void bind(const K &g) override {
    BLK_REQUIRE(point_.size() < vars_.size(), "sum-check: no variable is left");
    for (auto &m : maps_) {
      for (size_t b = 0; b < m.size() / 2; b++) m[b] = m[2 * b] + g * (m[2 * b + 1] - m[2 * b]);
      m.resize(m.size() / 2);
    }
    point_.push_back(g);
  }
  std::vector<K> end_values() override {
    BLK_REQUIRE(point_.size() == vars_.size(), "sum-check: variables are left");
    std::vector<K> v;
    for (const auto &m : maps_) v.push_back(m[0]);
    return v;
  }

private:
  Summand<K> s_;
  std::vector<Weight<K>> vars_;
  std::vector<std::vector<K>> maps_;
  std::vector<K> point_;
};

} // namespace blk
