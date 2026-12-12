// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// The tie of a chunk's own keys and values to its KV table, for chunked sessions
// (docs/chunked-sessions-design.md, 3.3.2). The attention sub-proof of layer group g sends
//   TIE[x Lam + lam] = sum_hk eg[hk] sum_t ei[t] sum_ch ec[ch] X_x[lam][t][hk dh + ch],
// X_0 = k (after RoPE), X_1 = v, then merges these 2 Lam values onto the KV table's columns
// (t, ch), t 2^ldh + ch, at the one point (ziW | zcW): the merge's summand is ep[c] Tt[c] with
//   ep[t 2^ldh + ch] = ei[t] ec[ch],  Tt[c] = sum_(x, lam) rho[x Lam + lam] sum_hk eg[hk] X_x[lam][t][hk dh + ch].
// The verifier's side: verifier/src/vf_attention_check.h, step 7b and claim 9b.
#pragma once

// Simple block sum of T over 256 threads; thread 0 gets the result.
__device__ __forceinline__ T tie_block_sum(T a) {
  __shared__ T sh[256];
  sh[threadIdx.x] = a;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if ((int)threadIdx.x < s) sh[threadIdx.x] = F::add(sh[threadIdx.x], sh[threadIdx.x + s]);
    __syncthreads();
  }
  return sh[0];
}
// out[x Lam + lam] = sum_(g, t) eg[g] ei[t] b_x[(lam G + g) T + t], b_0 = bk, b_1 = bv (k_dotc's
// output, each entry already contracted with ec over the channels). Launch: 2 Lam blocks of 256.
__global__ void __launch_bounds__(256) k_tie_values(AP p, const T *bk, const T *bv, const T *eg, const T *ei, T *out) {
  const int x = blockIdx.x / p.Lam, lam = blockIdx.x % p.Lam, Tn = p.T;
  const T *b = (x ? bv : bk) + (size_t)lam * p.G * Tn;
  T a = F::zero();
  for (int q = threadIdx.x; q < p.G * Tn; q += 256) a = F::add(a, F::mul(F::mul(eg[q / Tn], ei[q % Tn]), b[q]));
  a = tie_block_sum(a);
  if (threadIdx.x == 0) out[blockIdx.x] = a;
}
// ep[t 2^ldh + ch] = ei[t] ec[ch] and Tt as above, for every column c < T dh. Grid-stride loop.
__global__ void k_tie_table(AP p, const i16 *k, const i16 *v, const T *eg, const T *ei, const T *ec, const T *rho, T *ep,
                            T *Tt) {
  const size_t K = (size_t)p.T * p.dh;
  for (size_t c = blockIdx.x * (size_t)blockDim.x + threadIdx.x; c < K; c += (size_t)gridDim.x * blockDim.x) {
    const int t = (int)(c / p.dh), ch = (int)(c % p.dh);
    ep[c] = F::mul(ei[t], ec[ch]);
    T a = F::zero();
    for (int x = 0; x < 2; x++) {
      const i16 *X = x ? v : k;
      for (int lam = 0; lam < p.Lam; lam++) {
        T s = F::zero();
        const i16 *row = X + ((size_t)lam * p.T + t) * p.dkv + ch;
        for (int g = 0; g < p.G; g++) s = F::add(s, F::mulb(eg[g], F::fromi(row[(size_t)g * p.dh])));
        a = F::add(a, F::mul(rho[x * p.Lam + lam], s));
      }
    }
    Tt[c] = a;
  }
}
// o[0] = 1, the one coefficient of the merge's single array pair. Launch: one thread.
__global__ void k_tie_one(T *o) { o[0] = F::one(); }
