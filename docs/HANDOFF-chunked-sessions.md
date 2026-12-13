# Handoff: chunked sessions (read this first)

Branch `chunked-sessions`. Detailed design: `docs/chunked-sessions-design.md` (sections 3.3, 3.3.1 and 6
to 7 list the protocol and what remains). This file is the short version for a new agent.

## Goal (from the user)

Port zkMoE's ideas into FlashProve:

- deferred weight openings: per-chunk prover cost scales only with the *activated* (routed) experts,
  and the weight table is opened once, at the session's close;
- streaming, chunk-by-chunk proving: the latency after the last token is about one chunk plus the
  close;
- replies longer than the one-shot window of 1024 tokens (target 4096), proved chunk by chunk with
  the KV cache carried across chunks.

## User decisions (do not re-ask)

1. Hide expert identity from the start ("Y-lite": a secret per-session expert permutation, like
   zkMoE's zkPM), not a public routed set.
2. Do all phases 1 to 4 (sparse MoE in an expert-in-rows layout; a session as a batch with a
   deferred LIN opening; KV session objects with prefix attention; streaming). Commit progress on
   the branch.
3. Check the protocol with the C++ verifier `cp_verify`, plus accept and tamper tests. Lean is out
   of scope: document that.
4. KV claims across chunks are settled LIN-style at the session close (option A). The prefix is not
   re-committed per chunk.

## Rules (FlashProve AGENTS.md, enforced)

- Never build or run as root or under sudo. The earlier machine used the user `tester` with a copy
  at `~/fp-dev` (rsync from the repository, excluding `.git` and `prover/build`).
- Never get past an error with sudo, chmod, chown or rm, or by editing a source file to change a
  result.
- Synthetic or public weights only.
- The tests overwrite `bin/cp_verify`: run them in another checkout.
- Build `verifier/build.sh - <own dir>` into a directory that is not group-writable (umask 022).

## Status

| Milestone | Commit | State |
|---|---|---|
| M1-M2: `exr 1` / `exr 2` expert-in-rows layout, sparse routed claims | f5266924, b1f341b4 | done; tamper test `prover/tests/exr2_sparse_test.sh` |
| M3: `cp_prove -session` (streamed chunks, opening at close) | a305b117 | done; `prover/tests/session_test.sh` |
| M5a: KV tables settled at close (library) | 695302c6 | done; `blocks/frame/session_kv.h`, test `blocks/frame/tests/session_kv_test.cpp`; whole `blocks` suite passes |
| M5c-1: region R (prefix attention), p0 = 0 | 52fe0f1a, d90e7b94 | done |
| M5b: prover commits a KV table per chunk; chunk and session files; `cp_verify` session mode | d90e7b94 | done |
| M5c-2: p0 > 0 (prefix keys and values from KV tables, merges, tie claim, RoPE at p0, `trope` over 2^lI) | this branch, after d90e7b94 | done; 3-chunk session YES, tamper tests refused |
| Forward pass of the model with prefix KV kept on the GPU (`AOutput` in `prover/attn/output.cuh` has lP = 0) | with M5c-2 | done (`AOutput::run_prefix`); checked against `integer_model` with a session's lines: `prover/tests/session_requests.py` |
| Y-lite expert hiding; SCH sumcheck compacted to the used experts | | protocol written (design doc 3.5); code not started |
| Hiding argument for the new tables (document it) | this branch | done as an argument, not a proof: design doc 4.1 |
| Full size 4096: rotary tie check beyond 2^10 (`scales/tests/table_ties.py`, `rotaryServed` in `vf_common.h`); 4-byte softmax remainder (wd = 4, line S = S + 32(wd - 3)) | this branch | done; kit `prover/examples/target_small_f2_exr2_lp8_w4`: 3-chunk session YES. Positions 1024-8191 have weaker floors (design doc 6) |
| KV tail sized to the opened columns; GPU nonce search for KV shared chains | this branch | done; close 945 s -> 1.5-2.9 s after the last chunk (lp8, A100) |
| A/B evidence harness `prover/tests/bench_sessions.sh` (modes A-E), kit `target_small_f2_exr2_lt8`, results `docs/chunked-sessions-results.md` | this branch | done at small size: sessions work, C's latency flat in J; but a one-shot T = 256 proof beats a 4-chunk session (2.6 s / 6.0 MB vs 3.9 s after the last token / 22.2 MB) |
| One weight-table shared chain per session (not per chunk) | f4812fe9 | done: the session file holds it once; session bytes 22.2 MB -> 20.2 MB at small size (J = 4) |
| KV shared chains at the close in parallel | | not done, on purpose: 90% of their time is the proof-of-work search, whose kernel already fills the GPU (4 blocks per multiprocessor, `blocks/hash/work_search.cuh`), so running the chains side by side would save little |
| Per-chunk cost and memory follow S: `-memory ...,sparse-experts`, routed tables over min(NE, T) slots, cuBLAS for T >= 16, the close's walks by groups of rectangles, one routed tensor at a time in a walk | f4812fe9, 335ec662, this branch | done; Maverick-width kit (4 layers): chunks 9-10 s -> 1-3 s, close 46 s -> 12-17 s, NE 256 runs only with sparse experts (results doc 5) |
| Full-size A/B on H100 (E at T = 1024 and lt 11/12 if it fits; D at T = 1024, lP 12, wd 4, GAP = real generation time) | | not started |

## M5c-1 WIP: what is done and what is left

This is the protocol of design doc 3.3.1 with p0 = 0. The new optional parameter line is `lP n`,
after `exr` and before the tables. With it the callA lines must be
`KR RM RD RR|KFD FM FD FR|R16 WL IX|WH WH|`.

Done (uncompiled on the prover side; the verifier builds, and an old proof still verifies):

- `prover/attn/plan_rounds.h`: AttentionRounds gets `lI` and `value_r`. `attention_scd(lj, lgk,
  pairs, Lam, li)` takes key bits and query bits separately. Its callers in the tests are updated.
- Verifier: `vf_attention_shape.h` (sRR/sFR, lP/lI/nR/PR/NK, bounds with NK, `regionBase`,
  `GEof`, tableWords) and `vf_attention_check.h`:
  - plan counts;
  - RR planes, FR score sumcheck (B = 0 below p0, mask Om for j >= p0);
  - a third value product `vpr` with claim 6 = CL0 + CL1 + CL2;
  - lI index bits, IX key with p0;
  - SCD with lI key rounds and lt query rounds, KC times eq(pj_hi, p0/T).

  `cp_verify.cpp` parses `lP`, knows the segment names RR and FR, and sets `c.lP`, `c.p0 = 0`.
  It refuses p0 > 0 for now.
- Prover:
  - `plan.cuh`: A_RR, A_FR; AP has lP, p0, lnTP, nTP, nR, lI, PR, NK; the call lists.
  - `parameter_file.h`: the `lP` line and the callA rule. `other_setup.cuh` sets p.lP.
  - `forward.cuh` and `forward_kernels.cuh`: rows of NK = PR + T keys, with the prefix first.
    k_row_max/k_records use absolute ib; region R records go through `a_posR`; `ARegR` holds the
    prefix limbs; ib has lI bits; the IX key uses p0.
  - `engines.cuh` and `engines_sums.cuh`: the SCD takes lj (= lI) and li (= lt).
  - `close.cuh`: slot region dg = 2, k_slots/k_slotI/k_arrV/Src4/SrcV for R, k_foldtile and
    k_dotc with a token count, SrcF reads prefix keys, SrcH and k_ibval/k_ibs use lI.
  - `front.cuh`: units RR/FR, nvFR/nvR, regOf/nvOf/n0Of/lslOf/regBase, qiQ/qiK/qE (an FR unit
    has no K table on qa), the VR sumcheck, KC over 2^lI positions, `ownJ` = eq(pj_hi, p0/T).

**Left for M5c-1**

1. `prover/attn/fork.cuh` (`countSlots`, `buildWalk`, `plan_rounds`) must mirror the verifier:
   - countSlots: require lI <= 16 and lI + lt + lg <= 32.
   - planeA: take a region int and use `A.regBase(reg)`; n0 by region.
   - KR and KF loops: region via `AFront::regOf`; `nv = A.nvOf(seg)`; q table `A.qiQ[f]`. The k
     table is `A.qiK[f]`, except for FR, where the claim is `W.lin(W.shown(R, 2b+1))`.
   - Local `qE` becomes `A.qE`.
   - Index bits: lI everywhere (`ibG` stride `lI*H`, `sH2 = sIB + lI`, the kX shift `kp + 16 - lI`).
   - Claim 6 adds `slot(s6+2)` when lP; `sl += 2 + rR`.
   - Value-product loop: dg = 2 uses rrR/ptR/nvR/nR, table `planeA(3, 2, ...)`, and B claim
     `W.lin(W.shown(R, 2b+1))`.
   - SCD: degrees `ga::scd_degree(lI, lg, q)` for q < lI + lg + lt; rounds `A.rps`; Y degree
     lI + 1; values Lam + NP*lI; `epg = W.eq(A.rps + lI, lg)`; KC claim times `Sy(A.ownJ)`;
     `sl += a_scd_nout(lI, lg, Lam, NP, lt)`.
   - Bits sumcheck: kp < lI.
   - plan_rounds: `score` uses `A.nvOf(seg)`; set `x.lI = A.P.p.lI` and `x.value_r = A.nvR`.
2. Make a small session kit: a copy of `prover/examples/target_small_f2_exr2` with `lP 8`, the new
   callA lines and a regenerated layout/iota if the forest changes. Prove with the test build
   (`prover/build.sh tests`) and verify with the new cp_verify. Then run the tamper hooks.
3. Update `docs/format/11-3-attention-segment.md` for region R.

Order after that: M5b (KV table commit per chunk, chunk/session files, `check_session` with real
links in cp_verify), then M5c-2 (p0 > 0), then the model forward with prefix KV and a test that
chunked equals one long window against `integrations/vllm/integer_model` (lift its T caps), then
Y-lite, then the docs and the hiding argument.

## Useful commands (as a non-root user, in a copy of the repository)

- Library tests: `cd blocks && make OUT=$HOME/blkout frame/tests/session_kv_test.ran`, or the
  whole suite with `make -j32 -k OUT=$HOME/blkout-all test`.
- Verifier: `umask 022; mkdir -p ~/vb && verifier/build.sh - ~/vb`.
- Prover test build: `prover/build.sh tests` (needs a GPU). For the end-to-end flow see the run
  logs that `prover/tests/session_test.sh` prints (cp_commit, then cp_prove, then cp_verify).
- Test environment variables must be listed in CLOSED_KEEPS (`prover/prover/closed_front.h`), or
  cp_prove's restart drops them.
