# Chunked sessions: what the measurements show (small size, A100)

This page answers one question with runs that anyone can repeat: does proving a reply as a chunked
session ([design](chunked-sessions-design.md)) bring a benefit over the ways that FlashProve
already proves replies, or unlock something that they cannot do? Every number below comes from a
run in which `cp_verify` accepted every proof. Nothing here is a security claim: the bits in the
verifier's lines are no security level ([known limits](../guide/known-limits.md)).

**Short answer, at small size.** Sessions do what nothing else in the repository does: they prove
a reply whose chunks attend to one another while the reply is still being written, chunk by chunk.
But at this size **a one-shot proof of the same reply, with a larger T, is faster and smaller**:
2.6 s and 6.0 MB, against 3.9 s after the last token and 22.2 MB for a 4-chunk session. So these
runs **do not show** a latency or size benefit. A benefit can exist only where a one-shot proof of
the whole reply is too slow or does not fit. That holds at full size, where it has not been
measured. Two overheads that these runs locate, and that can be removed, decide much of the
outcome (section 4).

## 1. What ran

- Harness: [`prover/tests/bench_sessions.sh`](../prover/tests/bench_sessions.sh). Programs: one
  measuring build of this branch (`cp_prove -measure`, `cp_commit`, `cp_verify`). Machine: one
  NVIDIA A100 80 GB (other GPUs idle), synthetic weights, the default proof-of-work setting.
- Model: target_small_f2_exr2's (8 layers, d = 512, 4 routed experts, `exr 2`), in three kits:

| kit | T (positions per request) | used for |
|---|---|---|
| [target_small_f2_exr2](../prover/examples/target_small_f2_exr2/README.md) | 64 | A, B, C |
| [target_small_f2_exr2_lp8](../prover/examples/target_small_f2_exr2_lp8/README.md) | 64, prefix up to 2^8 | D |
| [target_small_f2_exr2_lt8](../prover/examples/target_small_f2_exr2_lt8/README.md) | 256 | E |

- Modes, for J requests or chunks of T = 64 positions:
  - **A**: each request proved alone, one `cp_prove` each; J openings.
  - **B**: one batch of J requests; one opening, which starts after the last request.
  - **C**: a session of J chunks of independent windows; each chunk is proved when it arrives, and
    the opening runs at the close.
  - **D**: a session of J chunks that attend to every earlier chunk: one reply of J·64 positions.
    A, B and C cannot express such a reply: each of their requests is its own window of 64
    positions.
  - **E** (J = 4 only): D's 256-token reply, the same tokens, proved as one request of T = 256.
    It can start only once the whole reply exists.
- Timing. For A, B and E, from cp_prove's line `measure: ready` (start-up done) to the batch's proofs
  staged. Start-up (1.5–2.7 s: keys, weights pinned) is left out, as a running service pays it once.
  It is printed apart. For C and D, from chunk 0's hand-over, which comes after "ready", to the
  proofs' release, close included. "After the last request" is the time from the last request or
  chunk to the last proof: the latency that a client sees once its reply is complete. Chunks were
  handed over back to back (GAP = 0).
- Proofs. Every proof of every run was checked by `cp_verify` (A, B, E: one call per proof; C, D:
  `cp_verify -session`), with the commitment ID that `cp_commit` printed. In all 12 runs of the harness (three each at J = 3, 4, 5, and three of E against
  D at J = 4 apart) every proof was accepted: `YES`, exit 0. E: `covered: r=15 e=256`, commitment ID
  bee8c1ab8ed357e2a7a87d9b753a04aaf54b899808c9be886e818f726253157b. The exr2 work folder:
  560e44739a743c1160ad901284a0c283b37f5d41f28023970624ab01a859c9ba. lp8:
  06aa86864d5a9861bb239bdb28a5ca5fb6d364c2aa7ab78c289e94806a1974e0.

## 2. Results

Seconds as the median of three runs (range in brackets); bytes of all proof files, the session
file included.

**J = 4 (with E):**

| mode | reply | service s | s after the last request | proof bytes |
|---|---|---|---|---|
| A | 4 windows of 64 | 6.64 [6.09–7.54] | 1.47 [1.42–2.16] | 16.6 MB |
| B | 4 windows of 64 | 3.72 [3.67–3.86] | 3.72 [3.67–3.86] | 16.6 MB |
| C | 4 windows of 64 | 4.52 [3.78–5.09] | 1.62 [1.14–1.96] | 16.6 MB |
| D | 1 reply of 256 | 7.62 [7.32–7.72] | 3.93 [3.67–4.15] | 22.2 MB |
| E | 1 reply of 256 | 2.64 [2.61–2.65] | 2.64 [2.61–2.65] | 6.0 MB |

**J = 3 and J = 5 (A–D):**

| mode | J = 3: service | J = 3: after last | J = 5: service | J = 5: after last |
|---|---|---|---|---|
| A | 4.70 [3.90–4.95] | 1.52 [1.11–1.89] | 9.32 [8.07–9.96] | 1.33 [1.27–2.25] |
| B | 3.02 [2.91–3.61] | 3.02 [2.91–3.61] | 5.10 [4.31–5.13] | 5.10 [4.31–5.13] |
| C | 3.32 [2.93–3.55] | 1.26 [1.18–1.37] | 5.34 [3.99–5.73] | 1.65 [1.23–1.94] |
| D | 6.14 [5.72–7.55] | 3.52 [3.31–4.56] | 11.48 [10.59–12.23] | 5.39 [4.75–6.14] |

Stages of D at J = 4 (from `measure:` lines): chunks' first chains 6.1–6.8 s in all (E's: 2.0–2.1
s); close 2.5–3.0 s, of which the J KV shared chains take 1.8 s, one after the other.

## 3. What these numbers show, and what they do not

1. **Sessions work end to end.** At J = 3, 4 and 5, every session's proofs were accepted, and
   chunk k's attention over chunks 0..k−1 was checked against the integer model's tokens.
   Earlier, all 10 tampered sessions were refused (nine `session-refused`, one
   `reply-differs`; design doc, Phase 3).
2. **Latency after the last token: C is flat in J, B grows with it.** C stays at 1.3–1.7 s while B
   goes from 3.0 s to 5.1 s, because B's opening waits for the whole batch. A is flat too, but pays
   one opening per request: A's service time grows fastest (4.7 → 9.3 s).
3. **D's latency is not flat.** D goes from 3.5 s to 5.4 s as J grows, because the close runs one KV
   shared chain per chunk, one after the other, and later chunks read more prefix.
4. **At this size the session loses to a one-shot proof of the same reply.** E proves D's 256
   tokens in 2.6 s, against 3.9 s after the last token and 7.6 s in all for D, and in 6.0 MB
   against 22.2 MB. Two causes:
   - Each chunk is a whole request proof, with message lengths fixed by the kit's group lines
     (2^17 at small size) whatever T is. So four chunks of 64 cost far more than one request of
     256: 6.5 s of first chains against 2.0 s.
   - Each chunk's file carries its own copy of the weight table's shared chain (about 4 MB here),
     so session bytes grow by about 4–5 MB per chunk.
5. **What is unlocked, precisely.** A session proves a reply of up to 2^lP + T positions while
   holding GPU memory for one chunk of T. Each chunk is proved while later tokens are still being
   generated. A one-shot proof needs T' ≥ the reply's length: memory grows with T', and nothing can
   start before the last token. Here the memory figure that `cp_prove` computes from the shape was
   0.20 GB per chunk against 0.33 GB for E, weights not counted. At this size both fit easily, so
   the unlock shows no gain here. The gain would come at full size, where T = 1,024 and a 4,096-token
   one-shot request would need lt = 12: that has neither been configured nor measured.

Not shown by these runs:
- full size;
- an H100;
- real weights;
- interleaving with real generation (GAP = 0 here: chunks were proved back to back, not hidden
  under generation time);
- memory at full size;
- any hiding property.

## 4. What would change the outcome, and what to measure next

Two overheads that these runs locate, both protocol-preserving and removable:

1. **One weight-table shared chain per session, not per chunk.** All chunks of a session already
   stand in one binding tree, so their shared chains are the same bytes. Storing the chain once, in
   the session's file, would save about 4 MB per chunk after the first, and the verifier's work on
   it.
2. **The close in parallel.** The J KV shared chains are independent, so they can run on separate
   streams or be batched. That would make the close nearly flat in J: here 1.8 s of D's 2.5–3.0 s
   close at J = 4.

The break-even condition. Let E(J·T) be the time of a one-shot proof of the whole reply, chunk(T)
the time of the last chunk's proof, and close(J) the time of the close. Then, with generation
hiding the earlier chunks, a session gives lower latency after the last token when
**E(J·T) > chunk(T) + close(J)**. Here E(256) = 2.6 s against chunk(64) + close(4) ≈ 1.1 + 2.6 s.
At full size, compute grows with T and the fixed costs matter less, so the inequality may turn.
Measuring that is the H100 run's main job:

- E at full size with T = 1,024, and with lt = 11 and 12 if they fit in memory. "Does not fit" is
  itself the unlock result.
- D at full size with T = 1,024 and J = 2 and 4 (kit `target_small_f2_exr2_lp8_w4`'s settings
  scaled: lP = 12, wd = 4), with GAP set to the inference GPU's real time per chunk. Inference runs
  on the second H100.
- Peak GPU memory of both: from `cp_prove`'s estimate, and measured.

Repeat this page's runs:

```
BUILD=<measuring build> PLAIN=<target_small_f2_exr2 work folder> LONG=<..._lp8 work folder> \
  CHUNKS=<session_requests.py output, 5 chunks> ONESHOT=<..._lt8 work folder> J=4 \
  prover/tests/bench_sessions.sh
```

The work folders come from `prover/examples/run_target_example.sh <kit> <folder>`. The runs here
are in `bench_J4.log`, `bench_reps.log` and `bench_ED.log` of the measuring machine, not in this
repository.

## 5. At Maverick's widths (4 layers, A100 80 GB, 2026-12-13)

What ran. A kit with Llama 4 Maverick's widths (d = 5,120, f = 16,384, expert width 8,192,
V = 202,048) and 4 layers, 2 of them MoE layers, under `exr 2`, T = 64, synthetic weights
(`made-up-blocks`): NE = 128 experts (20.6 GB of weights), and the same with NE = 256 (39.4 GB).
A session of 4 chunks, drawn from 1, 4, 16 and 64 distinct tokens, so that S grows from chunk to
chunk; each chunk's proof was checked with `cp_verify` (all `YES`). One run of each, on one A100
(80 GB); single runs, so a difference of a few tenths of a second is noise. Builds: m16 before the
changes below, m18 after (both test builds; the m18 one-shot proof of the NE = 128 kit: `YES`,
`proof of work: up to 32 bits counted in 49 rounds; with it the least round has 128.00 bits, without
it 96.23 bits`).

Per chunk and per close, NE = 128 (seconds; "sparse" is `-memory lean,sparse-experts`):

| | chunk 0 | chunk 1 | chunk 2 | chunk 3 | close |
|---|---|---|---|---|---|
| resident, m16 | 10.40 | 9.08 | 9.22 | 9.59 | 45.97 |
| resident, m18 | 3.03 | 1.57 | 2.16 | 2.43 | 12.04 |
| sparse, m18 | 1.06 | 1.87 | 1.05 | 2.42 | 16.88 |
| experts copied by sparse, GB | 0.147 | 0.440 | 1.762 | 3.473 | |

What made the difference, by measurement (design 3.1.1): the head's sweeps over the vocabulary
took 5.7 s of each chunk in the one-thread-per-sum product kernel that T < 256 selected (now
cuBLAS); the close's two walks took 18.3 s and 26.3 s, nearly all of it in launches for single
rectangles of the routed tensors (now by groups: the one-shot request's walk 44.5 s -> 9.5 s).

GPU memory, NE = 128: during the chunks 49.5 GB growing to 56.2 GB with sparse (the experts of S
so far), 68.2 to 68.9 GB resident; the peak of the whole run 59.6 GB with sparse, 66.4 GB resident.
Of the 49.5 GB, the routed tables over slots take 21.7 GB (they scale with min(NE, T)), other
prover buffers 8.9 GB, the vocabulary's weights 6.2 GB and the sub-proofs' slab 5.4 GB.

NE = 256, m18: resident and lean ran out of GPU memory in chunk 0 (all experts do not fit beside
the prover's tables). With sparse experts (both `lean,sparse-experts` and
`experts-by-layer,experts-rooms=8,sparse-experts`): every chunk `YES`; chunks 1.06, 0.85, 2.30 and
2.62 s; memory during the chunks 50.3 to 57.5 GB, as at NE = 128; close 29.7 s (33.3 s with layer
rooms), which walks all 39.4 GB once; peak 70.2 GB. Doubling the experts left the chunks' time and
memory where they were and doubled only what the close reads.

The same 256 positions as one request (section 4's E: the kit with `lt 8`, NE = 128, build m18)
does not fit on this GPU: with the default memory and with `-memory lean`, set-up leaves 84.4 and
84.6 of 85.1 GB in use (376 million committed cells, against 107 million at T = 64) and the opening
runs out of memory; with `-memory lean,sparse-experts` set-up leaves 65.7 GB and the proof's engine
runs out of memory. As a session of 4 chunks of 64, the same reply length is proved in every memory
mode above (peak 59.6 to 66.4 GB).

Not shown here: whether these hold at 48 layers, on an H100, with a model's own weights, or with
another top-k.

## 6. Against the original FlashProve (main), same kit and GPU (2026-12-13)

What ran. `main` (0.16.0-rc.26) built with the same A100 changes as the branch's builds (sm_80
and three kernel settings for its shared memory, never committed), on the Maverick-width kit of
section 5 without the lines `exr` and `lP` (a layout made by `main`'s own `cp_verify -plan`), committed
by `main`'s `cp_commit`. Every proof below: `cp_verify` exit 0, `YES`. "main + cuBLAS" is `main` with
the branch's rule for small T in `prover_gemm()` (that fix alone, a dev build); the branch is build
m21, sessions of 4 chunks of 64 with `-memory lean,sparse-experts`. Seconds; one run each.

| | main | main + cuBLAS | branch |
|---|---|---|---|
| 64 positions, NE 128: proof (waves) | 9.9-11.9 | 1.1-2.2 | chunks 1.1-2.7 |
| 64 positions, NE 256: proof (waves) | 9.8 | 1.1 | chunks 1.1-1.7 |
| opening (walks and finish), NE 128 | 3.7-6.0 | 4.8-5.8 | close 16.4 (11.1 with experts resident) |
| opening, NE 256 | 5.9-8.8 | 6.4-8.3 | close 24.3 |
| peak GPU memory, NE 128 / NE 256 | 40.0 / 58.6 GB | the same | 55.5 / 59.6 GB |
| 256 positions, NE 128 | one request: waves 1.3, opening 4.6-5.9, peak 41.2 GB | | one request does not fit (`exr 2`); 4 chunks and a close of 16 s |

What this shows, at 4 layers and these widths:

- The branch's per-chunk speed-up of section 5 came from the cuBLAS rule, which speeds up `main`
  just as much (9.9 s -> 1.1 s per request of 64). With it, `main` is no slower per 64 positions,
  and its request time does not grow from NE 128 to 256 either: at these sizes the routed row
  passes are a small part of a request, so "cost follows S" buys no time.
- The branch needs more GPU memory, not less, up to NE = 256, where the two meet. `exr 2` moves the
  expert index from W's columns into its rows; with lkW at its least (18, for V = 202,048) the
  routed row passes are then cut at tG = 8 bits, and the routed tables hold NS 2^lkW entries per
  MoE layer and half: 21.1 GB of buffers per sub-proof against `main`'s 1.7 GB. What it saves, the
  experts on the GPU, is 9.4 GB per MoE layer at NE 128 in this kit. Above NE 256 the branch's
  chunks stay at about 55 GB while `main` must hold a layer group's experts; that range is not
  shown, because `cp_commit` (the same code in both) runs out of GPU memory at NE 512.
- The same layout makes the opening 3 to 4 times slower than `main`'s: a routed tensor is stored as
  rectangles of 32 rows, which the walks fold by groups (section 5) but still not as fast as
  `main`'s long rows.
- A session's single opening is what `main` already does for a batch: one walk over the weights,
  whatever the number of requests. What sessions add is a reply longer than one window whose
  chunks attend to the earlier ones (up to 2^lP + T positions; `main` stops at 2^lt), proved while
  it is generated. For a reply that fits one window, `main`'s one request is faster and smaller.

What would change the balance: keeping the expert index in W's columns under sparse claims, so that
the routed tables stay `main`'s size while only S's experts are on the GPU; and the walks back on
`main`'s layout. Both change the protocol and the verifier; neither is done.

## 7. A reply of B x 64 tokens: one request of `main` against B chunks (2026-12-13)

The question: proving a reply of B N tokens (N = 64), is it better to prove it at once after the
last token, as `main` does, or as B chunks while it is generated? Two numbers per run: the wait
after the last token (`main`: from the program's `ready` line to the proof's staging, as the reply
can only be proved once it is whole; a session: from the hand-over of the last chunk to the proofs'
release, which takes in the last chunk's own proof and the close), and the peak GPU memory
(`nvidia-smi`, every 200 ms).

What ran. One A100 80 GB; the Maverick-width kit of section 5 (4 layers, NE 128, synthetic
weights). The reply: 2,048 tokens of the integer model's own first choices (`session_requests.py`,
run on the GPU), so that every chunk meets the exact-match policy. `main` + cuBLAS (section 6),
`-memory lean`, one kit per lt = 6 .. 10 (T = BN), each committed by `main`'s `cp_commit`, proving
the first B N tokens as one request. The branch: build m26 (commit 64fa00ab), the kit with `lP 11`
(`NAs 4`, `S 44`), `-memory lean`, sessions of B chunks handed over as soon as the previous one was
proved (`session_test.sh`, GAP 0). Every proof: `cp_verify` (or `cp_verify -session`) exit 0, `YES`.
One run each; seconds.

| BN | `main`: wait | `main`: peak | `main`: proof | branch: wait (close) | branch: peak, behind each chunk / at the close | branch: bytes |
|---|---|---|---|---|---|---|
| 64 | 8.8 | 40.2 GB | 3.6 MB | 9.9 (6.9) * | 66.6 GB * | 5.5 MB |
| 128 | 6.8 | 40.6 GB | 3.7 MB | 9.6 (7.0) * | 67.3 GB * | 9.7 MB |
| 256 | 7.3 | 41.4 GB | 3.8 MB | 11.6 (9.3) * | 69.1 GB * | 18.9 MB |
| 512 | 8.6 | 42.3 GB | 3.9 MB | 19.3 (16.1) | 64.8 / 67.8 GB | 40.7 MB |
| 1024 | 6.9 | 47.8 GB | 4.2 MB | 40.0 (35.9) | 64.8 / 68.4 GB | 98.0 MB |
| 2048 | refused: the format holds no request of T = 2048 at these widths (`forest-keys`: lookup keys reach 2^32) | | | 92.4 (86.5) | 64.8 / 73.1 GB | 266 MB |

\* build m24, before chunks were parked: there the memory behind each chunk still rose with B
(0.4 to 1.9 GB per chunk; 16 chunks ran out of GPU memory).

What this shows:

- `main` has a wall in BN and the branch does not: `main`'s request stops at T = 2^lt = 1024 here
  (lt 11 and 12 are refused by the format), and its peak grows with T (40.2 -> 47.8 GB). A session
  proved 2,048 tokens, and with each finished chunk's proof state parked in host memory (commit
  64fa00ab) the GPU memory behind each chunk is flat: 64.76 GB after chunk 1, 64.84 GB after chunk
  32. Only the close rises (67.8 -> 73.1 GB from 8 to 32 chunks).
- But below that wall `main` wins on everything measured. Its wait after the last token is 7-9 s
  for any BN up to 1024 (a request of 64 to 1024 positions does not fill the GPU), its peak is
  17-25 GB lower (the `exr 2` tables, section 6), and its proof is 4 MB against 5 MB per chunk.
- The branch's wait is its close, and the close grows with B: about 0.85 s per KV table in the KV
  shared chains (14.7 s at B = 16, 27.3 s at 32, of it 62 % in the policy's proof-of-work
  searches: 10 per table) and second chains that grow as B^2 (14.6 s at B = 16, 52.7 s at 32),
  because chunk k leaves a claim, with LIN's first part, on each of the k + 1 tables it reads. The
  same prefix work makes the later chunks slower (2.9 s -> 6.6 s from chunk 0 to chunk 31). The
  weight walk itself is constant (3.7-4.0 s).

What would remove the growth, in the order of what it saves; each changes the session's protocol
and so the verifier (they share blocks/frame/session_kv.h):

1. KV-sized codes for LIN on a KV table. It now borrows the weight table's lines: W, 8,192
   entries, sits in Omega's code (262,144 entries, length 2^22), the folded row in 2^24. One W per
   (chunk, table) is then 0.14 GB to keep and to test; codes sized to the 64 x 8,192 matrix would cut
   the B^2 term, the parked state and the KV chains' work by about 30. Needs policy lines (and their
   stages, from the parameter search) for the KV groups.
2. One test of all KV tables at the close: the folded rows of the B tables in one group, with one
   set of drawn positions, so 10 searches in all instead of 10 per table.
3. One claim per chunk on its prefix instead of one per earlier table (batching the k LIN first
   parts), which removes the O(k) work per chunk and the B^2 at the close.

Not shown here: generation and proving side by side. GAP 0 assumes that a chunk is generated no
faster than the previous one is proved (2.7-3.5 s per 64 tokens for the first 16 chunks).
