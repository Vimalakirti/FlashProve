# Chunked sessions: proving a long reply chunk by chunk, paying per chunk only for routed experts

Status: design, 2026-12-11. Nothing here is implemented yet. It ports two techniques of the zkMoE
prover (session-deferred weight openings, and streamed chunk-by-chunk proving with a committed KV
cache) to FlashProve's protocol. File references are to this repository unless they name zkMoE.

## 1. Where FlashProve's cost goes today

One request is one window of T = 2^lt tokens (`lt 10`, so T = 1,024, at full size), proved as one
prefill pass. Per request, and again per batch, the prover reads every weight:

| step | what it reads | where |
|---|---|---|
| row passes, every layer group | every unit, **all NE = 128 experts** of every MoE layer (`experts = NE` for kinds 10..12) | `weights_blocks/block_weights.cuh:428-444`, `prover/layer_prove.cuh:127-211` |
| SCH "tri" panel of a MoE layer | a table over all `e < NE`: `As[e,kk] = sl[e] xx[kk]`, `Bs[e,kk]` = row pass of expert e | `head/stack.cuh:97-110`, plan `:602-677` |
| merge, `T_a[c] = sum_y Gamma_a[y] W[y][c]` | dense units again (cells); routed units from the row-pass tables | `head/claims_lib.cuh:711-802` |
| LIN first part, `W_c = g_c^T M` | nothing new: a combination of the merges' `U_f` | `prover/request_member.cuh:192-217`, `blocks/iop/member.h` |
| LIN shared part, once per batch | **two walks over all weights** (`make_u`, `make_columns`) | `hash_commitment/hf_open_side.cuh`, `prover/fold_walk.cuh` |
| weight loading | all experts of a layer, as one unit | `prover/weight_stream.cuh:217-370` |
| attention | the full T x T causal window, whatever r and e are; no KV reuse | `attn/`, `head/forward.cuh:11-12` |

At full size 95.9 % of W's rows are routed-expert digits. In a 1,024-token prefill nearly every
expert is routed anyway, so reading all of them costs little extra. For decoding chunk by chunk it
is the whole cost: a 64-token chunk routes (top-1, 128 experts) about 50 experts per layer, and a
16-token chunk about 15, yet today every request reads all 128.

The proof also caps a reply at T: `lt` fixes the window, attention is T x T, and a longer reply
needs a larger T, whose memory grows with T (activations) and T^2 (attention).

## 2. What zkMoE does (the techniques to port)

Read from zkMoE's code (`experiments/zkgen.cu`, `wgen_group.cuh`, `zkdecode.cu`; branch
`streaming-parts` for the streamed prover):

1. **Per chunk, claims only on routed expert blocks.** The circuit lays a MoE layer's experts out
   by *slot* (the experts that the chunk's tokens route to). The batched matmul's sumcheck leaves a
   claim on the slot-ordered stack, which is split into one evaluation claim per routed block
   (`resolve_` for `wstack`, zkgen.cu:2611-2651). An expert with no tokens gets no claim and costs
   nothing.
2. **Deferred, not folded.** With `ZK_WDEFER` (default) a chunk runs no weight sumcheck and opens
   nothing: its (point, value) claims are stored (`make_views`, zkgen.cu:1979-1997). The values are
   sent in the chunk's proof and the points come from its transcript, so they are fixed there.
3. **One close per session.** `model_final` (zkgen.cu:1594-1693) reduces all of a tensor's claims
   from all chunks in one batched sumcheck and opens each tensor once: a few passes over every
   weight, once per session.
4. **Committed KV cache as session objects.** Chunk j commits K and V of its positions per layer;
   later chunks' attention reads them through claims on those commitments, whose roots are pinned
   by the verifier; the claims are opened at the close (`kv_all`, wgen_group.cuh:236-258).
5. **Streaming** (branch `streaming-parts`). A fast exact decoder writes each chunk's tokens (and
   the witness for the first stages) to `/dev/shm`; the prover proves chunk j while chunk j+1 is
   generated; optionally the layers are split into parts on several GPUs. After the last token only
   the last chunk and the close remain (zkMoE: proofs done ~5-10 s after the last token).

## 3. The mapping onto FlashProve

FlashProve already has the deferral mechanism: **LIN** (`blocks/iop/lin.h`) proves one linear
claim per request of a batch with *one* shared opening of the weight table. If the chunks of one
reply are the requests of one batch, the table is opened once per reply, at its end. What is
missing is (a) a per-request cost that does not read unrouted experts and (b) chunks that read the
earlier chunks' keys and values instead of a fixed window.

### 3.1 Sparse MoE claims (per-chunk cost follows the routed experts)

- **Routed set S, public (stepping stone; see 4 for hiding).** Each request states, per MoE layer
  of a layer group, the set S_l of experts that its tokens route to: NE bits per MoE layer, sent
  unmasked as the layer segment's *plain scalars* (`ReqLink::plain`, `blocks/iop/req.h`), before
  the segment's first commitment, so before every challenge of that sub-proof. The verifier
  refuses a value other than 0 or 1 (`header-sparse`).
- **Proof that S is honest.** For every (l, e) one more linear claim of the sub-proof: the
  selector's value at the token sum-check's point rt times (1 - b_e) is 0. For e in S it is a zero
  form; for e outside S it says sel_e(rt) = 0, so by Schwartz-Zippel the selector's column e is 0
  at every token, except with probability about lt/|E|. The number of claims is the same for
  every request (LamM NE more per group), so no plan or layout changes from request to request:
  only the claims' coefficients (`HFk::notS`) do.
- **SCH unchanged in shape.** The tri panel keeps its NE rows. The prover *defines* `Bs[e, .] = 0`
  for e not in S. The sum is unchanged (those rows have `As = 0`), and the end value of Bs is the
  linear functional `sum_e eq(e*, e) [e in S] (row pass of expert e)(kk*)` of the weights: the
  claim's expert factor becomes class 'A' (`AV[e] = eq(e*, e) [e in S]`), which the claim format
  already has (`CFacD`, `GrpW` class 'A'). No sumcheck changes length, so no plan or layout of
  the sub-proofs changes.
- **Row passes over S only.** `BlockWeights::row_pass` takes the request's bits and reads, for
  the routed kinds 7, 8, 10, only runs of experts in S; the tables' entries of the others are
  zeroed (`kS_maskS`) before SCH reads them.
- **Expert index in W's rows (a new weight layout).** Today a routed unit gives the expert index
  column bits 10..16 (`prover/common/weight_layout.h`, `lay_unitW`). Then `W_c = g^T M` needs
  every expert's columns, because g weighs rows and the rows are shared by all experts. In the new
  layout the expert index takes no column bit (the input and output indices fill the 2^lk
  columns), so a claim restricted to S has g supported on S's rows, and `W_c`, the merge's `T_a`
  and everything before LIN read only routed experts. This changes the committed format (11.5),
  so it is a new commitment mode, chosen in the parameter file and checked by `cp_verify`.
- **Loading.** `weight_stream` loads only the experts in the union of the batch pass's S.

### 3.2 A session is one batch; the opening is deferred to its end

- A **session** is one reply: chunk 0 (the prompt and the first positions), then chunks 1..J-1.
- Each chunk is a request of the session's batch: its own first chain, sealed when the chunk is
  proved; `BatchOpening::put()` places the seal.
- At the session's end (the last chunk sealed): LIN's shared part (the two walks over all weights,
  once) and every chunk's second chain.
- Batch size limit: `slots` (64 at full size) chunks per session, e.g. 4,096 tokens in 64 chunks
  of 64.
- One leaf table per session; its column count is charged at the session's start, as today.

### 3.3 Chunks with a committed KV cache (replies longer than T)

- A chunk proves c = 2^lc positions p0 .. p0 + c - 1 of the reply (p0 = j c). Its queries attend
  to keys 0 .. p0 + c - 1.
- **KV session objects.** Each chunk commits K and V of its own positions, per layer, in a message
  of its first chain that is *not* folded into the chain's own proximity test. Its root is part of
  the chunk's seal. Later chunks' attention sub-proofs leave linear claims on these messages.
- **Settled at the close.** The session's closing chain takes every chunk's seal; for each kept KV
  message it runs one proximity test that proves all the claims later chunks made on it.
- **Attention over a prefix.** The attention sub-proof becomes c queries x (p0 + c) keys with the
  causal mask offset by p0 and the rotary tables at positions p0 + t; keys before p0 come from the
  kept messages. The plan's shapes then depend on the chunk's number, which the verifier knows.
- Rotary and softmax tables stay public functions of the position, now up to the session's
  length instead of T.

### 3.4 Streaming

- `cp_prove` takes a session's chunks as they come (spool or `/dev/shm`), proves chunk j while the
  engine generates chunk j+1, and runs the close after the last one.
- Latency after the last token: the last chunk's first chain plus the close (two walks, the second
  chains, the KV proximity tests), independent of the reply's length.
- Memory: bounded by the chunk, plus the kept KV messages (host memory) and each chunk's LIN state
  until the close.

## 4. What this costs in guarantees

- **Routing: hidden from the start (the user's choice).** Phase 1's public S is a stepping stone
  only. The plan to hide expert identity ("Y-lite"): a secret permutation P_l of the experts per
  MoE layer, committed once per session before any chunk's challenges. Routing and argmax stay in
  expert space (so ties still go to the lowest expert number); each chunk proves with a small
  sumcheck over e that its slot-space selector is sl' = P sl, which leaves a deferred claim on P;
  S becomes a public set of *slots* S' (the first |S'| slots), so only the number of experts used
  per layer and chunk shows. The tri panels and row passes run in slot space; at the session's
  close a commitment to the permuted Omega' and one sumcheck over the expert bits (on Omega, not
  on the weights) tie Omega' to Omega through P, and P's own claims (a permutation: 0/1 entries,
  row and column sums 1) are proved there.
- **Nothing here is in the Lean proofs.** The Lean verifier and its theorems cover today's
  protocol. The new protocol is checked by `cp_verify` (C++) and by tests, not by Lean.
- **New format.** A new weight layout and a new proof file (a session); old commitments and proofs
  are unaffected, and the new mode is a separate commitment.

## 5. Plan, in order of risk and payoff

| phase | change | proves out |
|---|---|---|
| 0 | measure today's per-request split (row passes, SCH, merge, walks) on the small kit and on a Maverick-shaped kit with few layers | the cost model |
| 1 | sparse MoE claims (3.1) with the expert-in-rows layout; prover, verifier, committer; small kit with more experts (e.g. NE = 64) | per-request cost follows routed experts |
| 2 | session = batch with deferred opening (3.2), chunks still windows of T | one opening per reply |
| 3 | KV session objects and prefix attention (3.3) | replies longer than T, e.g. 4,096 |
| 4 | streaming (3.4) | latency after the last token |
| 5 | (optional) hiding expert identity | restores most of the routing privacy |

Phase 1 and 2 are mostly reuse of existing machinery (class 'A' factors, LIN batches). Phase 3 is
the large one: a new kind of committed object that outlives its chain, and an attention sub-proof
over a prefix, in prover, verifier and format alike.
