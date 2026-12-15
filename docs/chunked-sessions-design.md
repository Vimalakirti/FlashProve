# Chunked sessions: proving a long reply chunk by chunk, paying per chunk only for routed experts

Status, 2026-12-11: phases 1, 2 and 4 of section 5 are implemented on the branch
`chunked-sessions` (section 6); of phase 3 (KV across chunks, needed for replies longer than T)
the library part is implemented and tested on toy sizes, the prover and verifier part is not; the
hiding of expert identity is designed, not implemented. It ports two techniques of the zkMoE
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
- **Loading.** `weight_stream` loads only the experts in the union of the batch pass's S
  (3.1.1).

### 3.1.1 What a chunk's proof holds of the experts (prover only; no format change)

Under `exr 2` a chunk's proof reads only the experts of S. With the changes below, the prover's
copies to the GPU and its memory follow S too, until the close, whose walks read every weight once
per session:

- **Copies follow S** (`cp_prove -memory ...,sparse-experts`, `prover/prover/weight_stream.cuh`).
  A routed experts' buffer gets, in a turn, only the experts that its tokens use (forward pass:
  from the routing, `ForwardPass::experts_wanted`) or that S names (row passes:
  `WeightStream::want()`), by `top_up()`: each run of wanted experts not yet present is copied
  tensor by tensor (an expert is contiguous in each routed tensor). Outside turns (the close's
  walks) every expert is wanted, so a buffer that still holds a turn's unit gets the rest first.
- **Memory follows S.** A sparse buffer reserves addresses for all NE experts but backs them with
  GPU memory only under the experts present, in steps of 2 MiB (CUDA virtual memory:
  `cuMemCreate`/`cuMemMap`), at their usual addresses, so no kernel changes. When the buffer's next
  unit comes, its steps are zeroed, unmapped and given back to the driver. A mapped step is in
  `fork_memory`'s record, so the wipe at the end reaches it; a sparse buffer is never lent to the
  opening (`room()`), and set-up unmaps each buffer once its unit is copied to the host.
- **No reload between chunks** (`-memory experts-by-layer,experts-rooms=N,sparse-experts`, N at
  least the number of MoE layers, up to 64). Each MoE layer keeps its own buffer, which never
  changes tenant within a batch: a chunk copies only the experts that no earlier chunk of the
  session used, and the GPU holds their union.
- **Routed tables over slots** (`prover/head/stack.cuh`, `Shape::slots`). Under `exr 2` the expert
  index takes no column bits, so the row passes of kinds 7, 8 and 10 are cut at tG = lkW - log2(d)
  bits of the output (8 at Maverick's widths), and their tables `tab2` hold 2 LamM NE d 2^tG
  entries: 32 GB for kinds 7 and 8 at d = 5,120, NE = 128, LamM = 2, though only S's rows are not
  zero. Now `tab2`, its joins `R2j` and the routed claims' table layouts (`MTgr`, `MTdr`) hold
  `slots` = min(NE, T) experts (top-1 routing: |S| <= T): slot s is the s-th expert of S
  (`kS_slots`), the row pass writes an expert's sums at its slot, `kS_cut_slots` puts them back at
  their experts for the panels, and the claims' expert factor is gathered into slot order
  (`kS_gather_slots`). The claims' values are the same sums, so the proof does not change.
- **Small chunks take the fast products** (`prover/prover/forward.cuh`, `prover_gemm()`). The
  forward pass's products of signed bytes went to a one-thread-per-sum kernel for T < 256; at
  T = 64 the head's three sweeps over a vocabulary of 202,048 then took 5.7 s per chunk at
  Maverick's widths. They now go to cuBLAS for any T that is a multiple of 4 and at least 16. The
  sums are exact 32-bit integers either way: no result changes.
- **The close's walks by groups** (`prover/hash_commitment/hf_passes.cuh`,
  `hcp::routed_groups()`). A routed tensor is stored in W as rectangles (32 x 1,024 weights for a
  gate tensor at Maverick's widths), and both walks decoded and folded them one by one, two to five
  launches each: 164 thousand pairs of launches for one tensor. The rectangles that share W's rows
  lie side by side in its columns, so a group of them is decoded as one panel and folded in one
  launch (u, omega), or turned and multiplied in a few products of 2^15 columns (the drawn columns).
  The same sums, regrouped: the prover's own test of the opened columns' nodes against the stored
  ones ([hc-own-node]) and cp_verify check them.
- **The close holds one routed tensor at a time.** With `sparse-experts` a walk loads each unit of
  experts at its turn and gives its memory back once the keeper has it (`WeightStream::pass()`);
  before, set-up's first loads mapped every buffer at once, so a model whose experts do not fit
  beside the prover's tables failed at the close although every chunk fitted. Under `-memory lean`
  (experts by tensor) the walk folds each routed tensor alone (`fold_group_for_opening(..., kind)`)
  and frees it before the next is loaded, instead of a layer's three: at NE = 256 the close's peak
  fell from 70.8 to 59.6 GB. Each run of steps that one `map_range()` call maps is one allocation of
  the driver: 2 MiB calls took 0.6 s per 6 GB tensor, so the close went to 36 s; with runs, 24 s.
- **A cut index that is not a power of two.** Kind 10's cut index is d; at d = 5,120 = 5 * 2^10
  the cut takes bits z - t .. z - 1 of the output (class 'H'), and the row pass over blocks runs each
  of the d >> z pieces separately (`BlockWeights::row_pass()`), adding the pieces' sums.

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
- **KV tables.** Each chunk commits K and V of its own positions, for every layer, as a table of
  its own (an `Index`, like the weight table), named (root and record) in its file before its
  first chain and bound in the statement of its own and every later chunk's first chain. Later
  chunks' attention sub-proofs leave pending claims on these tables, each table's claims masked by
  an index-mask message of their own (`blocks/frame/session_kv.h`).
- **Settled at the close.** Each KV table gets one LIN shared chain at the close, with the chunks
  that read it as its batch (fold point from a binding tree of their seals). It is the table's
  only test, priced as a one-time test with a fold point shared by up to `slots` members
  (`size_session_table`). Each chunk's second chain then runs LIN's second part on the weight
  table and on every KV table it read.
- **Attention over a prefix.** The attention sub-proof becomes c queries x (p0 + c) keys with the
  causal mask offset by p0 and the rotary tables at positions p0 + t; keys before p0 come from the
  earlier chunks' KV tables. The plan's shapes then depend on the chunk's number, which the verifier knows.
- Rotary and softmax tables stay public functions of the position, now up to the session's
  length instead of T.

### 3.3.1 The attention segment of a chunk (protocol, milestone 5c)

Numbers. `lP` (new parameter line): the prefix region covers PR = 2^lP key positions, PR >= T,
and a session has at most PR / T + 1 chunks (slots <= PR / T + 1). lI = clog2(PR + T): the bits of
an absolute position. Chunk k proves positions p0 .. p0 + T - 1, p0 = k T; p0 is public (it is
k, which `bind_chunk` binds). With lP = 0 (no line) nothing below applies and the segment is the
one of 11.3.

- **Region R.** Pairs (i, j), i < T a position of the chunk, j < PR a prefix position, in tiles
  (I, J), I < nT, J < nTP = PR / Bt. Index n = (((hk nT + I) nTP + J) Bt + il) Bt + jl, nR =
  lgk + lt + lP bits. Cell number of plane x: 5 NP (2^nM + 2^nD) + ((x Lam + lam) HA + a) 2^nR + n.
  Df = Mx(i) - sc(i, j) for j < p0; Df = Mx(i) - sc(i, j) + Om_sh for j >= p0, where kx is 0.
- **Calls.** Segment `RR` in a line of kind `KR` and `FR` in a line of kind `KFD`, nb = nR. The
  call list becomes `KR RM RD RR|KFD FM FD FR|R16 WL IX|WH WH|`.
- **The session's arrays of keys and values.** kx and v at absolute positions 0 .. 2^lI - 1:
  positions t T .. t T + T - 1 from KV table t for t < k, from qa for t = k, 0 above. KV table
  t's matrix: rows (kind, layer l, hk), kind 0 for kx and 1 for v, 2 L G rows; columns (pos, ch),
  lt + ldh bits; entries are the values (limbs combined).
- **Sumchecks.** K_u for `FR`: cube (hk, I, J, ch), W = wp eqp(zg, rg) eqp(zI, rI) eqp(zJ, rJ),
  A = q from qa (tQ_u = lng(rc, tok(EQ(rI), zi))), B = kx of the prefix at (rJ, zj):
  B_end - sum over t < k of eq(rJ[0 .. lP - lt), t) [KX_(u,lam,t)] = 0. VR: cube (hk, I, J, jl),
  W = wpW_b eqp(zgW, rgR) eqp(zihi, rIR), A = ew of region R (planes 3, 4 at ptR), B = gam + v of
  the prefix: B_end - gam - sum over t < k of eq(rJR[0 .. lP - lt), t) [VV_(lam,t)] = 0. Claim 6
  becomes CL0 + CL1 + CL2 = ACC + gam ZC.
- **Maximum and index.** ib(i) is an absolute position, lI bits (`ibit` has lI H features per
  layer). IX key: 2^(16 - lI) (p0 + i - ib(i)); lI <= 16. SD: lI rounds over j (degree 2), lgk
  (degree lI + 2), lt (degree lI + 1). Its end values KC_lam at pj (lI coordinates) split:
  [KC_lam] = sum over t < k of eq(pj_hi, t) [KCV_(lam,t)] + eq(pj_hi, k) XL(qKx at pj_lo), with
  pj_hi the first lI - lt coordinates. HB: k < 16 bits, as before.
- **Tie.** [TIE_(lam,x)] = OG(zgW; XL(qTie; kx or v; lam, hk; zcW)) with qTie = lng(zcW, EQ(ziW)) on
  qa: chunk k's own kx and v at (ziW, zcW), claimed on KV table k.
- **Merges.** For each table t <= k, one merge (as `wsForkMerge`) of the values that read it (KX,
  VV, KCV for t < k; TIE for t = k) over its lt + ldh column bits; its end value is sent as
  fv + beta c, c from table t's index-mask message: one pending row on table t per attention
  segment. So every KV table gets NG pending rows from each chunk that reads it.
- **Rotary.** Positions p0 + t: the table Co, Si covers 2^lI positions and `trope` hashes them all.
- **Bounds.** Keys per query up to PR + T: the softmax remainder and N5, N6, N9 use PR + T in
  place of T; lI + S + 1 <= 24.

### 3.3.2 The chunk's own KV table and the tie (protocol, milestone 5b)

- **KV table (k, g) (chunk k's, layer group g's).** One table for each layer group (KvMatrix::groups
  = NGr), the session's table k NGr + g. A matrix of 2 Lam G rows and 2^(lt + ldh) columns. Row
  (x, lam, hk) = (x Lam + lam) G + hk: x = 0 for the keys after RoPE (kx, as qa holds them), x = 1 for
  the values v; lam the layer within the group (layer g Lam + lam); hk the key-value head. Column (i, ch) = i 2^ldh + ch:
  i the chunk's position (0 .. T - 1, absolute position p0 + i), ch the channel (dh = 2^ldh). An entry
  is the value as an integer (the limbs combined: c0 + 256 c1), in F. The table is a committed
  table (`Index`) with the weight table's rate (`kv_sized`, blocks/frame/session_kv.h). Its random
  tail is sized to what is ever opened on it: a KV table is read by one test only, its shared chain's
  one-time test at the session's close, which opens S.fold.columns columns; `kv_sized` finds the
  least tail that hides them (upward from 0, since the tail lengthens the code) and checks it
  (`hiding_positions` of the table's code at least the columns). The weight table's tail (65535 per
  row at the small kits) is sized for 688,127 batches; a KV table needs a few hundred.
- **Tie, per attention segment of layer group g (lP > 0 only).** After row 6's SC3 of Z o (so ziW,
  zcW are fixed), the segment sends 2 Lam values TIE_(x, lam), masked as other scalars:
  TIE_(x, lam) = sum over hk of eq(zgW, hk) X_(x, lam, hk)(ziW, zcW), X = kx or v. Claims (in the claim
  list after claim 9, before the smallness test): TIE_(x, lam) = OG(zgW; XL(qTie; X; lam, hk; zcW)),
  with a new `qa` table qTie = lng(zcW, EQ(ziW)) of `U3`, the last of `qa`'s tables.
- **When the table is named.** Table (k, g) is committed during chunk k's proving pass, right after
  group g's forward pass, beside layer segment G_g (the GPU hashes its leaves). Its name (root and
  record, `kv_name_scalars` = 8 + rows answers scalars) is sent as plain scalars of attention segment
  A_g, after A_g's own plain scalars (none) and before A_g's first message (KvMatrix::names_in_chain,
  KvShapes::name_links). So the name is fixed before every challenge of A_g, among them the tie's
  point, as it was when the table was named in the chunk's head; the record's seeds follow from the
  name alone, and the claims' gamma are drawn only at the close. The chunk's head no longer names
  tables, and no second forward pass is needed to fill them before the first chain.
- **Merge onto table (k, g).** A merge as `wsForkMerge` (lk = lt + ldh rounds) of the 2 Lam values
  TIE, coefficients rho (one challenge's powers), column point (ziW | zcW) for every value. Its end
  value is sent as fv + beta c, c the first entry of table (k, g)'s index-mask message (the chunk's
  at_start message 1 + k NGr + g). The pending row on table (k, g): Gamma(x, lam, hk) = rho_(x, lam)
  eq((ziW | zcW), rm) eq(zgW, hk); psi = rm; target fv + beta c. So every attention segment leaves one
  row on its chunk's own table of its group (`claims` = 1, KvMatrix::claims) and, in a later chunk,
  one row on each earlier chunk's table of its group (`prefix_claims` = 1).
- **What this proves.** The LIN test on table (k, g) at the close holds the merged value to the
  table, so its entries agree with the chunk's own kx and v (in qa) of group g at a random point,
  which by Schwartz-Zippel fixes the whole table (all layers of the group, both kinds), up to the
  soundness of the merges and of LIN. Later chunks (p0 > 0, milestone 5c-2) read table (k, g)
  through claims on it.
- **Cost of a table per group.** The close's work grows with the claims, NGr B (B + 1) / 2 for B
  chunks rather than B (B + 1) / 2 with one table per chunk, and with the tables, NGr B: each adds a
  fold and an opening to the KV tables' one shared chain (about 1 MB at full size) and a claim to a
  chunk's second chain. docs/chunked-sessions-results.md, 8.6, has the measured trade.
- **Files.** A chunk's file and the session's file as `session_kv.h` gives them. `cp_prove -session`
  writes chunk k's proof file (tag `CPCK`) to `out/<k>.proof` and the session's file to `out/session`
  at the close; `cp_verify -session CONFIG IVK <dir> J` reads `<k>.req`, `<k>.y` and `<k>.chunk` (the
  proof file, renamed) for k < J, and `session`, and checks them with `check_session`. A session's
  chunk k stands at place k of the weight table's binding tree too (`BatchOpening::put_at`). All
  chunks stand in that one tree, so the weight table's shared chain is the same for all of them:
  it is stored once, in the session's file (head, the weight table's shared chain, then the KV
  tables' shared chains), not in each chunk's file; each chunk's second chain follows it.

### 3.5 Y-lite: the routed experts in slot space (protocol, milestone 6; in progress)

`exr 2` (3.1) shows, per request and MoE layer, the set S of experts that its tokens use. Y-lite
shows only m = |S|. Notation: chunk k, MoE layer l (all layer groups together, LM of them), NE
experts, lE = log2 NE; M the weight matrix with `exr` (the expert's index takes row bits only);
Omega = M eq(psi*, .) LIN's vector at the shared point (blocks/iop/lin.h).

- **P per chunk, not per session.** Section 4 first had one permutation per session. A permutation
  fixed before the routing is known cannot place every chunk's experts in the first slots, so each
  chunk k draws its own: P = P_(k,l), a permutation of 0 .. NE - 1 from the batch's generator, drawn
  after the chunk's forward pass (which `session_kv_table` runs before the chunk's first chain), with
  P(S) = {0 .. m - 1} in random order and the rest at random. P is stored in chunk k's own table (the
  KV table, 3.3.2) as LM NE more rows: row (l, s) holds the indicator of P^-1(s) in columns 0 .. NE - 1.
  So P is committed before any challenge of chunk k, and it is opened, as the keys and values are,
  only through masked claims and the table's one test at the close.
- **Slots in the request.** The NE plain scalars per MoE layer of `exr 2` stay, now indexed by slot s:
  1 for s < m, 0 above. cp_verify requires this prefix form, so only m shows.
- **The selector in slot space (first chain, layer sub-proof).** TSC(zt) shows sel(rt, e) for every
  expert e, as before. The segment then shows sl'_s for every slot s (masked, as other scalars) and
  proves sl' = P sl at a random point rho of lE coordinates: a masked sumcheck (PSC) over e of
  P~(rho, e) sel(rt, e) with the claimed sum sum_s eq(rho, s) sl'_s. Its end values: P~(rho, e*), a
  pending row on chunk k's table (rows (l, .) weighted eq(rho, .), column point e*: one more row per
  MoE layer, as the tie's), and sel(rt, e*) = sum_e eq(e*, e) sel(rt, e), a linear claim on shown
  values. The `exr 2` zero claims become sl'_s (1 - b_s) = 0 on slots.
- **SCH and the row passes in slot space.** The tri panel's row s is sl'_s xx against the weights of
  expert P^-1(s). The routed claims' expert factor becomes eq(s*, s) b_s, public in slot space, and
  the claim is on M' = (P (x) I) M, the matrix with each routed block's experts in slot order. The
  prover's row passes read the experts P^-1(s), s < m, only: W_c = g'^T M' costs what the used
  experts cost. (The panel stays NE rows wide here, as in `exr 2`: compacting it to m rows changes
  the plan from chunk to chunk and is left for later; its cost is small, section 7.)
- **LIN with a permuted part (second chain).** LIN's (Dot) < g'_c, Omega' > = W_c at psi*, with
  Omega' = (P (x) I) Omega, which no one commits. Split g' = g_D + sum_i a_i (x) b_i: g_D on the rows
  that no permutation moves, and for each Tensor i on a routed block of layer l(i) its slot factor a_i
  (over the lE expert bits) times the rest b_i. Then
      < g'_c, Omega' > = < g_D, Omega > + sum_e sum_i phat_i(e) w_i(e),
      phat_i(e) = sum_s a_i(s) P_(l(i))(s, e),   w_i(e) = < b_i, Omega_(l(i), e) >.
  The prover shows Y = sum_e sum_i phat_i(e) w_i(e) through a PSC over the lE bits of e (summand
  sum_i phat_i w_i; maps phat_i, w_i shown). (Dot) becomes linear: < g_D, Omega > + Y - W_c(psi*) = 0.
  The PSC's end values give linear claims: w_i(e°) on Omega (public coefficients eq(e°, .) (x) b_i,
  joined to LIN's claims on Omega) and phat_i(e°) on chunk k's table (rows (l(i), .) weighted a_i,
  column point e°).
- **P is orthogonal (second chain).** The SCH sum is sum_s (P sl)_s (P M)_s = sl^T P^T P M, and
  LIN's tie uses (P (x) I) Omega, so soundness needs P^T P = I (a permutation is one; 0/1 entries are
  not needed). Per MoE layer, at random a, b: sum_s P~(s, a) P~(s, b) = eq(a, b), by a PSC over the
  lE bits of s, whose end values are two more claims on chunk k's table.
- **When the claims on P are settled.** The rows of the first chain join chunk k's claims on its
  table, as the ties do. The second chain's claims on P come after the table's first parts. So chunk
  k's close work takes two chains: the second (weight LIN second with the permuted part, the
  orthogonality PSC, and a further member of table k: LIN's first part on those claims) and a third
  (LIN's second parts on the KV tables, for all members). Table k's binding tree gets one more
  place per reading chunk for that further member.
- **What shows.** m per chunk and MoE layer, and through the second chains nothing more: every
  value that depends on P is masked. The weights read by a chunk's row passes are the used experts'
  (timing).
- **Not done yet.** All of the above; this section is the specification. Lean covers none of it.

### 3.4 Streaming

- `cp_prove` takes a session's chunks as they come (spool or `/dev/shm`), proves chunk j while the
  engine generates chunk j+1, and runs the close after the last one.
- Latency after the last token: the last chunk's first chain plus the close (two walks, the second
  chains, the KV proximity tests), independent of the reply's length.
- Memory: bounded by the chunk, plus the kept KV messages (host memory) and each chunk's LIN state
  until the close. That state waits in host memory between the chunk's first chain and the close
  (`session_park()`), except the last chunk's: a chunk in the batch's last slot, or one that ends
  when `close` is already in the -in folder, keeps it on the GPU, where the close reads it next. If
  a chunk comes after all, the kept state goes to host memory before that chunk begins.

## 4. What this costs in guarantees

- **Routing: hidden from the start (the user's choice).** Phase 1's public S is a stepping stone
  only. The plan to hide expert identity ("Y-lite"): a secret permutation P_l of the experts per
  MoE layer and chunk, drawn after the chunk's forward pass and committed as rows of the chunk's
  own KV table (section 3.5). Routing and argmax stay in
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

### 4.1 Hiding: the KV tables (argued, not proved)

A KV table holds a chunk's keys and values, which depend on the weights, so it must hide them as the
weight table does. Below, every way in which a proof shows something of a KV table, and the
condition that covers it. The conditions are the weight table's, checked by `kv_sized`
(blocks/frame/session_kv.h) when a session's configuration is read, by cp_prove and cp_verify
alike; the argument that these conditions hide is the weight table's (guide/weight-hiding.md),
written for one table and one test. Nothing of it is in Lean, and nothing here has been tested for
a leak: it is an argument by analogy, made explicit.

| what a proof shows of KV table k | what hides it | checked |
|---|---|---|
| the root: a Merkle tree over the encoded columns, salted | the salts; the hash as a random oracle | as for the weight table (`IndexCpu`) |
| the columns that the one-time test at the close opens (S.fold.columns of them) | each row's random tail: an RS codeword whose message ends in r uniform entries shows any r positions uniformly | `kv_sized`: the tail is the least r with hiding_positions(code) >= S.fold.columns; a KV table is read by no other test |
| the OOD answers of its record | the pads: 3 answers' worth of entries in each row's message | `kv_sized`, "padding-entries": the row's message has room for the matrix's entries and the pads |
| the chunks' claims on it (the ties, the merges of step 7b, in time the claims of Y-lite) | each claim's mask entry in the chunk's index-mask message, used once (3.3.2) | the masks are sized by `Send::mask_rows_for` (KvSized::lin) |
| LIN's messages on it: W of each chunk that reads it, the folded row, Omega | their own random tails and mask rows (`lin_sized`), and the pads of their answers | `lin_sized`, and "padding-entries" in `kv_sized` |

Two points that differ from the weight table. (1) The weight table's tail is sized for the batches of
its whole life (688,127 at full size); a KV table lives for one session and one test, so its tail is
sized for that test's columns alone, and no counter is needed: a KV table is never read again. (2) The
random tail, pads, salts and masks of a KV table come from the batch's generator (`batch.coins`),
as a batch's own random values do; they are never reused, since each chunk commits a new table.

What stays visible, by design: the number of chunks and the shape of each table (L, G, T, dh: public
anyway), and that table k was read by chunks k .. J - 1.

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

## 6. What is implemented (branch `chunked-sessions`)

| piece | where | tested by |
|---|---|---|
| `exr 1`: the routed experts' index is class A on rows only, so each expert fills whole rows of W | committer and prover `common/weight_layout.h`, `head/claims_lib.cuh`; verifier `vf_weights_layout.h`; format 11.5 | `examples/target_small_f2_exr`: commit, prove, verify: YES |
| `exr 2`: per request the set S of routed experts, sent as plain scalars of each layer segment (`LamM*NE` bits); one hidden zero equation sel_e(rt)(1 - b_e) = 0 per expert; the routed claims' expert factor is zero off S; row passes and their tables only over S | prover `head/stack.cuh` (kS_sparse_bits, kS_maskS, kS_facA), `prover/layer_walk.cuh`, `prover/layer_prove.cuh`, `weights_blocks/block_weights.cuh`; verifier `vf_layers_check.inc`, `vf_layers_plan.inc`, `vf_segments.inc`; frame `blocks/frame/configure.h` (other links may carry plain scalars) | `examples/target_small_f2_exr2`, `target_small_f2_ne256_exr2`: YES; `prover/tests/exr2_sparse_test.sh`: the honest proof is accepted, a proof whose S leaves out an expert in use (test hook `FP_TEST_DROP_EXPERT`) is refused |
| KV tables settled at the close (library, phase 3's first step): each chunk k commits a table of keys and values before its first chain and leaves pending claims on tables 0 .. k, each table's claims masked by an index-mask message of their own; at the close each table gets one LIN shared chain over the chunks that read it (one-time test, batch scopes, fold point shared by up to `slots` members), and each chunk's second chain runs LIN's second part on the weight table and on its tables; every chunk stands at place k of every binding tree | `blocks/frame/session_kv.h` (`configure_session`, `bind_chunk`, `check_session`), `blocks/numbers/blocks.h` (`size_session_table`), `blocks/frame/lin_frame.h` (`LinLines::batch_scopes`), `blocks/iop/req.h` (`ReqSizes::at_start_each`) | `blocks/frame/tests/session_kv_test.cpp` (toy sizes, CPU): 3 chunks accepted; refused: a chunk that reads values not in an earlier chunk's table or its own, another session's chunk or session file, chunks in another order, a missing last chunk, damage to both kinds of file |
| `cp_prove -session -batch N` with `-in`, `-out`: a session is one batch keyed before any chunk exists (key list "a session", every slot "no request"); chunk j is `<j>.req`, proved (first chain) as soon as it appears; the file `close` starts the shared chain and the second chains | `prover/service.cuh` (prove_the_batch), `prover/isk.cuh`, `prover/spool.h` (read_chunk), `common/coin_keys.h` and `second_writing/schedule_keys.h` (both forms of the key list) | `prover/tests/session_test.sh`: 4 chunks on the small exr 2 kit and 8 on the 256-expert kit, every proof YES with the unchanged `cp_verify` |
| A chunk's own KV table and the tie (milestones 5b and 5c-1; p0 = 0): with the line `lP`, `cp_prove -session` runs each chunk's forward pass once before its first chain (`session_kv_table`), commits its keys and values as table k, and each attention sub-proof ties its region R's keys and values to that table by one pending row per layer group (`TIE`, format 11.3); chunk k stands at place k of every binding tree; the close runs the KV tables' shared chains and writes `out/session`; `cp_verify -session CONFIG IVK DIR J` checks the chunks and the session's file together | prover `prover/prover/session_kv.cuh`, `attn/tie.cuh`, `blocks/frame/session_kv_cpu.h`; verifier `cp_verify.cpp` (`-session`), `vf_segments.inc` (`runChunkLinksH`, `tiePendingH`) | `prover/tests/session_test.sh` on `prover/examples/target_small_f2_exr2_lp8` (A100, 2 chunks): `YES`; refused: a bit flipped in either chunk's proof file or the session's file, the chunks swapped, a changed y, a session cut to its first chunk. Costs there: the KV table's commit 25 s per chunk and the close 575 s, both on the CPU (the table borrows the weight table's random tail of 65535 per row and its rate), the first thing to speed up |
| Chunks after the first (milestone 5c-2; p0 = k T > 0): chunk k's attention sub-proofs read tables 0 .. k - 1 (step 7b: per table t < k, npf Lam values and a merge onto table t, one pending row per layer group; FR, VR and KC claims subtract them, format 11.3); RoPE at p0 + t and `trope` over 2^lI positions; the chunk's first message holds one index-mask message per table it reads; table t is read by chunks t .. J - 1, each at its own place of the binding tree; the forward pass attends to the prefix (`AOutput::run_prefix`), and `integer_model` evaluates a session as one sequence of up to 2^lP + T positions | prover `attn/front.cuh` (step 7b), `attn/fork.cuh` (claims 9a), `attn/output.cuh`, `prover/session_kv.cuh` (`session_use_chunk`, `session_prefix_load`, `session_prefix_row`), `prover/other_setup.cuh` (one set of attention objects per chunk, `AGv`); library `KvShapes::before_chunk`; verifier `vf_attention_check.h` (`setChunk`, step 7b), `vf_segments.inc` (`prefixPendingH`); `scales/policy_tables.py`; `integrations/vllm/integer_model` (lines `exr`, `lP`) | `prover/tests/session_test.sh` with `CHUNKS` from `prover/tests/session_requests.py` (3 chunks on `target_small_f2_exr2_lp8`, A100): `YES`, so at all 63 covered positions and y of chunks 1 and 2 the prover's forward pass with a prefix chose the token that `integer_model` chose; refused (11 cases): a bit flipped in each chunk's proof file and twice in the session's file, chunks 1 and 2 swapped, chunks 0 and 1 swapped, a changed y, a changed covered token of chunk 1, a changed uncovered token of chunk 0 (which chunks 1 and 2 attend to), the session cut to 2 chunks. Costs there: per chunk the KV table's commit 25 s and the proof 26-27 s; the close of 3 tables 915 s on the CPU |

Not done, and what it takes:

- **Phase 3, what is left.** With the line `lP` a session is one reply of up to 2^lP + T tokens
  (the rows above). A KV table's random tail covers the columns of its one test (3.3.2); its hiding
  argument: section 4.1. Its test is priced, not proved, in Lean. The KV tables' commits run on the
  CPU (IndexCpu), now 0.3 s per chunk on the small kit; the close's KV shared chains grind their
  proof of work on the batch's GPU engine, as the weight table's chains do (1.7 s for 3 tables;
  before both changes 25 s per chunk and 915 s). One set of attention objects per chunk (`AGv`)
  holds GPU memory for 2^lP / T + 1 chunks.
- **Full size, 4,096 tokens.** At target_full_f2 (T = 1,024) a reply of 4,096 tokens needs lP = 12:
  2^lP + T = 5,120 positions, lI = 13. Two limits stood in the way and are lifted: (1) the rotary
  tables' tie check (`scales/tests/table_ties.py`) now covers 8,192 positions, positions from 1,024
  on with floors of their own (the least distance from a tie 7.08e-8 and a margin of 99 units in the
  last place at theta0 10,000, against 2.0e-6 and 1.0e5 below 1,024; no entry changes if every
  library result moves by 1 or 16 units, one entry changes at 1,024 units), and `rotaryServed`
  takes lI <= 13 in a session; (2) lI + S + 1 <= 24 fails at S 12, lI 13 (26): the 4-byte division
  remainder (wd = 4, the line S as S + 32), which the prover had, is now in `cp_verify`
  (vf_attention_shape.h, vf_attention_check.h; format 11.3), the parameter reader, `policy_tables.py`
  and `integer_model`; `three-bytes` in the standard form admits wd = 4 in a session. lI <= 16
  bounds a session at 2^16 positions.
- **Hiding the experts (section 4, Y-lite).** `exr 2` shows S, the set of experts that each
  request's tokens use per MoE layer, to every holder of the proof.
- **The SCH stack sumcheck still runs over all NE experts** in `exr 2`: the entries off S are zero
  but the tri panels are NE wide (NE x d entries per MoE layer, 6.6e5 at Maverick's widths, small
  next to the row passes over S). Compacting the panels themselves changes the format and goes with
  Y-lite's slot space; the prover's large routed tables are already over slots (3.1.1).
- **Session key without the requests.** The first key no longer hashes the requests' words, so
  the hedge against repeated system bytes (`prover/batch_keys_held.h`) no longer covers them; the
  process key stays in memory for the whole session. The known answers of the key schedule
  (`docs/format/COIN-KEYS.md`, `prover/tests/coin_keys_values.py`) do not list the session form yet.
- **Not built or run:** the serving build with these changes; the GPU-free tests and audits of the
  key schedule; Lean (none of `exr` or `-session` is in the Lean verifier or its theorems).

## 7. Measurements (test builds, one H100, synthetic made-up-blocks weights)

`-measure` lines, seconds; the 256-expert kits are `target_small_f2_ne256_exr1/2` (8 layers, 2 MoE
layers per group, d 512, fe 512, T 64, top-1 routing; S holds 54 to 57 of the 256 experts).

| | NE 32, exr 1 | NE 256, exr 1 | NE 256, exr 2 |
|---|---|---|---|
| a request's first chain (`waves`) | 0.504 | 0.576 | 0.591 |
| of it the SCH sums | 0.019 | 0.048 | 0.049 |
| the shared walk over all weights (`fold_walk`) | 0.096 | 0.643 | 0.642 |

So at this size the cost that follows the number of experts is mostly the shared walk, which a
session pays once at its close; exr 2 does not yet lower the first chain (its panels stay NE wide).

Latency after the last chunk, NE 256, exr 2, 8 requests of 64 tokens:

| | one batch (`-in`) | session (`-session -batch 8`, chunks 0.3 s apart) |
|---|---|---|
| work after the last request is there | 8 first chains (4.13) + opening: 5.32 from the batch's start to its release | the close alone: 1.35 from the file `close` to the release |
| each chunk's first chain | - | 0.51 to 0.60, while the next chunk is made |
