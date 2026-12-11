# target_small_f2_ne256_exr2: target_small_f2_exr2 with 256 routed experts

The kit [target_small_f2_exr2](../target_small_f2_exr2/README.md) with two lines changed in policy.txt:

- `NE 256` (from 4): 256 routed experts in each MoE layer;
- `table 8 27 8388608 65535 0 11` (from `table 8 23 524288 …`): a longer table row, since W has
  about 64 times as many rows.

layout.txt is new: `cp_verify -plan arrays` on this policy, packed by
`tools/pack_layout.py --arrays <file> 17 4`. The pair target_small_f2_ne256_exr1 /
target_small_f2_ne256_exr2 differs only in the line `exr`. It measures what exr 2 saves when a
request's tokens route to a strict subset of the experts: with 64 tokens and top-1 routing,
about 55 of the 256 experts per layer
([docs/chunked-sessions-design.md](../../../docs/chunked-sessions-design.md), section 7).

Run: `examples/run_target_example.sh target_small_f2_ne256_exr2 <new work folder>`.
