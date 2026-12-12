# target_small_f2_exr2_lp8: target_small_f2_exr2 with the line `lP 8`

The same files as [target_small_f2_exr2](../target_small_f2_exr2/README.md) (its KL.bin and
own_choices.req), with one more optional line in policy.txt, directly behind `exr 2`: `lP 8`,
and the attention call lists of region R:

```
callA KR KR RM RD RR
callA KFD KFD FM FD FR
callA R16 R16 WL IX
callA WH WH WH
```

`lP 8`: each attention sub-proof has a prefix region R of PR = 2^8 = 256 key positions beside the
chunk's T = 64 queries, so a session holds up to PR / T + 1 = 5 chunks of 64 tokens
([docs/chunked-sessions-design.md](../../../docs/chunked-sessions-design.md), 3.3.1). The
layout file was made again, since the attention matrix `as` grows by region R:

```
cp_verify -plan arrays target_small_f2_exr2_lp8 17 | prover/tools/pack_layout.py --arrays - 17 4
```
