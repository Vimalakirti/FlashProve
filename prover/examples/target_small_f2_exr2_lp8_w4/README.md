# target_small_f2_exr2_lp8_w4: target_small_f2_exr2_lp8 with four-byte division remainders

The files of [target_small_f2_exr2_lp8](../target_small_f2_exr2_lp8/README.md) (its KL.bin and
own_choices.req), with one line of policy.txt changed: `S 44` for `S 12`. The line S holds
S + 32 (wd - 3): the largest softmax weight is still 2^12, and attention's division remainders have
wd = 4 bytes instead of 3 (format 11.3: the scalars RG, RGP, RG2, RGP2, and one more key bit for
the lookup segment `WH`). Its layout file was made again, since the matrix `ao` holds the two fourth
bytes too:

```
cp_verify -plan arrays target_small_f2_exr2_lp8_w4 17 | prover/tools/pack_layout.py --arrays - 17 4
```

A full-size session of 4,096 tokens needs this: at T = 1,024 and lP = 12, lI = 13, and
lI + S + 1 = 26 is above the 24 bits of three bytes
([docs/chunked-sessions-design.md](../../../docs/chunked-sessions-design.md), section 6, "Full size,
4,096 tokens"). This kit tests the four-byte path at small size: `prover/tests/session_test.sh`
with the chunks that `prover/tests/session_requests.py` writes for target_small_f2_exr2_lp8 (the
model is the same) gives `YES` from `cp_verify -session` (A100, 3 chunks, synthetic weights).
