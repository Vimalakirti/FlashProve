# target_small_f2_exr2_lt8: target_small_f2_exr2 with T = 256 (baseline for sessions)

The model of [target_small_f2_exr2](../target_small_f2_exr2/README.md) (its KL.bin and model
lines) with `lt 8`: one request covers 256 positions. It is the one-shot baseline (mode E) of
`prover/tests/bench_sessions.sh` against a 4-chunk session of target_small_f2_exr2_lp8
([docs/chunked-sessions-results.md](../../../docs/chunked-sessions-results.md)).

How it was made:

- lines that follow from lt raised by 2: `la`, `lmaf`, `lmar`, `lmb`, `lmq`, `lmx`, `lmS` each by 2
  (as for the larger matrices); `iota_0` .. `iota_7` from `verifier/tests/forest_lines.py`
  (`layer()`); the 32 table digests by `scales/policy_tables.py` (the rotary tables grow with
  2^lt). The lines `group`, `stages` and `table` are target_small_f2_exr2's: the planning call
  takes the file (`cp_verify -plan arrays target_small_f2_exr2_lt8 17`), but they were not chosen
  for it.
- layout.txt: `cp_verify -plan arrays ... 17 | prover/tools/pack_layout.py --arrays - 17 4`.
- own_choices.req: the 256 tokens of chunks 0 .. 3 that `prover/tests/session_requests.py` writes
  for target_small_f2_exr2_lp8 from its own_choices.req, end to end, with r = 15 and e = 256: the
  integer model's first choices on the made-up weights.

What has run: run_target_example.sh with it (A100, synthetic weights), `cp_verify` `YES`, exit 0,
covered r=15 e=256 T=256.
