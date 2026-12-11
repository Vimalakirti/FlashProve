#!/usr/bin/env bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# Accept and tamper test of exr 2 (docs/chunked-sessions-design.md, 3.1). Needs a test build
# (BUILD: a folder with cp_commit, cp_prove, cp_verify built from this tree, not for serving) and a
# work folder that examples/run_target_example.sh has filled (commit, prove, verify) for an exr 2
# kit, for example:
#   BUILD=... examples/run_target_example.sh target_small_f2_exr2 ~/runs/exr2
#   BUILD=... tests/exr2_sparse_test.sh ~/runs/exr2
# 1. The honest proof must be accepted (exit 0, YES).
# 2. FP_TEST_DROP_EXPERT=0 makes cp_prove leave out of group 0's set S one expert that a token uses.
#    The verifier must refuse that proof (exit 1).
set -u
W=${1:?usage: exr2_sparse_test.sh <work folder of run_target_example.sh>}
B=${BUILD:?set BUILD}
cd "$W" || exit 2
id=$(sed -n 's/^commitment ID: //p' cp_commit.log | tr -d ' ')
[ -n "$id" ] || { echo "no commitment ID in $W/cp_commit.log"; exit 2; }
fail=0
for case in honest drop; do
  rm -rf "out-$case"
  if [ $case = drop ]; then export FP_TEST_DROP_EXPERT=0; else unset FP_TEST_DROP_EXPERT; fi
  env HOME="$PWD/home" TMPDIR="$PWD/tmp" "$B/cp_prove" -isk "$PWD/isk" -in "$PWD/in" -out "$PWD/out-$case" > "prove-$case.log" 2>&1
  [ $? = 0 ] || { echo "$case: cp_prove failed (prove-$case.log)"; fail=1; continue; }
  "$B/cp_verify" config ivk in/example.req "out-$case/example.y" "out-$case/example.proof" -id "$id" > "verify-$case.log" 2>&1
  rc=$?
  want=0; [ $case = drop ] && want=1
  if [ $rc = $want ]; then echo "$case: cp_verify exit $rc, as it must"; else echo "$case: cp_verify exit $rc, wanted $want (verify-$case.log)"; fail=1; fi
done
exit $fail
