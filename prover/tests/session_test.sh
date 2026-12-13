#!/usr/bin/env bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# Test of a chunked session (cp_prove -session; docs/chunked-sessions-design.md, 3.2). Needs a test
# build (BUILD) and a work folder that examples/run_target_example.sh has filled for a kit whose
# policy has slots >= N. Starts cp_prove -session -batch N, then hands it N chunks one by one, each
# GAP seconds after the last (default 0: as soon as the previous one is proved), then the file close.
# Every chunk's proof must verify. Chunk 0 is the kit's request; chunk j > 0 is that request with
# its first checked position r raised by j, so the chunks differ while every token stays the model's.
# Under a line lP chunk j > 0 attends to the chunks before it, so that rule gives tokens that are not
# the model's: there set CHUNKS to a folder with 0.req .. N-1.req, which tests/session_requests.py
# writes from the integer model's first choices.
#   BUILD=... [CHUNKS=...] [PROVE_ARGS="-memory ..."] tests/session_test.sh <work folder> [N] [GAP]
set -u
W=${1:?usage: session_test.sh <work folder> [N] [GAP seconds]}
N=${2:-4}
GAP=${3:-0}
B=${BUILD:?set BUILD}
cd "$W" || exit 2
id=$(sed -n 's/^commitment ID: //p' cp_commit.log | tr -d ' ')
[ -n "$id" ] || { echo "no commitment ID in $W/cp_commit.log"; exit 2; }
rm -rf session && mkdir -m 700 session session/in session/stage
for ((j = 0; j < N; j++)); do
  if [ -n "${CHUNKS:-}" ]; then
    cp "$CHUNKS/$j.req" "$W/session/stage/$j.req" || exit 2
    continue
  fi
  python3 - "$W/in/example.req" "$W/session/stage/$j.req" "$j" <<'PY'
import struct, sys
b = bytearray(open(sys.argv[1], 'rb').read())
j = int(sys.argv[3])
T = len(b) // 4 - 2
r, e = struct.unpack_from('<2I', b, 4 * T)
if j:
    struct.pack_into('<I', b, 4 * T, min(r + j, e - 1))  # chunk j covers r + j .. e - 1
open(sys.argv[2], 'wb').write(bytes(b))
PY
done
env HOME="$PWD/home" TMPDIR="$PWD/tmp" "$B/cp_prove" -isk "$PWD/isk" -in "$PWD/session/in" -out "$PWD/session/out" \
  -session -batch "$N" -measure ${PROVE_ARGS:-} > session/prove.log 2>&1 &
pid=$!
# wait for the end of set-up: the program's line that says that it is ready
until grep -q "^measure: ready" session/prove.log || ! kill -0 $pid 2>/dev/null; do sleep 0.2; done
for ((j = 0; j < N; j++)); do
  mv "session/stage/$j.req" "session/in/$j.req"
  echo "chunk $j handed over at $(date +%s.%N)"
  # wait until chunk j is proved, then GAP seconds
  until grep -q "^measure: session chunk $j " session/prove.log || ! kill -0 $pid 2>/dev/null; do sleep 0.05; done
  sleep "$GAP"
done
: > session/in/close
echo "close at $(date +%s.%N)"
wait $pid
rc=$?
echo "cp_prove exit $rc"
grep "^measure: session\|^measure: batch" session/prove.log | sed 's/coins drawn.*//'
fail=$((rc != 0))
if grep -q '^lP ' config/policy.txt; then
  # KV tables (docs/chunked-sessions-design.md, 3.3.2): chunk files and the session's file, checked
  # together by cp_verify -session, which reads <k>.req, <k>.y, <k>.chunk and `session`.
  mkdir -p session/check
  for ((j = 0; j < N; j++)); do
    cp "session/in/$j.req" "session/check/$j.req"
    cp "session/out/$j.y" "session/check/$j.y"
    cp "session/out/$j.proof" "session/check/$j.chunk"
  done
  cp session/out/session session/check/session || fail=1
  "$B/cp_verify" -session config ivk session/check "$N" -id "$id" > session/verify-session.log 2>&1
  r=$?
  echo "session of $N chunks: cp_verify -session exit $r, $(tail -n 1 session/verify-session.log)"
  [ $r = 0 ] || fail=1
  exit $fail
fi
for ((j = 0; j < N; j++)); do
  "$B/cp_verify" config ivk "session/in/$j.req" "session/out/$j.y" "session/out/$j.proof" -id "$id" > "session/verify-$j.log" 2>&1
  r=$?
  echo "chunk $j: cp_verify exit $r, $(tail -n 1 session/verify-$j.log)"
  [ $r = 0 ] || fail=1
done
exit $fail
