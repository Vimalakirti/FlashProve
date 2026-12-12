#!/usr/bin/env bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
#
# A/B benchmark of chunked sessions against the programs' plain batches (docs/chunked-sessions-
# results.md says what each number means and what it does not show). Needs a measuring build
# (BUILD: cp_prove with -measure, and cp_verify) and two work folders that
# examples/run_target_example.sh has filled, both on synthetic weights:
#   PLAIN  a kit without the line lP (e.g. target_small_f2_exr2): one request covers T positions
#   LONG   the same model with a line lP (e.g. target_small_f2_exr2_lp8), and CHUNKS, a folder of
#          0.req .. J-1.req that tests/session_requests.py wrote: one reply of J T positions
# For J requests of T positions it runs, on PLAIN,
#   A  each request alone: J processes of `cp_prove -in` with one request (J openings)
#   B  one batch of J requests: `cp_prove -in` with all J (one opening, after the last request)
#   C  a session of J chunks (`-session -batch J`): each chunk proved when it arrives, opened at the close
# and on LONG
#   D  a session of J chunks that attend to each other: one reply of J T positions (A to C cannot
#      prove such a reply at all: each request is a window of T positions)
# Every proof is checked with cp_verify; a run whose proofs are not all accepted is reported as such.
# Prints one line per mode: wall seconds from the first request to the last proof, seconds from the
# last request to the last proof (latency after the last token), proof bytes, and whether cp_verify
# accepted every proof (with its seconds for A and B; for C and D the chunks' proving seconds).
#   BUILD=... PLAIN=... LONG=... CHUNKS=... [J=3] [GAP=0] tests/bench_sessions.sh
set -u
B=${BUILD:?set BUILD}
P=${PLAIN:?set PLAIN}
L=${LONG:?set LONG}
C=${CHUNKS:?set CHUNKS}
J=${J:-3}
GAP=${GAP:-0}
here=$(cd -- "$(dirname "$0")" && pwd)
now() { date +%s.%N; }
idof() { sed -n 's/^commitment ID: //p' "$1/cp_commit.log" | tr -d ' '; }
bytes() { stat -c %s "$@" | awk '{s += $1} END {print s + 0}'; }
row() { printf '%s | %s | %s | %s | %s | %s | %s | %s\n' "$@"; }
# From the lines "measure: batch" of the logs given: the seconds of the requests' first chains
# (waves) and of the opening (fold_begin, fold_walk, fold_finish, claims), summed over the batches.
stages() {
  awk '/^measure: batch / { for (i = 1; i < NF; i++) { if ($i == "waves") w += $(i + 1); if ($i == "fold_begin" || $i == "fold_walk" || $i == "fold_finish" || $i == "claims") o += $(i + 1) } }
       END { printf "first chains %.3f, opening %.3f", w, o }' "$@"
}
# The plain kit's J requests: its request with the first checked position raised by j, as
# tests/session_test.sh makes them, so that every token stays the model's.
mkreq() {
  python3 - "$P/in/example.req" "$1" "$2" <<'PY'
import struct, sys
b = bytearray(open(sys.argv[1], 'rb').read())
j = int(sys.argv[3])
T = len(b) // 4 - 2
r, e = struct.unpack_from('<2I', b, 4 * T)
if j:
    struct.pack_into('<I', b, 4 * T, min(r + j, e - 1))
open(sys.argv[2], 'wb').write(bytes(b))
PY
}
prove() { # work folder, in, out, log, more options
  local w=$1 i=$2 o=$3 g=$4
  shift 4
  env HOME="$w/home" TMPDIR="$w/tmp" "$B/cp_prove" -isk "$w/isk" -in "$i" -out "$o" -measure "$@" > "$g" 2>&1
}
verify_all() { # work folder, folder with <j>.req, <j>.y, <j>.proof; prints "ok seconds" or "FAILED seconds"
  local w=$1 d=$2 id t0 bad=0
  id=$(idof "$w")
  t0=$(now)
  for ((j = 0; j < J; j++)); do
    "$B/cp_verify" "$w/config" "$w/ivk" "$d/$j.req" "$d/$j.y" "$d/$j.proof" -id "$id" > "$d/verify-$j.log" 2>&1 || bad=1
  done
  echo "$([ $bad = 0 ] && echo ok || echo FAILED) $(echo "$(now) - $t0" | bc)"
}
R=$P/bench
rm -rf "$R" && mkdir -m 700 -p "$R"
echo "mode | requests | positions per reply | wall s (first request to last proof) | s after the last request | proof bytes | cp_verify | stages (s)"

# A: each request alone.
mkdir -p "$R/A/all"
t0=$(now)
for ((j = 0; j < J; j++)); do
  mkdir -p "$R/A/$j/in" "$R/A/$j/out"
  mkreq "$R/A/$j/in/$j.req" "$j"
  cp "$R/A/$j/in/$j.req" "$R/A/all/$j.req"
  tl=$(now)
  prove "$P" "$R/A/$j/in" "$R/A/$j/out" "$R/A/$j/prove.log"
  cp "$R/A/$j/out/$j.y" "$R/A/$j/out/$j.proof" "$R/A/all/" 2>/dev/null
done
t1=$(now)
v=$(verify_all "$P" "$R/A/all")
row A "$J" T "$(echo "$t1 - $t0" | bc)" "$(echo "$t1 - $tl" | bc)" "$(bytes "$R"/A/all/*.proof)" "$v" "$(stages "$R"/A/*/prove.log)"

# B: one batch.
mkdir -p "$R/B/in" "$R/B/out"
for ((j = 0; j < J; j++)); do mkreq "$R/B/in/$j.req" "$j"; done
t0=$(now)
prove "$P" "$R/B/in" "$R/B/out" "$R/B/prove.log"
t1=$(now)
cp "$R"/B/in/*.req "$R/B/out/"
v=$(verify_all "$P" "$R/B/out")
row B "$J" T "$(echo "$t1 - $t0" | bc)" "$(echo "$t1 - $t0" | bc)" "$(bytes "$R"/B/out/*.proof)" "$v" "$(stages "$R"/B/prove.log)"

# C and D: sessions, through tests/session_test.sh, which times the hand-over of each chunk and the
# close, and checks the proofs.
session() { # mode, work folder, [CHUNKS]
  local m=$1 w=$2 log=$R/$1.log
  if [ -n "${3:-}" ]; then
    CHUNKS=$3 BUILD=$B "$here/session_test.sh" "$w" "$J" "$GAP" > "$log" 2>&1
  else
    env -u CHUNKS BUILD=$B "$here/session_test.sh" "$w" "$J" "$GAP" > "$log" 2>&1
  fi
  local rc=$? first last end
  first=$(sed -n 's/^chunk 0 handed over at //p' "$log")
  last=$(sed -n "s/^chunk $((J - 1)) handed over at //p" "$log")
  # The proofs' release: the close's hand-over plus cp_prove's own time from it to the release.
  end=$(echo "$(sed -n 's/^close at //p' "$log") + $(sed -n 's/^measure: session closed: from the file close to the proofs. release \([0-9.]*\) s$/\1/p' "$w/session/prove.log")" | bc)
  local pb
  pb=$(bytes "$w"/session/out/*.proof $( [ -f "$w/session/out/session" ] && echo "$w/session/out/session"))
  row "$m" "$J" "$4" "$(echo "$end - $first" | bc)" "$(echo "$end - $last" | bc)" "$pb" "$([ $rc = 0 ] && echo ok || echo FAILED) ($(grep -c 'cp_verify.* exit 0' "$log") calls accepted)" "chunks $(sed -n 's/^measure: session chunk [0-9]* waited [0-9.]* proved \([0-9.]*\) s$/\1/p' "$log" | paste -sd+ | bc), $(stages "$w/session/prove.log"), $(sed -n 's/^measure: session closed: from the file close to the proofs. release \([0-9.]*\) s$/close \1/p' "$w/session/prove.log")"
}
session C "$P" "" T
session D "$L" "$C" "$J T"
echo "per-stage times: $R/*/prove.log, $P/session/prove.log, $L/session/prove.log (lines measure:)"
