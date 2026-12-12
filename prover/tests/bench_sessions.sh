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
# and, if ONESHOT names the work folder of a kit whose T is J times LONG's, with the same reply as
# its in/example.req (target_small_f2_exr2_lt8 for J = 4: its README says how it was made),
#   E  that reply proved in one request, which can start only once the whole reply exists
# Every proof is checked with cp_verify; a run whose proofs are not all accepted is reported as such.
# Prints one line per mode: wall seconds from the first request to the last proof, seconds from the
# last request to the last proof (latency after the last token), proof bytes, and whether cp_verify
# accepted every proof (with its seconds for A and B; for C and D the chunks' proving seconds).
#   BUILD=... PLAIN=... LONG=... CHUNKS=... [J=3] [GAP=0] [ONESHOT=...] tests/bench_sessions.sh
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
# A running service's seconds in a log of cp_prove -in: from "measure: ready" (start-up done) to the
# batch's proofs staged, so that the process's start-up, which a service pays once, is left out as
# it is for the sessions (tests/session_test.sh hands chunk 0 over after "ready"). "startup" prints
# the seconds from the process's start to "ready" instead.
served() {
  awk '/^measure: ready / { r = $3; p = $5 } /^measure: batch / { for (i = 1; i < NF; i++) if ($i == "staged") st = $(i + 1) }
       END { if (mode == "startup") printf "%.3f", r - p; else printf "%.3f", st - r }' mode="${2:-}" "$1"
}
sum_served() { local s=0 f; for f in "$@"; do s=$(echo "$s + $(served "$f")" | bc); done; echo "$s"; }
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
echo "mode | requests | positions per reply | service s (first request to last proof) | s after the last request | proof bytes | cp_verify | stages (s)"
echo "(A, B: seconds from cp_prove's \"ready\" to its proofs staged, summed over A's processes as one service would run them back to back; each process's start-up is printed apart. C, D: from chunk 0's hand-over, after \"ready\", to the proofs' release.)"

# A: each request alone.
mkdir -p "$R/A/all"
t0=$(now)
for ((j = 0; j < J; j++)); do
  mkdir -p "$R/A/$j/in"  # -out must not exist yet (cp-spool)
  mkreq "$R/A/$j/in/$j.req" "$j"
  cp "$R/A/$j/in/$j.req" "$R/A/all/$j.req"
  prove "$P" "$R/A/$j/in" "$R/A/$j/out" "$R/A/$j/prove.log"
  cp "$R/A/$j/out/$j.y" "$R/A/$j/out/$j.proof" "$R/A/all/" 2>/dev/null
done
t1=$(now)
v=$(verify_all "$P" "$R/A/all")
row A "$J" T "$(sum_served "$R"/A/*/prove.log)" "$(served "$R/A/$((J - 1))/prove.log")" "$(bytes "$R"/A/all/*.proof)" "$v" "$(stages "$R"/A/*/prove.log), start-up $(served "$R/A/0/prove.log" startup) per process, process wall $(echo "$t1 - $t0" | bc) in all"

# B: one batch.
mkdir -p "$R/B/in"
for ((j = 0; j < J; j++)); do mkreq "$R/B/in/$j.req" "$j"; done
t0=$(now)
prove "$P" "$R/B/in" "$R/B/out" "$R/B/prove.log"
t1=$(now)
cp "$R"/B/in/*.req "$R/B/out/"
v=$(verify_all "$P" "$R/B/out")
row B "$J" T "$(served "$R/B/prove.log")" "$(served "$R/B/prove.log")" "$(bytes "$R"/B/out/*.proof)" "$v" "$(stages "$R"/B/prove.log), start-up $(served "$R/B/prove.log" startup), process wall $(echo "$t1 - $t0" | bc)"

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
if [ -n "${ONESHOT:-}" ]; then
  O=$ONESHOT
  t0=$(now)
  prove "$O" "$O/in" "$R/E-out" "$R/E-prove.log"
  t1=$(now)
  "$B/cp_verify" "$O/config" "$O/ivk" "$O/in/example.req" "$R/E-out/example.y" "$R/E-out/example.proof" -id "$(idof "$O")" > "$R/E-verify.log" 2>&1
  v="$([ $? = 0 ] && echo ok || echo FAILED) ($(tail -n 1 "$R/E-verify.log"))"
  row E 1 "$J T in one" "$(served "$R/E-prove.log")" "$(served "$R/E-prove.log")" "$(bytes "$R/E-out/example.proof")" "$v" "$(stages "$R/E-prove.log"), start-up $(served "$R/E-prove.log" startup), process wall $(echo "$t1 - $t0" | bc)"
fi
echo "per-stage times: $R/*/prove.log, $P/session/prove.log, $L/session/prove.log (lines measure:)"
