#!/bin/bash
# g6: the two wave-6 lanes' timed A/Bs in the clean window, before the gates, through the lanes' own scripts (each
# keeps its protocol, arms, binaries and budgets; outputs redirected to dumps/g6/lab/<lane>):
#   x6  docs/benchmarks/9070xt-2026-11-26-x6/ab.sh <cycle>: sb obn obb sa oan oab sc ocn ocb (reversed on odd cycles);
#       NEW = x6's binary dumps/x6/ntransformer-x6 (60de1756b781935f = 60c5be1), BASE = d9228f3 (0b8f071ddf4180be);
#       scored by its abscore.py
#   y6  docs/benchmarks/9070xt-2026-11-26-y6/gate.sh <cycle> <arms> in cycles.sh's order (even: sb ob ob0 obp sa op
#       op0 opp, odd: sa opp op0 op sb obp ob0 ob); BIN = y6's final binary (59e26fdd88a789b0 = a66bfc8),
#       BASE = d9228f3 (303361f0905fd46c, g5's frozen binary); scored by its score.py (Y6_GATE_DIR)
# Per cycle the two lanes alternate which runs first (even: x6 then y6, odd: y6 then x6). Cycle 0 is discarded
# (warm-up), 1-6 are measured. Every session inside the lane scripts waits for CLEAN_BOX (60 s poll), Bonsai asleep
# and memwait.sh 12 3.5; Strata runs first in every pair (equal-RAM rule per session).
# usage: lab.sh <cycle>...      stop: touch dumps/g6/STOP (checked between the lanes; each lane script has its own STOP)
set -u
H=$(cd "$(dirname "$0")" && pwd)
B=$(cd "$H/.." && pwd)
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6; L=$G/lab; mkdir -p $L/x6 $L/y6
x6() { O=$L/x6 LOG=$L/x6/sessions.jsonl bash $B/9070xt-2026-11-26-x6/ab.sh $1; }
y6() { if (( $1 % 2 == 0 )); then O=$L/y6 bash $B/9070xt-2026-11-26-y6/gate.sh $1 sb ob ob0 obp sa op op0 opp
       else O=$L/y6 bash $B/9070xt-2026-11-26-y6/gate.sh $1 sa opp op0 op sb obp ob0 ob; fi; }
for c in "$@"; do
  if (( c % 2 == 0 )); then order="x6 y6"; else order="y6 x6"; fi
  for l in $order; do
    [ -f $G/STOP ] && { echo "STOP"; exit 0; }
    echo "$(date '+%F %T') lab cycle $c: $l"
    $l $c; rc=$?
    echo "$(date '+%F %T') lab cycle $c: $l rc=$rc"
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
exit 0
