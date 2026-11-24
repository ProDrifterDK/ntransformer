#!/bin/bash
# q10 second queue: v3 (the committed code: v2 plus polling a pending prediction at the next layer's
# readback and while the host spins for its router) - correctness, then OFF vs P3C interleaved.
# usage: queue3.sh <v2 binary dir (OFF)> <v3 binary dir>
set -u
S=$(dirname "$(readlink -f "$0")")
b2=$1/ntransformer; b3=$2/ntransformer
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q10
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
stop() { [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }; }
run() { stop; bash $S/bench1.sh "$@"; [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }; return 0; }
stop; bash $S/correct.sh $b3 v3 q8-gpu-act-pf iq2-gpu-act-pf iq2-hyb-pf || [ $? != 3 ] || exit 3
c=3
for order in "P3C OFF" "OFF P3C" "P3C OFF"; do
  c=$((c+1))
  for v in $order; do
    if [ $v = OFF ]; then run ab-c$c-OFF-iq2 $b2 iq2 $PR/prompts.json 128 OFF; else run ab-c$c-P3C-iq2 $b3 iq2 $PR/prompts.json 128 PFCH; fi
  done
done
c=2
for order in "P3C OFF" "OFF P3C"; do
  c=$((c+1))
  for v in $order; do
    if [ $v = OFF ]; then run ab-c$c-OFF-q8 $b2 q8 $O/q8-prompts.json 48 OFF; else run ab-c$c-P3C-q8 $b3 q8 $O/q8-prompts.json 48 PFCH; fi
  done
done
echo "queue3 done $(date +%T)"
