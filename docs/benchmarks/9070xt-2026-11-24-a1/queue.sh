#!/bin/bash
# a1 queue: interleaved A/B of the four modes (exact and the three approximate ones) on IQ2_XS at
# Strata's budgets, S1/S2/P512, 128 tokens, 3 cycles with the order rotated; after cycle 1 the
# forced-token KL runs on cycle 1's exact outputs. STOP file in the dumps dir stops between runs.
# usage: queue.sh <binary>
set -u
S=$(dirname "$(readlink -f "$0")")
bin=$1
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/a1
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json
stop() { [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }; }
run() { stop; bash $S/bench1.sh "$@"; [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }; return 0; }
c=0
for order in "EXACT TAIL PRIOR HCQ8" "HCQ8 PRIOR TAIL EXACT" "TAIL EXACT HCQ8 PRIOR"; do
  c=$((c+1))
  for m in $order; do run ab-c$c-$m $bin $PR 128 $m; done
  if [ $c = 1 ]; then stop; bash $S/kl_runs.sh $bin $O/ab-c1-EXACT.json $PR || [ $? != 3 ] || exit 3; fi
done
echo "queue done $(date +%T)"
