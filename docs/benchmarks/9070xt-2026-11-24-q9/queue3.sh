#!/bin/bash
# q9 queue 3: gpu split cycles 3 and 4 of S/A/L (order flipped), same protocol as queue.sh.
set -u
S=$(dirname "$(readlink -f "$0")")
bin=$1/ntransformer
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q9
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
export PROFILE_L=$O/learned-train.strp
for c in 3 4; do
  if [ $c = 3 ]; then order="S A L"; else order="L A S"; fi
  for v in $order; do
    [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }
    bash $S/bench1.sh ab-c$c-$v $bin $PR/prompts.json $v
    [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
echo "queue3 done $(date +%T)"
