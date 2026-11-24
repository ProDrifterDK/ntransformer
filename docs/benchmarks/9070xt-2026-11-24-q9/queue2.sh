#!/bin/bash
# q9 queue 2: hybrid split (where CPU-lane misses never enter VRAM unless swapped in, Q4's note):
# I7 with swaps (RAM 5 GiB vs 2.5 GiB + 2 readers must give the same logits), then static vs adaptive
# vs learned, 2 interleaved cycles. Stop: touch $O/STOP. usage: queue2.sh <frozen binary dir>
set -u
S=$(dirname "$(readlink -f "$0")")
bin=$1/ntransformer
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q9
PR=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
export PROFILE_L=$O/learned-train.strp
stop() { [ -f $O/STOP ] && { echo "STOP flag"; exit 0; }; }
stop; bash $S/correct.sh $bin v1 iq2-hyb iq2-hyb-b || [ $? != 3 ] || exit 3
for c in 1 2; do
  if [ $c = 1 ]; then order="S A L"; else order="L A S"; fi
  for v in $order; do
    stop; bash $S/bench1.sh hy-c$c-$v $bin $PR/prompts.json $v Q4X_MISS_SPLIT=hybrid
    [ $? = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
echo "queue2 done $(date +%T)"
