#!/bin/bash
# q7c final queue: mutant check, ctest on HIP, interleaved plain/MTP A/B (2 cycles, order flipped).
set -u
O=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w2-20261124/q7c/attempts/attempt-0001/outputs
WT=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w2-fw
T=/home/prodrifterdk/.hermes/profiles/backend-pro-plus/cache/scratch
P=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json
bash $O/e2e.sh $T/q7c-bin-mut mut iq2-act-mtp-wrong > $O/mutant-accept-all.log 2>&1
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh q7c-ctest 900 /usr/bin/ctest --test-dir $WT/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest-hip.out 2>&1
echo "ctest rc=$?" >> $O/ctest-hip.out
for c in 1 2; do
  if [ $c = 1 ]; then order="PLAIN MTP"; else order="MTP PLAIN"; fi
  for m in $order; do
    bash $O/bench1.sh ab-c$c-$m $T/q7c-bin-v3 $P 128 $m >> $O/ab.log 2>&1
  done
done
echo done >> $O/ab.log
