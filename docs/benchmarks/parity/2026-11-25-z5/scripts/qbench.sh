#!/bin/bash
# z5 timed A/B against d0616d2 (frozen gate binary dfb06aa0), after the clean-box flag (polled every 60 s):
# Q8_0 P76 + P512, 16 generated tokens, 3 rounds; IQ2_XS same prompts, 2 rounds; arms interleaved, order
# flipped each round. usage: qbench.sh <new binary>
set -u
S=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w5-20261125/z5/attempts/attempt-0001/outputs/scripts
BASE=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/ntransformer-gate2
NEW=$1
P=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/kl8/attempts/attempt-0001/outputs/scripts/p76-p512.json
until [ -e /home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX ]; do sleep 60; done
echo "clean box $(date +%T)"
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then o="base new"; else o="new base"; fi
  for a in $o; do b=$BASE; [ $a = new ] && b=$NEW; bash $S/bench.sh q8-$a-r$r q8 $P $b; done
done
for r in 1 2; do
  if [ $((r % 2)) = 1 ]; then o="new base"; else o="base new"; fi
  for a in $o; do b=$BASE; [ $a = new ] && b=$NEW; bash $S/bench.sh iq2-$a-r$r iq2 $P $b; done
done
echo bench-done
