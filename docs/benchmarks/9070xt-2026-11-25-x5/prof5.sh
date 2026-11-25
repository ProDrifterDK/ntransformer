#!/bin/bash
# Lane x5 profile 5 (non-gating, ionice idle): x5c (Q4X_PREFILL_PREDICT_MIN) at predict-min 2 and 3, and 32 readers.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5c
c=100
for x in "Q4X_PREFILL_PREDICT_MIN=2" "Q4X_PREFILL_PREDICT_MIN=3" "Q4X_READERS=32"; do
  XENV="$x" IONICE=1 bash $H/run.sh $c on-x || exit $?
  c=$((c + 1))
done
