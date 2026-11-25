#!/bin/bash
# Lane x5 profile 7b (non-gating, ionice idle): x5d at Q4X_PREFILL_KEEP_TOKENS 4.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5d
c=113
for k in 4; do
  XENV="Q4X_PREFILL_KEEP_TOKENS=$k" IONICE=1 bash $H/run.sh $c on-x || exit $?
  c=$((c + 1))
done
