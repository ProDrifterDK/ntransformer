#!/bin/bash
# Lane x5 profile 7 (non-gating, ionice idle): x5d at Q4X_PREFILL_KEEP_TOKENS 1 and 2.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5d
c=111
for k in 1 2; do
  XENV="Q4X_PREFILL_KEEP_TOKENS=$k" IONICE=1 bash $H/run.sh $c on-x || exit $?
  c=$((c + 1))
done
