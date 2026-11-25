#!/bin/bash
# Lane x5 profile 10 (non-gating, ionice idle): Q8_0 P1chat76 + S1 on x5e: default (stream, keep 2) and
# Q4X_PREFILL_ADMIT=1 (the old admission with readers 16, merged reads, predict-min 2).
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5e
IONICE=1 bash $H/run.sh 140 oc-n || exit $?
XENV="Q4X_PREFILL_ADMIT=1" IONICE=1 bash $H/run.sh 140 oc-x
