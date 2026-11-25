#!/bin/bash
# Lane x5 profile 6 (non-gating, ionice idle): the candidate x5d (keep 8, predict-min 2, merged reads, 16 readers),
# its Q4X_PREFILL_KEEP_TOKENS=0, d0616d2's binary (decode A/B on the same box state), then acc.sh on x5d.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
export NEW=$O/ntransformer-x5d
IONICE=1 bash $H/run.sh 110 on || exit $?
XENV="Q4X_PREFILL_KEEP_TOKENS=0" IONICE=1 bash $H/run.sh 110 on-x || exit $?
IONICE=1 bash $H/run.sh 110 ob || exit $?
bash $H/acc.sh $NEW > $O/acc-x5d.out 2>&1
