#!/bin/bash
# Lane x5 profile (non-gating, before the clean-box flag: ionice idle, so seconds are not timings; bytes read,
# hits and experts touched are): our IQ2_XS session at the gate budgets, this lane's default (stream batches,
# 16 readers), its Q4X_PREFILL_ADMIT=1 (the old admission rule), and d0616d2's binary; then acc.sh.
set -u
H=$(cd "$(dirname "$0")" && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
IONICE=1 bash $H/run.sh 90 on on-admit ob || exit $?
bash $H/acc.sh $O/ntransformer-x5 > $O/acc.out 2>&1
exit $?
