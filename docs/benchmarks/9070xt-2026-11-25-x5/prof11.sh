#!/bin/bash
# Lane x5 profile 11 (non-gating, ionice idle): test_moe_planner, then Q8_0 P1chat76 + S1 on x5f (6 readers for
# experts > 3 MB) and d0616d2 in the same hour.
set -u
H=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$H/../../.." && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh x5-planner 300 $WT/build-hip/test_moe_planner > $O/planner.out 2>&1
echo "planner rc=$?" >> $O/planner.out
export NEW=$O/ntransformer-x5f
IONICE=1 bash $H/run.sh 150 oc-n oc-b
