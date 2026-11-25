#!/bin/bash
# Lane x5 profile 4 (non-gating, ionice idle): ctest subset on the tree, then the merged-read binary (x5b) at the
# default (16 readers, merge 4 MiB), with Q4X_READ_MERGE_KB=0, and with 64 readers.
set -u
H=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$H/../../.." && pwd)
export O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5
export LOG=$O/sessions-prof.jsonl
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh x5-ctest 900 /usr/bin/ctest --test-dir $WT/build-hip \
  -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.out 2>&1
echo "ctest rc=$?"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x5-ctest.out $O/ctest.stage.out 2>/dev/null
export NEW=$O/ntransformer-x5b
c=95
for x in "" "Q4X_READ_MERGE_KB=0" "Q4X_READERS=64"; do
  XENV="$x" IONICE=1 bash $H/run.sh $c on-x || exit $?
  c=$((c + 1))
done
