#!/bin/bash
# Q4 decode benchmark at Strata's budgets (VRAM expert tier <= 9.27 GiB = 9.95 GB, device <= 14.45 GB (sysfs, incl. the desktop),
# pinned arena 10 GiB, 16 GiB cgroup), normal I/O priority, Strata's expert profile (as its runs used),
# strata-data prompts S1, S2, P512: one warm-up pass + REPS passes, 128 generated tokens, greedy.
# usage: bench.sh <tag> <model q8|iq2> <split cpu|gpu|hybrid> <binary> [reps] [timeout_s] [prompts.json]
# Output: dumps/q4/<tag>.{json,err,out}
set -u
tag=$1; model=$2; mode=$3; bin=$4; reps=${5:-6}; tmo=${6:-2400}
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/q4; mkdir -p $O
case $model in
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  *) echo "model q8|iq2"; exit 2 ;;
esac
P=${7:-/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json}
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
echo "q4-$tag loadavg before: $(cut -d' ' -f1-3 /proc/loadavg)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q4-$tag $tmo \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=$mode Q4X_PROFILE=$PROF \
    $bin -m $M --bench $P --bench-reps $reps --bench-json $O/$tag.json -n 128 -c 4096 -t 0
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q4-$tag.err $O/$tag.err 2>/dev/null
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q4-$tag.out $O/$tag.out 2>/dev/null
echo "q4-$tag rc=$rc loadavg after: $(cut -d' ' -f1-3 /proc/loadavg)"
exit $rc
