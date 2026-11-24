#!/bin/bash
# q10: one bench process at Strata's budgets (VRAM tier <= 9.27 GiB = Q4X_VRAM_GB 9.95, device <= 14.45 GB
# incl. the desktop (sysfs), pinned arena 10 GiB, 16 GiB cgroup), gpu split, normal I/O priority, warm-up
# pass + 1 measured pass, ctx 4096, no learned profile written.
# usage: bench1.sh <run-name> <binary> <iq2|q8> <prompts.json> <n_gen> <config: OFF|PF|CH|PFCH> [VAR=value ...]
#   OFF  the default (no prefetch, one request per expert matrix)
#   PF   Q4X_PREFETCH=1 (next-layer prefetch)
#   CH   Q4X_READ_CHUNK_KB=0 (adaptive chunking)
#   PFCH both
# IQ2_XS uses Strata's expert-profile.bin (as q9/wp2); Q8_0 none (Strata's profile is for the ISTA file).
set -u
name=$1; bin=$2; m=$3; P=$4; ngen=$5; cfg=$6; shift 6
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q10; mkdir -p $O
case $m in
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
       PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin" ;;
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
       PR="Q4X_PROFILE=none" ;;
  *) echo "model iq2|q8"; exit 2 ;;
esac
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none"
case $cfg in
  OFF)  C="" ;;
  PF)   C="Q4X_PREFETCH=1" ;;
  CH)   C="Q4X_READ_CHUNK_KB=0" ;;
  PFCH) C="Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0" ;;
  *) echo "config OFF|PF|CH|PFCH"; exit 2 ;;
esac
echo "$name $m cfg $cfg loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q10-$name 1800 \
    /usr/bin/env $B $PR $C Q4X_STEP_LOG=$O/$name.steps.tsv "$@" \
    $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$name.json -n $ngen -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats)"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q10-$name.err $O/$name.err 2>/dev/null
exit $rc
