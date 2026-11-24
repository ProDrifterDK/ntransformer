#!/bin/bash
# a1: one bench process at Strata's budgets (q10's bench1.sh: VRAM tier <= 9.27 GiB = Q4X_VRAM_GB 9.95,
# device <= 14.45 GB incl. the desktop (sysfs), pinned arena 10 GiB, 16 GiB cgroup), gpu split, normal
# I/O priority, warm-up pass + 1 measured pass, ctx 4096, Strata's expert profile, no learned profile
# written, prefetch off (the default).
# usage: bench1.sh <run-name> <binary> <prompts.json> <n_gen> <mode: EXACT|TAIL|PRIOR|HCQ8> [VAR=value ...]
#   EXACT  no approximate mode     TAIL  Q4X_ROUTE_TAIL_SKIP=7 (Strata's measured rank)
#   PRIOR  Q4X_ROUTE_PRIOR=1.5 (Strata's recommended value)     HCQ8  Q4X_HC_Q8=1
set -u
name=$1; bin=$2; P=$3; ngen=$4; mode=$5; shift 5
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/a1; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin"
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none"
case $mode in
  EXACT) C="" ;;
  TAIL)  C="Q4X_ROUTE_TAIL_SKIP=7" ;;
  PRIOR) C="Q4X_ROUTE_PRIOR=1.5" ;;
  HCQ8)  C="Q4X_HC_Q8=1" ;;
  *) echo "mode EXACT|TAIL|PRIOR|HCQ8"; exit 2 ;;
esac
echo "$name mode $mode loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh a1-$name 1800 \
    /usr/bin/env $B $PR $C Q4X_STEP_LOG=$O/$name.steps.tsv "$@" \
    $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$name.json -n $ngen -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats)"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$name.err $O/$name.err 2>/dev/null
exit $rc
