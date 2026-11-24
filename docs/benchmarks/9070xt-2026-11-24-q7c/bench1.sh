#!/bin/bash
# q7c: one bench process at Strata's budgets (a1/bench1.sh: VRAM tier <= 9.27 GiB = Q4X_VRAM_GB 9.95,
# device <= 14.45 GB incl. the desktop (sysfs), pinned arena 10 GiB, 16 GiB cgroup), gpu split, normal
# I/O priority, warm-up pass + 1 measured pass, ctx 4096, Strata's expert profile, no learned profile
# written, prefetch off (the default).
# REPS=<n> (env, default 1): measured passes.
# usage: bench1.sh <run-name> <binary> <prompts.json> <n_gen> <mode: PLAIN|MTP> [VAR=value ...]
#   PLAIN  no MTP head                MTP  Q4X_MTP_HEAD=mtp-q2_0.gguf, Q4X_MTP_DEPTH=3 (Strata's --spec 4),
#                                          min-p 0.5 (default; Strata's --spec-min-p 0.5). The planner keeps MTP
#                                          off in R2, so the depth is forced; the head's 0.90 GB comes out of the
#                                          VRAM tier (planner reservation), as Strata's MTP config did (8.34 vs 9.27 GiB)
set -u
name=$1; bin=$2; P=$3; ngen=$4; mode=$5; shift 5
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q7c; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin"
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none"
case $mode in
  PLAIN) C="" ;;
  MTP)   C="Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf Q4X_MTP_DEPTH=3" ;;
  *) echo "mode PLAIN|MTP"; exit 2 ;;
esac
echo "$name mode $mode loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q7c-$name 1800 \
    /usr/bin/env $B $PR $C "$@" \
    $bin -m $M --bench $P --bench-reps ${REPS:-1} --bench-json $O/$name.json -n $ngen -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats)"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7c-$name.err $O/$name.err 2>/dev/null
exit $rc
