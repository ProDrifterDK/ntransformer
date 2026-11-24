#!/bin/bash
# q9: one bench process, IQ2_XS, gpu split, Strata's budgets (VRAM tier <= 9.27 GiB = Q4X_VRAM_GB 9.95,
# device <= 14.45 GB incl. the desktop (sysfs), pinned arena 10 GiB, 16 GiB cgroup), normal I/O priority,
# warm-up pass + REPS measured passes (default 1), 128 tokens, ctx 4096.
# usage: bench1.sh <run-name> <binary> <prompts.json> <config: S|A|L|T> [VAR=value ...]
#   S static: Strata's profile, swaps off (Q4X_SWAP_EVERY=0: the engine before Q9's cadence)
#   A adaptive: Strata's profile, swaps 16/96 (Q9 default cadence)
#   L learned: PROFILE_L (the learned profile of the training session), swaps 16/96
#   T training: Strata's profile, swaps 16/96, learned profile written to $O/learned-<name>.strp
# Every run writes its own learned profile to $O/<run-name>.out.strp (never the default cache path).
set -u
name=$1; bin=$2; P=$3; cfg=$4; shift 4
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q9; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
STRATA=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu"
case $cfg in
  S) C="Q4X_PROFILE=$STRATA Q4X_SWAP_EVERY=0" ;;
  A) C="Q4X_PROFILE=$STRATA" ;;
  L) C="Q4X_PROFILE=${PROFILE_L:?PROFILE_L}" ;;
  T) C="Q4X_PROFILE=$STRATA" ;;
  *) echo "config S|A|L|T"; exit 2 ;;
esac
echo "$name cfg $cfg loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q9-$name 1800 \
    /usr/bin/env $B $C Q4X_PROFILE_OUT=$O/$name.out.strp Q4X_STEP_LOG=$O/$name.steps.tsv "$@" \
    $bin -m $M --bench $P --bench-reps ${REPS:-1} --bench-json $O/$name.json -n 128 -c 4096 -t 0 > /dev/null 2>&1
rc=$?
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats)"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q9-$name.err $O/$name.err 2>/dev/null
exit $rc
