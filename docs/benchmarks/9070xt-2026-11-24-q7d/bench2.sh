#!/bin/bash
# q7d: bench1.sh with the device cap lowered (DEVMAX, default 14.38) so that the sysfs device total incl.
# the desktop stays <= 14.5 GB (at 14.45 the peak was 14.53 plain / 14.56 MTP). VRAM tier <= 9.27 GiB (Q4X_VRAM_GB 9.95),
# pinned arena 10 GiB, 16 GiB cgroup, the planner's split
# (gpu on this box: docs/benchmarks/box-a2-2026-11-24), normal I/O priority, warm-up pass + REPS measured
# passes, ctx 4096, Strata's expert profile, no learned profile written.
# usage: bench1.sh <run-name> <binary> <prompts.json> <n_gen> <mode: PLAIN|MTP|MTPTM> [VAR=value ...]
#   PLAIN  no MTP head
#   MTP    Q4X_MTP_HEAD=mtp-q2_0.gguf, Q4X_MTP_DEPTH=3 (Strata's --spec 4), min-p 0.5 (the default; Strata's
#          --spec-min-p 0.5), batched verify windows (Q4X_VERIFY_BATCH=1, the default). The planner keeps MTP
#          off in R2, so the depth is forced.
#   MTPTM  MTP with token-major window rows (Q4X_VERIFY_BATCH=0, the Q7c path)
set -u
name=$1; bin=$2; P=$3; ngen=$4; mode=$5; shift 5
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q7d; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin"
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=${DEVMAX:-14.38} Q4X_RAM_GB=10 Q4X_PROFILE_OUT=none"
H="Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf Q4X_MTP_DEPTH=3"
case $mode in
  PLAIN) C="" ;;
  MTP)   C="$H" ;;
  MTPTM) C="$H Q4X_VERIFY_BATCH=0" ;;
  *) echo "mode PLAIN|MTP|MTPTM"; exit 2 ;;
esac
echo "$name mode $mode loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used $(cat /sys/class/drm/card1/device/mem_info_vram_used) disk $(awk '$3=="nvme2n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q7d-$name 1800 \
    /usr/bin/env $B $PR $C "$@" \
    $bin -m $M --bench $P --bench-reps ${REPS:-1} --bench-json $O/$name.json -n $ngen -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme2n1"{print $6,$10}' /proc/diskstats)"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7d-$name.err $O/$name.err 2>/dev/null
exit $rc
