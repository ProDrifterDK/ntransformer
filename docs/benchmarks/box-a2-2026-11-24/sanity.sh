#!/bin/bash
# Box A2 orientation decode (not a gate): S1, 128 generated tokens, ctx 4096, Strata's budgets (VRAM tier
# <= 9.27 GiB = Q4X_VRAM_GB 9.95, device <= 14.45 GB incl. the desktop (sysfs), pinned arena 10 GiB,
# STAGE_MEM=16G cgroup), normal I/O priority, no learned profile written. One bench process per
# (file, split): warm-up pass + 3 measured passes (--bench-reps 3); medians from the JSON.
# IQ2_XS uses Strata's expert-profile.bin, Q8_0 none (as q9/q10/wp2).
#   split: plan (Q4X_MISS_SPLIT unset: the planner picks), gpu, hybrid, cpu
# usage: sanity.sh <binary> <out dir> [files] [splits]
set -u
bin=$1; OUT=$(readlink -f "$2"); mkdir -p "$OUT"
files=${3:-"iq2 q8"}; splits=${4:-"plan gpu hybrid cpu"}
P=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/s1only.json
S=/home/prodrifterdk/.hermes/workspaces/rocm-trial
for f in $files; do
  case $f in
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
         PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin" ;;
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
         PR="Q4X_PROFILE=none" ;;
  esac
  for sp in $splits; do
    [ $sp = plan ] && SP="" || SP="Q4X_MISS_SPLIT=$sp"
    n=m0-sanity${TAG:-}-$f-$sp
    echo "$n loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used_dgpu $(cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1) disk_nvme2n1 $(awk '$3=="nvme2n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh $n 1800 \
        /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_PROFILE_OUT=none $PR $SP ${EXTRA:-} \
        $bin -m $M --bench $P --bench-reps 3 --bench-json $OUT/$f-$sp.json -n 128 -c 4096 -t 0 > /dev/null 2>&1
    rc=$?
    echo "$n rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    cp $S/stage-$n.err $OUT/$f-$sp.err 2>/dev/null
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
