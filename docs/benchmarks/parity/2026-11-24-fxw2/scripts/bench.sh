#!/bin/bash
# fxw2 prompt benchmark (Q8b's bench.sh, Box A2): one --bench process (warm-up pass discarded, REPS measured
# passes), Strata's budgets: VRAM expert tier <= 9.27 GiB (Q4X_VRAM_GB=9.95), device <= 14.45 GB incl. the
# desktop, pinned arena <= 10 GiB, 16 GiB cgroup, Strata's expert profile on IQ2_XS (none on Q8_0, as Strata),
# learned profile not written, normal I/O priority.
# usage: bench.sh <name> <q8|iq2> <prompts.json> <binary> [VAR=value ...]   env REPS (2), NGEN (4), CTX (4096)
set -u
name=$1; model=$2; P=$3; bin=$4; shift 4
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/fxw2/bench; mkdir -p $O
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
case $model in
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
       B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=8.88 Q4X_PROFILE=none" ;;
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
       B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_PROFILE=$PROF" ;;
  *) echo "model q8|iq2"; exit 2 ;;
esac
vram=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | tr '\n' ' ')
echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used $vram start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh fxw2-$name ${TMO:-1800} \
    /usr/bin/env $B Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none "$@" \
    $bin -m $M --bench $P --bench-reps ${REPS:-2} --bench-json $O/$name.json -n ${NGEN:-4} -c ${CTX:-4096} -t 0 -v \
    > /dev/null 2>&1
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-fxw2-$name.err $O/$name.err 2>/dev/null
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
grep -o '"prompt_tok_s_median": [0-9.]*' $O/$name.json 2>/dev/null
grep 'prefill chunk\|bench .* pass' $O/$name.err | tail -6
exit $rc
