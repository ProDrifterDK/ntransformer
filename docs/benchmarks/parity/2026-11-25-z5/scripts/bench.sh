#!/bin/bash
# z5 timed A/B (kl8 bench.sh with z5 paths): one --bench process per arm, warm-up discarded, REPS measured passes;
# Strata's budgets: Q4X_VRAM_GB=9.95 (tier <= 9.27 GiB), device <= 14.45 GB incl. the desktop, pinned <= 10 GiB
# (Q8_0 8.88), 16 GiB cgroup, split gpu, normal I/O priority.
# usage: bench.sh <name> <q8|iq2> <prompts.json> <binary> [VAR=value ...]   env REPS (2), NGEN (16)
set -u
name=$1; model=$2; P=$3; bin=$4; shift 4
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/z5/bench; mkdir -p $O
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
case $model in
  q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
       B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=8.88 Q4X_PROFILE=none" ;;
  iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
       B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_PROFILE=$PROF" ;;
esac
vram=$(cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | tr '\n' ' ')
echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used $vram start $(date +%T)"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh z5-$name ${TMO:-1800} \
    /usr/bin/env $B Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none "$@" \
    $bin -m $M --bench $P --bench-reps ${REPS:-2} --bench-json $O/$name.json -n ${NGEN:-16} -c 4096 -t 0 -v \
    > /dev/null 2>&1
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-z5-$name.err $O/$name.err 2>/dev/null
echo "$name rc=$rc end $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
python3 -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
print(' vram_tier_slots', d.get('vram_tier_slots'), 'device_peak', d.get('device_used_peak_gb'))
for s in d['summary']: print(' ', s['prompt'], 'prompt_tok_s', s['prompt_tok_s_median'], 'decode_tok_s', s['decode_tok_s_median'], 'ssd_wait_ms', s.get('ssd_wait_ms_median'), 'file_mb/tok', s.get('file_mb_per_token_median'))
" $O/$name.json 2>/dev/null
exit $rc
