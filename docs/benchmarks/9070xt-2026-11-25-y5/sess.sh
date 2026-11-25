#!/bin/bash
# y5: one engine session = one fresh process (gate.sh's `ours`: warm-up pass + REPS measured passes, 128 tokens,
# greedy, ctx 4096), Strata's budgets unless overridden, plus a per-process VRAM monitor (drm fdinfo, 0.5 s).
# usage: sess.sh <name> <iq|q8> <bin> [VAR=value ...]     env: REPS (1), PROMPTS, IONICE=1 (correctness runs)
set -u
name=$1; m=$2; bin=$3; shift 3
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5; mkdir -p $O/s
S=$(dirname "$(readlink -f "$0")")
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
D=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts
if [ $m = iq ]; then model=$IQ; dm=${DEVMAX:-14.34}; P=${PROMPTS:-$D/prompts.json}
else model=$Q8; dm=${Q8DEVMAX:-14.20}; P=${PROMPTS:-$O/q8set.json}; fi
snap() {
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
pre=$(snap)
pfx=""; [ "${IONICE:-0}" = 1 ] && pfx="/usr/bin/ionice -c 3"
( python3 -I $S/../9070xt-2026-11-23-q4/vram_mon.py $O/s/$name.vram.tsv 0.5 3000 & echo $! > $O/s/$name.mon.pid; wait ) &
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y5-$name 2400 \
  $pfx /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$dm Q4X_RAM_GB=9.87 Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
  $bin -m $model --bench $P --bench-reps ${REPS:-1} --bench-json $O/s/$name.json -n 128 -c 4096 -t 0 -v > $O/s/$name.out 2>&1
rc=$?
kill $(cat $O/s/$name.mon.pid) 2>/dev/null
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y5-$name.err $O/s/$name.err 2>/dev/null
echo "{\"name\": \"$name\", \"bin\": \"$bin\", \"model\": \"$m\", \"env\": \"$*\", \"rc\": $rc, \"pre\": $pre, \"post\": $(snap)}" >> $O/sessions.jsonl
echo "$(date +%T) $name rc=$rc"
exit $rc
