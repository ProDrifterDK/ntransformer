#!/bin/bash
# Lane x5 (Phase 3B wave 5): one session per arm, Q12's protocol (docs/benchmarks/9070xt-2026-11-25-gate2/gate.sh):
# a fresh engine process, a warm-up pass over the prompts (discarded) and one measured pass, 128 generated tokens,
# greedy, EOS off, ctx 4096; Strata through strata-data/scripts/run_qwen.sh (its baseline configuration).
# usage: run.sh <cycle> <arm>...
# arms: sa sb (Strata (a) IQ2_XS + MTP / (b) no MTP, prompts.json)   sc (Strata Q8_0, no MTP, $PQ8)
#       on / ob   ours IQ2_XS plain: on = this lane's binary ($NEW), ob = d0616d2's (dumps/q12/ntransformer-gate2)
#       oc-n / oc-b  ours Q8_0 plain, same two binaries, $PQ8
#       on-admit  this lane's binary with Q4X_PREFILL_ADMIT=1 (attribution)   on-r6  with Q4X_READERS=6
# Budgets (ours, as Q12): Q4X_VRAM_GB=9.95 (tier <= 9.27 GiB), Q4X_DEVICE_MAX_GB=14.34 (IQ2_XS) / 14.20 (Q8_0),
# Q4X_RAM_GB=9.87 (pinned <= 10 GiB), Strata's expert profile, no learned profile, STAGE_MEM=16G.
# Strata: --vram-reserve-mib 3072 --resident-budget-gib 10. IONICE=1 runs ours at ionice -c 3 (correctness runs).
# Each session logs box snapshots (sysfs VRAM used, nvme2n1 sectors read, PC801 temperature, load, MemAvailable).
set -u
cyc=$1; shift
D=/home/prodrifterdk/.hermes/workspaces/strata-data
O=${O:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5}; mkdir -p $O
LOG=${LOG:-$O/sessions.jsonl}
NEW=${NEW:-$O/ntransformer-x5}
BASE=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/ntransformer-gate2
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
PIQ=$D/prompts/prompts.json
PQ8=${PQ8:-$O/q8set.json}   # P1chat76 + S1 (Q12's q8set without S2 / P512, for time)
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
IO=(); [ "${IONICE:-0}" = 1 ] && IO=(/usr/bin/ionice -c 3)
[ -f $PQ8 ] || python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump([p for p in d if p['name'] in ('P1chat76','S1')], open(sys.argv[2],'w'))" \
  /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/q8set.json $PQ8 || exit 2
snap() {
  local hw t
  for hw in /sys/class/hwmon/hwmon*; do [ "$(cat $hw/name)" = nvme ] && readlink -f $hw/device | grep -q nvme2 && t=$(cat $hw/temp1_input); done
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "nvme2_temp_mc": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "${t:-null}" "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
ours() {   # ours <name> <bin> <model> <prompts> [VAR=value ...]
  local name=$1 bin=$2 m=$3 p=$4 dm=14.34; shift 4
  [ $m = $Q8 ] && dm=14.20
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x5-$name 2400 \
    "${IO[@]}" /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$dm Q4X_RAM_GB=9.87 Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    $bin -m $m --bench $p --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x5-$name.err $O/$name.err 2>/dev/null
  return $rc
}
strata() {   # strata <name> <cfg> <prompts>
  bash $D/scripts/run_qwen.sh x5-$1 3600 $2 1 128 1 $3 > $O/$1.strata.out 2>&1
}
for arm in "$@"; do
  name=c$cyc-$arm
  pre=$(snap)
  case $arm in
    sa) strata $name mtp $PIQ ;;
    sb) strata $name nomtp $PIQ ;;
    sc) strata $name q8nomtp $PQ8 ;;
    on) ours $name $NEW $IQ $PIQ ;;
    ob) ours $name $BASE $IQ $PIQ ;;
    on-admit) ours $name $NEW $IQ $PIQ Q4X_PREFILL_ADMIT=1 ;;
    on-r6) ours $name $NEW $IQ $PIQ Q4X_READERS=6 ;;
    on-x) ours $name $NEW $IQ $PIQ ${XENV:-} ;;   # attribution: XENV="VAR=value ..."
    oc-x) ours $name $NEW $Q8 $PQ8 ${XENV:-} ;;
    oc-n) ours $name $NEW $Q8 $PQ8 ;;
    oc-b) ours $name $BASE $Q8 $PQ8 ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  rc=$?
  echo "{\"cycle\": $cyc, \"arm\": \"$arm\", \"name\": \"$name\", \"rc\": $rc, \"pre\": $pre, \"post\": $(snap)}" >> $LOG
  echo "$(date +%T) $name rc=$rc"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
exit 0
