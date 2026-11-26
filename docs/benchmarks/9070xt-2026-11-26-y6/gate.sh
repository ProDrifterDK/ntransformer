#!/bin/bash
# y6 (Phase 3B wave 6) timed A/B: IQ2_XS decode S1/S2/P512 of this lane's binary against Strata (b) / (a) and against
# d9228f3's binary (the wave-5 gate binary, sha 303361f0905fd46c), g5's section-10 protocol and budgets
# (docs/benchmarks/9070xt-2026-11-25-gate3/gate.sh): one session = one fresh process, warm-up pass + 1 measured pass,
# 128 tokens, greedy, ctx 4096, Strata first in every pair and the pair order reversed per cycle (cycles.sh), ours
# pinned per session to the partner Strata session's RAM copy (Q4X_RAM_GB = min(9.87, copy - 0.13)), Strata's expert
# profile, Q4X_VRAM_GB 9.95, Q4X_DEVICE_MAX_GB 14.34, STAGE_MEM 16G, normal I/O priority. Every session waits for
# qwen38-engine/CLEAN_BOX, for the bonsai27b llama-server to be asleep, and for memwait.sh (MemAvailable >= 12 GiB,
# device VRAM in use <= 3.5 GB).
# Arms:  sb Strata (b) no MTP      sa Strata (a) MTP
#        ob  ours (BIN) plain       ob0 d9228f3 (BASE) plain        <- pinned to sb's copy
#        op  ours, the planner's MTP choice (head given)   op0 the same on d9228f3   <- pinned to sa's copy
#        obp / opp  ob / op with Q4X_PREFETCH=1 (Q10's next-layer prefetch, bit-neutral, default off since Q10's
#        old-box measurement; y6 untimed pairs on a loaded Box A2: S1 +4.4 % / +17.7 % (noisy), SSD wait 18.9 -> 16.2 ms; Q8_0 -9 to -19 %, so IQ2_XS arms only)
# usage: gate.sh <cycle> <arm>...      stop: touch dumps/y6/gate/STOP
set -u
cyc=$1; shift
H=$(cd "$(dirname "$0")" && pwd)
G3=$H/../9070xt-2026-11-25-gate3
DU=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
BIN=${BIN:-$DU/y6/ntransformer-final}
BASE=${BASE:-$DU/y6/ntransformer-base}
D=/home/prodrifterdk/.hermes/workspaces/strata-data
O=${O:-$DU/y6/gate}; mkdir -p $O/copy   # g6: O overridable (its lab run writes to dumps/g6/lab/y6)
LOG=$O/sessions.jsonl
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PIQ=$D/prompts/prompts.json
HEAD=$D/mtp/mtp-q2_0.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
snap() {
  printf '{"t": %s, "bonsai27b": "%s", "vram_used": %s, "nvme2_sectors_read": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(systemctl --user is-active bonsai27b)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
copy=null; ram=null
pin() { local f=$O/copy/c$cyc-$1; [ -s $f ] || return 1; copy=$(cat $f)
  ram=$(python3 -I -c "import sys; print('%.2f' % min(9.87, float(sys.argv[1]) - 0.13))" $copy); }
ours() {   # ours <name> <bin> [VAR=value ...]
  local name=$1 bin=$2; shift 2
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y6g-$name 2400 \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=$ram Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    $bin -m $IQ --bench $PIQ --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y6g-$name.err $O/$name.err 2>/dev/null
  return $rc
}
strata() {   # strata <name> <cfg>; records the RAM copy it built
  rm -f $O/copy/$1
  bash $D/scripts/run_qwen.sh y6-$1 3600 $2 1 128 1 $PIQ > $O/$1.strata.out 2>&1
  local rc=$?
  copy=$(grep -o 'RAM copy built ([0-9.]* GiB)' $D/runs/y6-$1.engine.log 2>/dev/null | head -1 | grep -o '[0-9.]*' | head -1)
  [ -n "$copy" ] && echo $copy > $O/copy/$1 || copy=null
  return $rc
}
for arm in "$@"; do
  name=c$cyc-$arm
  [ -f $O/STOP ] && { echo "STOP"; exit 0; }
  until [ -f $FLAG ]; do sleep 60; done
  # Bonsai 27B (a permanent llama-server, up to 8.4 GB VRAM when awake) must be asleep; a session whose pre or
  # post snapshot shows it active is contaminated (score.py drops it and reports it)
  while systemctl --user is-active -q bonsai27b bonsai27b-proxy; do sleep 30; done
  bash $G3/memwait.sh 12 3.5
  pre=$(snap); copy=null; ram=null; rc=0
  case $arm in
    sa) strata $name mtp; rc=$? ;;
    sb) strata $name nomtp; rc=$? ;;
    ob)  if pin sb; then ours $name $BIN; rc=$?; else rc=7; fi ;;
    ob0) if pin sb; then ours $name $BASE; rc=$?; else rc=7; fi ;;
    op)  if pin sa; then ours $name $BIN Q4X_MTP_HEAD=$HEAD; rc=$?; else rc=7; fi ;;
    op0) if pin sa; then ours $name $BASE Q4X_MTP_HEAD=$HEAD; rc=$?; else rc=7; fi ;;
    obp) if pin sb; then ours $name $BIN Q4X_PREFETCH=1; rc=$?; else rc=7; fi ;;
    opp) if pin sa; then ours $name $BIN Q4X_MTP_HEAD=$HEAD Q4X_PREFETCH=1; rc=$?; else rc=7; fi ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  echo "{\"cycle\": $cyc, \"arm\": \"$arm\", \"name\": \"$name\", \"rc\": $rc, \"strata_copy_gib\": $copy, \"ours_ram_gb\": $ram, \"pre\": $pre, \"post\": $(snap)}" >> $LOG
  echo "$(date +%T) $name rc=$rc copy=$copy ram=$ram"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
exit 0
