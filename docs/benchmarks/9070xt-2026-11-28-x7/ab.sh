#!/bin/bash
# Lane x7 timed A/B (acceptance; x6's ab.sh with x7 paths): IQ2_XS P512 prompt tok/s of this lane's binary vs Strata
# (b) and (a), and vs the gated binary (2e21ae50, d46fb77) on every other row, in g5's protocol (docs/benchmarks/9070xt-2026-11-27-gate5/gate.sh):
# one session = one fresh engine process, warm-up pass + one measured pass, 128 tokens, greedy, EOS off, ctx 4096;
# equal-RAM rule per session (ours at Q4X_RAM_GB = min(9.87, partner Strata copy - 0.13)), so the partner Strata
# session runs first in every pair; the pairs' order is reversed every cycle; every session waits for CLEAN_BOX
# (polled every 60 s), memwait.sh (MemAvailable >= 12 GiB, device VRAM in use <= 3.5 GB) and Bonsai 27B asleep
# (127.0.0.1:18120/health not answering); bonsai_after is recorded and abscore.py drops sessions it overlapped.
# usage: ab.sh <cycle> [arm...]   (default arms: the cycle's full order below)
# arms: sb / sa / sc       Strata (b) IQ2_XS no MTP, (a) IQ2_XS MTP, (c) Q8_0 (run_qwen.sh, baseline config)
#       obn / obb          ours IQ2_XS plain: NEW binary + NEWENV / BASE binary (gated 2e21ae50)     <- sb's copy
#       oan / oab          ours IQ2_XS MTP depth 3 (Strata's --spec 4), new / base             <- sa's copy
#       ocn / ocb          ours Q8_0 plain (P1chat76 + S1), new / base                         <- sc's copy
# Budgets (ours, the gate's): Q4X_VRAM_GB=9.95, Q4X_DEVICE_MAX_GB 14.34 (IQ2_XS) / 14.20 (Q8_0), Strata's profile,
# Q4X_PROFILE_OUT=none, STAGE_MEM=16G, normal I/O priority. Strata: --vram-reserve-mib 3072 --resident-budget-gib 10.
# Scoring: abscore.py (cycle 0 discarded; medians over cycles 1..N).
set -u
cyc=$1; shift
X=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x7
O=${O:-$X/ab}; mkdir -p $O/copy
LOG=${LOG:-$O/sessions.jsonl}
NEW=${NEW:-$X/ntransformer-x7}
BASE=${BASE:-$X/ntransformer-base}
NEWENV=${NEWENV:-}
D=/home/prodrifterdk/.hermes/workspaces/strata-data
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-27-gate5
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
PIQ=$D/prompts/prompts.json
PQ8=$O/q8set.json
HEAD=$D/mtp/mtp-q2_0.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
[ -f $PQ8 ] || python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump([p for p in d if p['name'] in ('P1chat76','S1')], open(sys.argv[2],'w'))" \
  /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/q8set.json $PQ8 || exit 2
snap() {
  local hw t
  for hw in /sys/class/hwmon/hwmon*; do [ "$(cat $hw/name)" = nvme ] && readlink -f $hw/device | grep -q nvme2 && t=$(cat $hw/temp1_input); done
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "nvme2_temp_mc": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "${t:-null}" "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
# g6: read the units' state instead of probing 127.0.0.1:18120/health: that port is bonsai27b.socket, so a probe
# starts the server, and while it loads the 3 s probe times out (000 = read as asleep). 000 = both units inactive.
bonsai() { systemctl --user is-active -q bonsai27b bonsai27b-proxy && echo active || echo 000; }
copy=null; ram=null
pin() {   # pin <partner strata arm>: copy (Strata's GiB) and ram (our Q4X_RAM_GB) of this cycle
  local f=$O/copy/c$cyc-$1
  [ -s $f ] || return 1
  copy=$(cat $f)
  ram=$(python3 -I -c "import sys; print('%.2f' % min(9.87, float(sys.argv[1]) - 0.13))" $copy)
}
ours() {   # ours <name> <bin> <model> <prompts> [VAR=value ...]
  local name=$1 bin=$2 m=$3 p=$4 dm=14.34; shift 4
  [ $m = $Q8 ] && dm=14.20
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x7ab-$name 2400 \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$dm Q4X_RAM_GB=$ram Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    $bin -m $m --bench $p --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x7ab-$name.err $O/$name.err 2>/dev/null
  return $rc
}
strata() {   # strata <name> <cfg> <prompts>; records the RAM copy it built
  rm -f $O/copy/$1
  bash $D/scripts/run_qwen.sh x7ab-$1 3600 $2 1 128 1 $3 > $O/$1.strata.out 2>&1
  local rc=$?
  copy=$(grep -o 'RAM copy built ([0-9.]* GiB)' $D/runs/x7ab-$1.engine.log 2>/dev/null | head -1 | grep -o '[0-9.]*' | head -1)
  [ -n "$copy" ] && echo $copy > $O/copy/$1 || copy=null
  return $rc
}
if [ $# = 0 ]; then
  if [ $((cyc % 2)) = 0 ]; then set -- sb obn obb sa oan oab sc ocn ocb
  else set -- sc ocb ocn sa oab oan sb obb obn; fi
fi
H="Q4X_MTP_HEAD=$HEAD"
for arm in "$@"; do
  name=c$cyc-$arm
  [ -f $O/STOP ] && { echo "STOP"; exit 0; }
  until [ -f $FLAG ]; do sleep 60; done
  bash $G/memwait.sh 12 3.5
  until [ "$(bonsai)" = 000 ]; do sleep 15; done   # Bonsai 27B asleep (it takes up to ~8.4 GB VRAM awake)
  pre=$(snap)
  copy=null; ram=null; rc=0
  case $arm in
    sb) strata $name nomtp $PIQ; rc=$? ;;
    sa) strata $name mtp $PIQ; rc=$? ;;
    sc) strata $name q8nomtp $PQ8; rc=$? ;;
    obn) if pin sb; then ours $name $NEW $IQ $PIQ $NEWENV; rc=$?; else rc=7; fi ;;
    obb) if pin sb; then ours $name $BASE $IQ $PIQ; rc=$?; else rc=7; fi ;;
    oan) if pin sa; then ours $name $NEW $IQ $PIQ $H Q4X_MTP_DEPTH=3 $NEWENV; rc=$?; else rc=7; fi ;;
    oab) if pin sa; then ours $name $BASE $IQ $PIQ $H Q4X_MTP_DEPTH=3; rc=$?; else rc=7; fi ;;
    ocn) if pin sc; then ours $name $NEW $Q8 $PQ8 $NEWENV; rc=$?; else rc=7; fi ;;
    ocb) if pin sc; then ours $name $BASE $Q8 $PQ8; rc=$?; else rc=7; fi ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  echo "{\"cycle\": $cyc, \"arm\": \"$arm\", \"name\": \"$name\", \"rc\": $rc, \"strata_copy_gib\": $copy, \"ours_ram_gb\": $ram, \"newenv\": \"$NEWENV\", \"bonsai_after\": \"$(bonsai)\", \"pre\": $pre, \"post\": $(snap)}" >> $LOG
  echo "$(date +%T) $name rc=$rc copy=$copy ram=$ram"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
exit 0
