#!/bin/bash
# Q12: DESIGN-v2b section 10 speed gates on Box A2, Q11's harness (docs/benchmarks/9070xt-2026-11-24-box-a2) with
# names q12-* and outputs in dumps/q12; BIN defaults to the frozen copy dumps/q12/ntransformer-gate2.
# One session = one fresh engine process: a warm-up pass
# over the prompts (discarded) and one measured pass, 128 generated tokens, greedy, EOS off, ctx 4096.
# usage: gate.sh <cycle> <arm>...      (arms run in the order given; gate-cycles.sh flips the order per cycle)
# Strata arms (strata-data/scripts/run_qwen.sh, the baseline's configuration, unchanged):
#   sa  (a) IQ2_XS + MTP        sb  (b) IQ2_XS, no MTP       sc  (c) Q8_0, no MTP (P1 + S1/S2/P512)
# our arms (exact default unless named; Strata's budgets, see below):
#   ob  IQ2_XS plain            op  IQ2_XS, head given, the planner's MTP choice (depth unset)
#   oa  IQ2_XS MTP depth 3 (Strata's --spec 4), min-p 0.5     oh  IQ2_XS plain, Q4X_HC_Q8=1 (labelled, approximate)
#   oc  Q8_0 plain              od  Q8_0 MTP depth 3 (determinism only)
#   split arms: ob-hybrid ob-cpu oc-hybrid oc-cpu (Q4X_MISS_SPLIT=hybrid|cpu)
# Budgets (ours): VRAM tier <= 9.27 GiB (Q4X_VRAM_GB=9.95), device total incl. the desktop <= 14.5 GB
# (Q4X_DEVICE_MAX_GB=$DEVMAX, 14.34 as in q7d; Q8_0 $Q8DEVMAX = 14.20: in the warm-up cycle the desktop grew by
# 0.16 GB during the Q8_0 session and the total peaked at 14.60 GB with 14.34), pinned total <= 10 GiB (Q4X_RAM_GB=$RAMGB, 9.87 = the 10 GiB
# arena minus the staging), Q8_0 at Strata's own RAM copy if its memory guard cuts it ($Q8RAMGB), STAGE_MEM=16G,
# Strata's expert profile on both files, no learned profile written, normal I/O priority.
# Strata: --vram-reserve-mib 3072 --resident-budget-gib 10 (RESULTS.md), STAGE_MEM=16G.
# Each session logs before/after: sysfs VRAM used (card1), nvme2n1 (the PC801) sectors read, its temperature,
# load average, MemAvailable -> $LOG.
set -u
cyc=$1; shift
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
BIN=${BIN:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/ntransformer-gate2}
D=/home/prodrifterdk/.hermes/workspaces/strata-data
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12; mkdir -p $O
LOG=${LOG:-$O/sessions.jsonl}
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
PIQ=$D/prompts/prompts.json
PQ8=${PQ8:-$O/q8set.json}   # P1chat76 + S1 + S2 + P512 (gate-cycles.sh writes it)
HEAD=$D/mtp/mtp-q2_0.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
DEVMAX=${DEVMAX:-14.34}; Q8DEVMAX=${Q8DEVMAX:-14.20}; RAMGB=${RAMGB:-9.87}; Q8RAMGB=${Q8RAMGB:-$RAMGB}
snap() {   # one JSON object: the box state now
  local hw t
  for hw in /sys/class/hwmon/hwmon*; do [ "$(cat $hw/name)" = nvme ] && readlink -f $hw/device | grep -q nvme2 && t=$(cat $hw/temp1_input); done
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "nvme2_temp_mc": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "${t:-null}" "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
ours() {   # ours <name> <model> <prompts> [VAR=value ...]
  local name=$1 m=$2 p=$3 dm=$DEVMAX; shift 3
  [ $m = $Q8 ] && dm=$Q8DEVMAX
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q12-$name 2400 \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$dm Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    $BIN -m $m --bench $p --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q12-$name.err $O/$name.err 2>/dev/null
  return $rc
}
strata() {   # strata <name> <cfg> <prompts>
  bash $D/scripts/run_qwen.sh q12-$1 3600 $2 1 128 1 $3 ${STRATA_EXTRA:-} > $O/$1.strata.out 2>&1   # extra engine args (secondary only)
}
H="Q4X_MTP_HEAD=$HEAD"
for arm in "$@"; do
  name=c$cyc-$arm
  pre=$(snap)
  case $arm in
    sa) strata $name mtp $PIQ ;;
    sb) strata $name nomtp $PIQ ;;
    sc) strata $name q8nomtp $PQ8 ;;
    ob) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB ;;
    op) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB $H ;;
    oa) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB $H Q4X_MTP_DEPTH=3 ;;
    oh) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB Q4X_HC_Q8=1 ;;
    oc) ours $name $Q8 $PQ8 Q4X_RAM_GB=$Q8RAMGB ;;
    od) ours $name $Q8 $PQ8 Q4X_RAM_GB=$Q8RAMGB $H Q4X_MTP_DEPTH=3 ;;
    ob-hybrid|ob-cpu) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB Q4X_MISS_SPLIT=${arm#ob-} ;;
    oc-hybrid|oc-cpu) ours $name $Q8 $PQ8 Q4X_RAM_GB=$Q8RAMGB Q4X_MISS_SPLIT=${arm#oc-} ;;
    # supplementary determinism: a VRAM tier fixed by the budget (plan tier below the live device cap, so the
    # desktop's few MB of drift do not move it): Q4X_VRAM_GB=$FIXVRAM (8.5)
    ob-fix) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB Q4X_VRAM_GB=${FIXVRAM:-8.5} ;;
    oa-fix) ours $name $IQ $PIQ Q4X_RAM_GB=$RAMGB Q4X_VRAM_GB=${FIXVRAM:-8.5} $H Q4X_MTP_DEPTH=3 ;;
    best-ours) ours $name $IQ $PIQ Q4X_RAM_GB=${BEST_RAMGB:-$RAMGB} $H Q4X_MTP_DEPTH=3 Q4X_HC_Q8=1 ${BEST_EXTRA:-} ;;
    best-strata) strata $name mtp $PIQ ;;   # with STRATA_EXTRA from post.sh
    *) echo "unknown arm $arm"; continue ;;
  esac
  rc=$?
  echo "{\"cycle\": $cyc, \"arm\": \"$arm\", \"name\": \"$name\", \"rc\": $rc, \"pre\": $pre, \"post\": $(snap)}" >> $LOG
  echo "$(date +%T) $name rc=$rc"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
exit 0
