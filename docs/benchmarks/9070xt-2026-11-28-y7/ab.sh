#!/bin/bash
# y7 timed A/B (Phase 3B wave 7): gate 5's gate.sh (docs/benchmarks/9070xt-2026-11-27-gate5) with names y7-ab-*, outputs
# in dumps/y7/ab, and three arms of the y7 binary (BIN_Y, default dumps/y7/ntransformer-y7) beside the gated one
# (BIN, dumps/g7/ntransformer-g7, d46fb77):
#   yb  IQ2_XS plain (the y7 default: next-layer prefetch on, cap 2)      partner sb, like ob
#   ya  IQ2_XS MTP depth 3 (prefetch off by the planner rule)            partner sa, like oa
#   yc  Q8_0 plain (prefetch off: experts > 3 MB)                        partner sc, like oc
# Everything else (equal-RAM pin per session from the partner Strata copy, Strata first in each pair, Bonsai guard,
# memwait, CLEAN_BOX re-check before each session) is gate 5's. Gate 5's text follows.
# g7 (gate 5): g6's gate.sh (docs/benchmarks/9070xt-2026-11-26-gate4/gate.sh) with only names and paths changed:
# stage and Strata run names g7-*, outputs in dumps/g7, BIN dumps/g7/ntransformer-g7 (the same 2e21ae50 binary).
# Every other line is g6's. g6's text follows.
# g6 (Phase 3B wave 6 gates): g5's gate.sh (docs/benchmarks/9070xt-2026-11-25-gate3/gate.sh) unchanged in protocol,
# names g6-*, outputs in dumps/g6, BIN = the frozen merged binary dumps/g6/ntransformer-g6, plus one guard:
# bonsai27b (a socket-activated llama-server on Vulkan0, up to ~8.4 GB VRAM awake, idle stop 120 s) must be inactive
# before every session (unit state only: probing its port would start it), and its state before / after goes into
# the session record ("bonsai": "<pre>/<post>"); a session it overlapped is excluded at scoring (reported).
# g5's text: the section-10 equal-RAM rule applied per session (rv4's third major):
#   "If Strata's memory guard cuts its copy, ours is run at the same value."
# Every Strata session's RAM copy is read from its engine log ("RAM copy built (X GiB)") and kept in
# $O/copy/c<cycle>-<arm>. Each of our sessions is pinned to the copy of its partner Strata session in the same cycle:
#   ob, oh <- sb (b)      oa, op <- sa (a)      oc <- sc (c)
# at Q4X_RAM_GB = min(9.87, copy - 0.13): 9.87 is Q12's value for Strata's full 10.00 GiB copy (ours then pins 9.94 GiB
# in total: the arena plus ~0.07 GiB of staging), so ours' total pinned RAM never exceeds Strata's copy. The partner
# Strata session therefore runs before ours in every pair (gate-cycles.sh). Both values go into the session record
# (strata_copy_gib, ours_ram_gb; ours' pinned_gib is in its bench JSON). A missing partner copy fails the session
# (rc 7, reported) instead of running ours at a guessed value.
# One session = one fresh engine process: a warm-up pass over the prompts (discarded) and one measured pass,
# 128 generated tokens, greedy, EOS off, ctx 4096.
# usage: gate.sh <cycle> <arm>...      (arms run in the order given)
# Strata arms (strata-data/scripts/run_qwen.sh, the baseline's configuration, unchanged):
#   sa  (a) IQ2_XS + MTP        sb  (b) IQ2_XS, no MTP       sc  (c) Q8_0, no MTP (P1 + S1/S2/P512)
# our arms (exact default unless named; Strata's budgets):
#   ob  IQ2_XS plain            op  IQ2_XS, head given, the planner's MTP choice (depth unset)
#   oa  IQ2_XS MTP depth 3 (Strata's --spec 4)      oh  IQ2_XS plain, Q4X_HC_Q8=1 (labelled, approximate)
#   oc  Q8_0 plain              split arms: ob-hybrid ob-cpu oc-hybrid oc-cpu (Q4X_MISS_SPLIT=hybrid|cpu)
#   best-ours / best-strata: post.sh's secondary table
# Budgets (ours): VRAM tier <= 9.27 GiB (Q4X_VRAM_GB=9.95), device total incl. the desktop <= 14.5 GB
# (Q4X_DEVICE_MAX_GB 14.34 IQ2_XS / 14.20 Q8_0, as Q12), pinned RAM by the rule above, STAGE_MEM=16G,
# Strata's expert profile on both files, no learned profile written, normal I/O priority.
# Strata: --vram-reserve-mib 3072 --resident-budget-gib 10 (RESULTS.md), STAGE_MEM=16G.
# Non-gating arms without a partner (split, best) take RAMGB_FIXED_<file> from the environment (post.sh sets the
# median of the gate's Strata copies per file).
set -u
cyc=$1; shift
BIN=${BIN:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g7/ntransformer-g7}
BIN_Y=${BIN_Y:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ntransformer-y7}
D=/home/prodrifterdk/.hermes/workspaces/strata-data
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7/ab; mkdir -p $O/copy
LOG=${LOG:-$O/sessions.jsonl}
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
PIQ=$D/prompts/prompts.json
PQ8=${PQ8:-$O/q8set.json}   # P1chat76 + S1 + S2 + P512 (gate-cycles.sh writes it)
HEAD=$D/mtp/mtp-q2_0.gguf
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
DEVMAX=${DEVMAX:-14.34}; Q8DEVMAX=${Q8DEVMAX:-14.20}
snap() {   # one JSON object: the box state now
  local hw t
  for hw in /sys/class/hwmon/hwmon*; do [ "$(cat $hw/name)" = nvme ] && readlink -f $hw/device | grep -q nvme2 && t=$(cat $hw/temp1_input); done
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "nvme2_temp_mc": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "${t:-null}" "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
copy=null; ram=null
pin() {   # pin <partner strata arm> | pin fixed <file>: sets copy (Strata's GiB) and ram (our Q4X_RAM_GB)
  if [ $1 = fixed ]; then
    local v; [ $2 = q8 ] && v=${RAMGB_FIXED_q8:-} || v=${RAMGB_FIXED_iq2:-}
    [ -n "$v" ] || return 1
    copy=null; ram=$v; return 0
  fi
  local f=$O/copy/c$cyc-$1
  [ -s $f ] || return 1
  copy=$(cat $f)
  ram=$(python3 -I -c "import sys; print('%.2f' % min(9.87, float(sys.argv[1]) - 0.13))" $copy)
}
ours() {   # ours <name> <model> <prompts> [VAR=value ...]
  local name=$1 m=$2 p=$3 dm=$DEVMAX; shift 3
  [ $m = $Q8 ] && dm=$Q8DEVMAX
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y7-ab-$name 2400 \
    /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=$dm Q4X_RAM_GB=$ram Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none "$@" \
    ${OBIN:-$BIN} -m $m --bench $p --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y7-ab-$name.err $O/$name.err 2>/dev/null
  return $rc
}
strata() {   # strata <name> <cfg> <prompts>; records the RAM copy it built
  rm -f $O/copy/$1
  bash $D/scripts/run_qwen.sh y7-ab-$1 3600 $2 1 128 1 $3 ${STRATA_EXTRA:-} > $O/$1.strata.out 2>&1   # extra engine args (secondary only)
  local rc=$?
  copy=$(grep -o 'RAM copy built ([0-9.]* GiB)' $D/runs/y7-ab-$1.engine.log 2>/dev/null | head -1 | grep -o '[0-9.]*' | head -1)
  [ -n "$copy" ] && echo $copy > $O/copy/$1 || copy=null
  return $rc
}
H="Q4X_MTP_HEAD=$HEAD"
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
for arm in "$@"; do
  name=c$cyc-$arm
  [ -f $O/STOP ] && { echo "STOP"; exit 0; }
  until [ -f $FLAG ]; do sleep 60; done   # timed sessions only in the clean window (polled every 60 s)
  while systemctl --user is-active -q bonsai27b bonsai27b-proxy; do sleep 30; done   # g6: Bonsai asleep
  bash $(dirname "$0")/memwait.sh 12 3.5   # and never under a heavy foreign GPU/RAM user (memwait.sh)
  bpre=$(systemctl --user is-active bonsai27b)
  pre=$(snap)
  copy=null; ram=null; rc=0
  case $arm in
    sa) strata $name mtp $PIQ; rc=$? ;;
    sb) strata $name nomtp $PIQ; rc=$? ;;
    sc) strata $name q8nomtp $PQ8; rc=$? ;;
    ob) if pin sb; then ours $name $IQ $PIQ; rc=$?; else rc=7; fi ;;
    op) if pin sa; then ours $name $IQ $PIQ $H; rc=$?; else rc=7; fi ;;
    oa) if pin sa; then ours $name $IQ $PIQ $H Q4X_MTP_DEPTH=3; rc=$?; else rc=7; fi ;;
    oh) if pin sb; then ours $name $IQ $PIQ Q4X_HC_Q8=1; rc=$?; else rc=7; fi ;;
    oc) if pin sc; then ours $name $Q8 $PQ8; rc=$?; else rc=7; fi ;;
    yb) if pin sb; then OBIN=$BIN_Y ours $name $IQ $PIQ; rc=$?; else rc=7; fi ;;
    ya) if pin sa; then OBIN=$BIN_Y ours $name $IQ $PIQ $H Q4X_MTP_DEPTH=3; rc=$?; else rc=7; fi ;;
    yc) if pin sc; then OBIN=$BIN_Y ours $name $Q8 $PQ8; rc=$?; else rc=7; fi ;;
    ob-hybrid|ob-cpu) if pin fixed iq2; then ours $name $IQ $PIQ Q4X_MISS_SPLIT=${arm#ob-}; rc=$?; else rc=7; fi ;;
    oc-hybrid|oc-cpu) if pin fixed q8; then ours $name $Q8 $PQ8 Q4X_MISS_SPLIT=${arm#oc-}; rc=$?; else rc=7; fi ;;
    best-ours) ram=${BEST_RAMGB:-9.87}; ours $name $IQ $PIQ $H Q4X_MTP_DEPTH=3 Q4X_HC_Q8=1 ${BEST_EXTRA:-}; rc=$? ;;
    best-strata) strata $name mtp $PIQ; rc=$? ;;   # with STRATA_EXTRA from post.sh
    *) echo "unknown arm $arm"; continue ;;
  esac
  # rc 7: no partner Strata copy in this cycle (ours not run)
  echo "{\"cycle\": $cyc, \"arm\": \"$arm\", \"name\": \"$name\", \"rc\": $rc, \"strata_copy_gib\": $copy, \"ours_ram_gb\": $ram, \"bonsai\": \"$bpre/$(systemctl --user is-active bonsai27b)\", \"pre\": $pre, \"post\": $(snap)}" >> $LOG
  echo "$(date +%T) $name rc=$rc copy=$copy ram=$ram"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
exit 0
