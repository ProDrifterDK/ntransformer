#!/bin/bash
# g5: the three wave-5 lanes' timed A/Bs in one clean window, before the gates, through the lanes' own session
# scripts (each keeps its protocol and budgets), interleaved per cycle with the order reversed every cycle.
# Cycle 0 is discarded (warm-up), cycles 1-6 are measured. Every session waits for the clean-box flag.
#   x5 (docs/benchmarks/9070xt-2026-11-25-x5/run.sh, Q12 gate budgets, Q8_0 prompts P1chat76 + S1):
#     x5:on    x5f binary (c144ab4, 2d0f51973b4d4fba) IQ2_XS     x5:ob    d0616d2 (dfb06aa02777882d) IQ2_XS
#     x5:oc-n  x5f Q8_0     x5:oc-b  d0616d2 Q8_0     x5e:oc-n  x5e binary (617b72b, before c144ab4) Q8_0
#     x5m:oc-n the merged binary Q8_0 (same protocol)
#   y5 (docs/benchmarks/9070xt-2026-11-25-y5/sess.sh = t1.sh's arms, Strata's budgets, IQ2_XS S1/S2/P512):
#     y5:q11   Q11's binary (ca1eb4f, 14032151252767fa)     y5:g5   the merged binary (y5's "y5" arm on the merged tree)
#     t1's d06 arm is x5:ob (same binary, budgets and prompts); t1's y5op and sa arms are the gate's op and sa (same
#     window, the planner row of section 10).
#     t2 (cycles 1-4): t2:q11s Q11's binary at Q4X_PREFILL_CPU_SHARE=0, t2:g5o the merged binary with
#     Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0 (identical bits: accept.sh A6)
#   z5 (docs/benchmarks/parity/2026-11-25-z5/scripts/bench.sh, P76 + P512, 16 tokens, warm-up + 2 passes):
#     z5:q8-new / z5:iq2-new  z5's binary (d7be235, aff53fb2461de20c)    z5:q8-base / z5:iq2-base  d0616d2
# usage: lab.sh <cycle>...      stop: touch dumps/g5/STOP (checked before each session)
set -u
H=$(cd "$(dirname "$0")" && pwd)
B=$(cd "$H/.." && pwd)
FLAG=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/CLEAN_BOX
DU=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
G=$DU/g5; L=$G/lab; mkdir -p $L/x5 $L/x5e $L/x5m
MERGED=$G/ntransformer-g5
X5F=$DU/x5/ntransformer-x5f; X5E=$DU/x5/ntransformer-x5e; D06=$DU/q12/ntransformer-gate2; Q11=$DU/y5/bin/ntransformer-q11
Z5=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w5-20261125/z5/attempts/attempt-0001/outputs/bin/n
ZP=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/kl8/attempts/attempt-0001/outputs/scripts/p76-p512.json
snap() {
  printf '{"t": %s, "vram_used": %s, "nvme2_sectors_read": %s, "loadavg": "%s", "mem_available_kb": %s}' \
    "$(date +%s.%N)" "$(cat /sys/class/drm/card1/device/mem_info_vram_used)" "$(awk '$3=="nvme2n1"{print $6}' /proc/diskstats)" \
    "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
}
run() {   # run <cycle> <lane:arm>
  local c=$1 la=$2 rc
  local lane=${la%%:*} arm=${la#*:}
  [ -f $G/STOP ] && { echo "STOP"; exit 0; }
  until [ -f $FLAG ]; do sleep 60; done
  bash $H/memwait.sh 12 3.5   # no session under a heavy foreign GPU/RAM user (memwait.sh)
  local pre=$(snap)
  case $lane in
    x5)  O=$L/x5 LOG=$L/x5/sessions.jsonl NEW=$X5F bash $B/9070xt-2026-11-25-x5/run.sh $c $arm; rc=$? ;;
    x5e) O=$L/x5e LOG=$L/x5e/sessions.jsonl NEW=$X5E bash $B/9070xt-2026-11-25-x5/run.sh $c $arm; rc=$? ;;
    x5m) O=$L/x5m LOG=$L/x5m/sessions.jsonl NEW=$MERGED bash $B/9070xt-2026-11-25-x5/run.sh $c $arm; rc=$? ;;
    y5)  case $arm in q11) b=$Q11 ;; g5) b=$MERGED ;; esac
         bash $B/9070xt-2026-11-25-y5/sess.sh g5lab-c$c-$arm iq $b; rc=$? ;;
    t2)  case $arm in
           q11s) bash $B/9070xt-2026-11-25-y5/sess.sh g5lab-t2-c$c-$arm iq $Q11 Q4X_PREFILL_CPU_SHARE=0; rc=$? ;;
           g5o) bash $B/9070xt-2026-11-25-y5/sess.sh g5lab-t2-c$c-$arm iq $MERGED Q4X_PREFILL_MOE=f16 Q4X_PREFILL_PREDICT=0 Q4X_PREFILL_Q8=0; rc=$? ;;
         esac ;;
    z5)  case $arm in *-new) b=$Z5 ;; *-base) b=$D06 ;; esac
         bash $B/parity/2026-11-25-z5/scripts/bench.sh g5lab-c$c-$arm ${arm%%-*} $ZP $b > $L/z5-c$c-$arm.out 2>&1; rc=$? ;;
  esac
  echo "{\"cycle\": $c, \"lane\": \"$lane\", \"arm\": \"$arm\", \"rc\": $rc, \"flag\": \"$(cat $FLAG 2>/dev/null | head -c 200 | tr -d '\"\\\n')\", \"pre\": $pre, \"post\": $(snap)}" >> $L/lab.jsonl
  echo "$(date +%T) c$c $la rc=$rc"
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  return 0
}
A=(x5:on x5:oc-b y5:q11 z5:q8-new x5:ob x5m:oc-n y5:g5 z5:q8-base x5e:oc-n z5:iq2-new x5:oc-n z5:iq2-base)
for c in "$@"; do
  arms=("${A[@]}")
  if [ $((c % 2)) = 1 ]; then arms=(); for ((i=${#A[@]}-1; i>=0; i--)); do arms+=("${A[$i]}"); done; fi
  if [ $c -ge 1 ] && [ $c -le 4 ]; then
    if [ $((c % 2)) = 1 ]; then arms+=(t2:q11s t2:g5o); else arms+=(t2:g5o t2:q11s); fi
  fi
  echo "$(date +%T) lab cycle $c: ${arms[*]}"
  for a in "${arms[@]}"; do run $c $a || exit $?; done
done
exit 0
