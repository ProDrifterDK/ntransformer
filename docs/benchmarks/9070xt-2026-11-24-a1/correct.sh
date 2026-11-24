#!/bin/bash
# a1 correctness runs (q10's correct.sh shape): S1, 32 generated tokens, ionice idle, logits of every
# position, sha256. Q4X_VRAM_GB=8 Q4X_RAM_GB=5 keeps an SSD tier (so tail skip has misses to drop).
#   q8-act           Q8_0 parity mode, exact: 12429824f2e34af5 (unchanged engine)
#   q8-act-hcq8      the same with Q4X_HC_Q8=1: must equal q8-act (the file's hc projections are Q8_0)
#   iq2-act          IQ2_XS parity mode, exact: 6016aeec93501ea8
#   iq2              IQ2_XS default mode, exact, with the routing trace (check_trace.py exact)
#   iq2-tail7 / -b   Q4X_ROUTE_TAIL_SKIP=7, with / without the trace: equal to each other (repeatable),
#                    different from iq2; the trace passes check_trace.py tail 7
#   iq2-prior / -b   Q4X_ROUTE_PRIOR=1.5, the same; check_trace.py prior (weights renormalised)
#   iq2-prior100     Q4X_ROUTE_PRIOR=100: almost every routed entry is a VRAM hit (check_trace.py prior 0.97)
#   iq2-hcq8 / -b    Q4X_HC_Q8=1: equal to each other, different from iq2; 192 projections quantized
# usage: correct.sh <binary> <tag> [runs...]
set -u
bin=$1; tag=$2; shift 2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/a1; mkdir -p $O
P=$D/sset-prompts/s1.ids
ids=$(tr -d '[] \n' < $P)
runs=${*:-"q8-act q8-act-hcq8 iq2-act iq2 iq2-tail7 iq2-tail7-b iq2-prior iq2-prior-b iq2-prior100 iq2-hcq8 iq2-hcq8-b"}
C="Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_PROFILE=none Q4X_PROFILE_OUT=none Q4X_MISS_SPLIT=gpu"
for r in $runs; do
  T=""
  case $r in
    q8-act)        m=q8;  E="Q4X_ACT_Q8=1" ;;
    q8-act-hcq8)   m=q8;  E="Q4X_ACT_Q8=1 Q4X_HC_Q8=1" ;;
    iq2-act)       m=iq2; E="Q4X_ACT_Q8=1" ;;
    iq2)           m=iq2; E=""; T=1 ;;
    iq2-tail7)     m=iq2; E="Q4X_ROUTE_TAIL_SKIP=7"; T=1 ;;
    iq2-tail7-b)   m=iq2; E="Q4X_ROUTE_TAIL_SKIP=7" ;;
    iq2-prior)     m=iq2; E="Q4X_ROUTE_PRIOR=1.5"; T=1 ;;
    iq2-prior-b)   m=iq2; E="Q4X_ROUTE_PRIOR=1.5" ;;
    iq2-prior100)  m=iq2; E="Q4X_ROUTE_PRIOR=100"; T=1 ;;
    iq2-hcq8)      m=iq2; E="Q4X_HC_Q8=1" ;;
    iq2-hcq8-b)    m=iq2; E="Q4X_HC_Q8=1" ;;
    *) echo "unknown run $r"; continue ;;
  esac
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
  n=$tag-$r
  TR=""; [ -n "$T" ] && TR="Q4X_TRACE=$O/$n.trace.tsv"
  echo "$n start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh a1-$n 600 \
      /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 $C $E $TR \
      $bin -m $M --token-ids "$ids" -n 32 -t 0 -v --dump-logits $O/$n.logits.f32
  rc=$?
  echo "rc=$rc $r end $(date +%T)"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$n.err $O/$n.err 2>/dev/null
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$n.out $O/$n.out 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
for r in $runs; do
  f=$O/$tag-$r.logits.f32
  [ -f $f ] || { echo "$r missing"; continue; }
  echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'approximate: [^|]*' $O/$tag-$r.err | tail -1)"
done
