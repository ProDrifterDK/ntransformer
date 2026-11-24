#!/bin/bash
# q10 correctness runs (from q9/wp2/fx2 correct.sh): S1, 32 generated tokens, ionice idle, logits of
# every position, sha256. Q4X_VRAM_GB=8 Q4X_RAM_GB=5 keeps an SSD tier, so prefetch and chunking run.
#   q8-gpu-act      Q8_0 parity mode, default (prefetch off, whole-matrix reads): 12429824f2e34af5
#   q8-gpu-act-pf   the same with Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0: must equal q8-gpu-act (I7)
#   iq2-gpu-act     IQ2_XS parity mode: 6016aeec93501ea8;  iq2-gpu-act-pf: must equal it
#   iq2-hyb / iq2-hyb-pf   hybrid split (CPU lane), prefetch + chunking off / on: must be equal (I7 rule 1:
#                   the lane of a miss does not depend on RAM-vs-SSD, which prefetch changes)
# Each -pf run's stats line must report prediction precision > 3 x n_used / n_expert (prefetch_check.py).
# usage: correct.sh <binary> <tag> [runs...]
set -u
bin=$1; tag=$2; shift 2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/q10; mkdir -p $O
P=$D/sset-prompts/s1.ids
ids=$(tr -d '[] \n' < $P)
runs=${*:-"q8-gpu-act q8-gpu-act-pf iq2-gpu-act iq2-gpu-act-pf iq2-hyb iq2-hyb-pf"}
C="Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_PROFILE=none Q4X_PROFILE_OUT=none"
PF="Q4X_PREFETCH=1 Q4X_READ_CHUNK_KB=0"
for r in $runs; do
  case $r in
    q8-gpu-act)     m=q8;  E="$C Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1" ;;
    q8-gpu-act-pf)  m=q8;  E="$C Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1 $PF" ;;
    iq2-gpu-act)    m=iq2; E="$C Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1" ;;
    iq2-gpu-act-pf) m=iq2; E="$C Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1 $PF" ;;
    iq2-hyb)        m=iq2; E="$C Q4X_MISS_SPLIT=hybrid" ;;
    iq2-hyb-pf)     m=iq2; E="$C Q4X_MISS_SPLIT=hybrid $PF" ;;
    *) echo "unknown run $r"; continue ;;
  esac
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
  n=$tag-$r
  echo "$n start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q10-$n 600 \
      /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_STEP_LOG=$O/$n.steps.tsv $E \
      $bin -m $M --token-ids "$ids" -n 32 -t 0 -v --dump-logits $O/$n.logits.f32
  rc=$?
  echo "rc=$rc $r end $(date +%T)"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q10-$n.err $O/$n.err 2>/dev/null
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q10-$n.out $O/$n.out 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
for r in $runs; do
  f=$O/$tag-$r.logits.f32
  [ -f $f ] || { echo "$r missing"; continue; }
  echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'non-finite logits: [0-9]* over [0-9]*' $O/$tag-$r.err) $(grep -o 'prefetch: [^|]*' $O/$tag-$r.err | tail -1)"
done
