#!/bin/bash
# q7c E2E (q7b/e2e.sh shape): S1, 32 generated tokens, ionice idle, logits of every committed
# position, sha256. With the MTP head (forced on: the planner keeps MTP off in R2), greedy decode
# runs through draft windows; single-lane gpu split, so its logits file must equal plain greedy's
# byte for byte (DESIGN-v2b 5, decision 4).
#   q8-act / iq2-act / iq2          plain:  12429824f2e34af5 / 6016aeec93501ea8 / 53cb28b3d00dbe34
#   *-mtp                           MTP drafts, depth 3, min-p 0.5:  the same sha each
#   *-mtp-wrong                     + Q4X_MTP_TEST=wrong (one forced-wrong draft per window): same sha
# usage: e2e.sh <binary> <tag> [runs...]
set -u
bin=$1; tag=$2; shift 2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/q7c; mkdir -p $O
P=$D/sset-prompts/s1.ids
ids=$(tr -d '[] \n' < $P)
H=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
runs=${*:-"iq2-act iq2-act-mtp iq2-act-mtp-wrong iq2 iq2-mtp iq2-mtp-wrong q8-act q8-act-mtp"}
C="Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_PROFILE=none Q4X_PROFILE_OUT=none Q4X_MISS_SPLIT=gpu"
MT="Q4X_MTP_HEAD=$H Q4X_MTP_DEPTH=3"
for r in $runs; do
  case $r in
    q8-act)             m=q8;  E="Q4X_ACT_Q8=1" ;;
    q8-act-mtp)         m=q8;  E="Q4X_ACT_Q8=1 $MT" ;;
    iq2-act)            m=iq2; E="Q4X_ACT_Q8=1" ;;
    iq2-act-mtp)        m=iq2; E="Q4X_ACT_Q8=1 $MT" ;;
    iq2-act-mtp-wrong)  m=iq2; E="Q4X_ACT_Q8=1 $MT Q4X_MTP_TEST=wrong" ;;
    iq2)                m=iq2; E="" ;;
    iq2-mtp)            m=iq2; E="$MT" ;;
    iq2-mtp2)           m=iq2; E="$MT" ;;
    iq2-mtp-wrong)      m=iq2; E="$MT Q4X_MTP_TEST=wrong" ;;
    iq2-mtp-d1)         m=iq2; E="Q4X_MTP_HEAD=$H Q4X_MTP_DEPTH=1" ;;
    iq2-mtp-d4)         m=iq2; E="Q4X_MTP_HEAD=$H Q4X_MTP_DEPTH=4" ;;
    *) echo "unknown run $r"; continue ;;
  esac
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
  n=$tag-$r
  echo "$n start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q7c-$n 600 \
      /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 $C $E \
      $bin -m $M --token-ids "$ids" -n 32 -t 0 -v --dump-logits $O/$n.logits.f32
  rc=$?
  echo "rc=$rc $r end $(date +%T)"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7c-$n.err $O/$n.err 2>/dev/null
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7c-$n.out $O/$n.out 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
for r in $runs; do
  f=$O/$tag-$r.logits.f32
  [ -f $f ] || { echo "$r missing"; continue; }
  echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'mtp: [0-9]* windows.*' $O/$tag-$r.err | tail -1) | $(grep -o 'generated ids: .*' $O/$tag-$r.err | tail -1 | cut -c1-80)"
done
