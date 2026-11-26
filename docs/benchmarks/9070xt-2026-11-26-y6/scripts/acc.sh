#!/bin/bash
# y6 acceptance runs (g5 accept.sh's p()/ck() and configuration: ionice idle, Q4X_RAM_GB=5, device 14.45, no
# profile, --dump-logits of every position, sha256 first 16 hex). Failure modes and the check that catches each:
#   A1 parity arithmetic moved          par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8
#   A2 token-path default moved         tok = 53cb28b3d00dbe34
#   A3 Q8_0 default moved               q8def-v6 = 04c6fe8e573c34db
#   A4 IQ2_XS default moved             def-v8-S1 = 6a48508206a61cdc, def-v8-P512 = f76e267c85963417
#   A7 default bits follow the tier     def-v4-S1 = def-v8-S1
#   A11 planner MTP not exact           def-op-S1 = def-v8-S1
#   A12 parity MTP not exact            par-iq2-mtp = par-iq2
# usage: acc.sh <bin> <tag> <run names...>   (exit 3: ABORT present)
set -u
bin=$1; tag=$2; shift 2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/y6/acc-$tag; mkdir -p $O
S1=$D/sset-prompts/s1.ids
P512=$D/g5/acc/p512.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
HEAD=Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
G=Q4X_MISS_SPLIT=gpu
declare -A SHA
p() {   # p <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local name=$1 m=$2 idf=$3 n=$4 M=$IQ; shift 4
  [ $m = q8 ] && M=$Q8
  bash /home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w6-y/docs/benchmarks/9070xt-2026-11-25-gate3/memwait.sh 9.5 16
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y6-acc-$tag-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y6-acc-$tag-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  SHA[$name]=$(sha256sum < $O/$name.logits.f32 | cut -c1-16)
  echo "$name rc=$rc sha=${SHA[$name]} $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1) $(grep -o 'drafts offered [0-9]*, accepted [0-9]*' $O/$name.err | tail -1)"
  rm -f $O/$name.logits.f32
}
ck() { local want=$3; [ -n "${SHA[$3]:-}" ] && want=${SHA[$3]}
  [ "${SHA[$2]:-x}" = "$want" ] && echo "CHECK $1 $2 = $3 ($want): pass" || echo "CHECK $1 $2 ${SHA[$2]:-missing} != $3 ($want): FAIL"; }
for r in "$@"; do case $r in
  par-q8) p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 ;;
  par-iq2) p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 ;;
  par-iq2-mtp) p par-iq2-mtp iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 $HEAD Q4X_MTP_DEPTH=3 ;;
  tok) p tok iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_PREFILL=0 ;;
  q8def-v6) p q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6 ;;
  def-v8-S1) p def-v8-S1 iq $S1 32 Q4X_VRAM_GB=8 ;;
  def-v4-S1) p def-v4-S1 iq $S1 32 Q4X_VRAM_GB=4 ;;
  def-v8-P512) p def-v8-P512 iq $P512 1 Q4X_VRAM_GB=8 ;;
  def-op-S1) p def-op-S1 iq $S1 32 Q4X_VRAM_GB=8 $HEAD ;;
  *) echo "unknown run $r"; exit 2 ;;
esac; done
for x in "A1 par-q8 12429824f2e34af5" "A1 par-iq2 6016aeec93501ea8" "A2 tok 53cb28b3d00dbe34" "A3 q8def-v6 04c6fe8e573c34db" \
         "A4 def-v8-S1 6a48508206a61cdc" "A4 def-v8-P512 f76e267c85963417" "A7 def-v4-S1 def-v8-S1" "A11 def-op-S1 def-v8-S1" \
         "A12 par-iq2-mtp par-iq2"; do
  set -- $x; [ -n "${SHA[$2]:-}" ] && ck $1 $2 $3
done
exit 0
