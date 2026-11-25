#!/bin/bash
# y5 correctness runs (accept.sh's p(): S1 32 tokens / P512 1 token, --dump-logits of every position, sha256 first 16;
# ionice idle, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no profile). Failure modes and the line that catches each:
#   Y1 the parity arithmetic moved            par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   Y2 MTP not exact in parity-gpu            par-*-mtp (Q4X_ACT_Q8=1, head, depth 3) = par-* (every logits row of
#                                             the 32 positions, so the ids too); the log shows drafts accepted > 0
#   Y3 the default bits moved (tier/margin)   def-v8-S1 = 1ad33de3050e6c35, def-v8-P512 = 2cffeb09ff8cbadd,
#                                             q8def-v6 = 8d9975f7ad2ca7e9 (Q12 accept.out, d0616d2)
#   Y4 the planner's MTP (head, depth unset)  def-op-S1 = def-v8-S1 and the log says "MTP depth 3: predicted"
# usage: acc.sh <bin> [names...]   (exit 3: ABORT present)
set -u
bin=$1; shift
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/y5/acc; mkdir -p $O
S1=$D/sset-prompts/s1.ids
P512=$D/q12/acc/p512.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
HEAD=Q4X_MTP_HEAD=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
G=Q4X_MISS_SPLIT=gpu
p() {   # p <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local name=$1 m=$2 idf=$3 n=$4 M=$IQ; shift 4
  [ $m = q8 ] && M=$Q8
  STAGE_MEM=16G bash $D/../gpu-test-mem.sh y5-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $bin -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y5-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  echo "$name rc=$rc sha=$(sha256sum < $O/$name.logits.f32 | cut -c1-16) $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1) $(grep -o 'mtp: [^,]*,[^,]*,[^,]*, drafts offered [0-9]*, accepted [0-9]*' $O/$name.err | tail -1) $(grep -o 'MTP depth [0-9]: predicted[^,]*' $O/$name.err | head -1)$(grep -o 'MTP off: predicted[^;]*' $O/$name.err | head -1)"
  rm -f $O/$name.logits.f32
}
want() { for w in ${NAMES:-}; do [ $w = $1 ] && return 0; done; [ -z "${NAMES:-}" ]; }
NAMES="$*"
want par-q8 && p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
want par-q8-mtp && p par-q8-mtp q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 $HEAD Q4X_MTP_DEPTH=3
want par-iq2 && p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
want par-iq2-mtp && p par-iq2-mtp iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1 $HEAD Q4X_MTP_DEPTH=3
want def-v8-S1 && p def-v8-S1 iq $S1 32 Q4X_VRAM_GB=8
want def-op-S1 && p def-op-S1 iq $S1 32 Q4X_VRAM_GB=8 $HEAD
want def-v8-P512 && p def-v8-P512 iq $P512 1 Q4X_VRAM_GB=8
want q8def-v6 && p q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
exit 0
