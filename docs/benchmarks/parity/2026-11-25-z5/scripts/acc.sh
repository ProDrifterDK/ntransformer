#!/bin/bash
# z5 acceptance (Q12 accept.sh's lines that this change can move; same config: ionice idle, Q4X_RAM_GB=5,
# Q4X_DEVICE_MAX_GB=14.45, no profile). Failure modes and the line that catches each:
#   Z1 the parity arithmetic moved               par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   Z2 the token-path default moved              tok = 53cb28b3d00dbe34 (recorded)
#   Z3 Q4X_PREFILL_Q8=0 no longer restores Q8a   q8-q8off = c04eeb2ba8cee6e2, iq2-q8off-S1 = 3845dad5029c7b04 (recorded)
#   Z4 the new default is not repeatable         q8def-v6 twice and q8def-v4 equal (tier-independent bits)
#   Z5 the exact mode lost chunk invariance      exact-c64 = exact-c512 (P512, IQ2_XS; the F32 order rule's n_rule)
#   Z6 the default changed nothing on Q8_0       q8def-v6 != 8d9975f7ad2ca7e9 (d0616d2's default)
# usage: acc.sh <bin>
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/z5/acc; mkdir -p $O
S1=$D/sset-prompts/s1.ids
P512=$D/q12/acc/p512.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
G=Q4X_MISS_SPLIT=gpu
p() {   # p <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local name=$1 m=$2 idf=$3 n=$4 M=$IQ; shift 4
  [ $m = q8 ] && M=$Q8
  while [ -e /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 60; done
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh z5-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $new -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-z5-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  echo "$name rc=$rc sha=$(sha256sum < $O/$name.logits.f32 | cut -c1-16) $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1) $(grep -o 'device used peak [0-9.]* GB' $O/$name.err | tail -1)"
}
p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_ACT_Q8=1
p tok iq $S1 32 Q4X_VRAM_GB=8 $G Q4X_PREFILL=0
p q8-q8off q8 $S1 32 Q4X_VRAM_GB=6 Q4X_PREFILL_Q8=0
p iq2-q8off-S1 iq $S1 32 Q4X_VRAM_GB=8 Q4X_PREFILL_Q8=0
p q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
p q8def-v6b q8 $S1 32 Q4X_VRAM_GB=6
p q8def-v4 q8 $S1 32 Q4X_VRAM_GB=4
p iq2def-v8 iq $S1 32 Q4X_VRAM_GB=8
p exact-c512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1
p exact-c64 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=64
exit 0
