#!/bin/bash
# Lane y7 correctness: x6's acc.sh runner (one engine run per line, --dump-logits of every position, sha256 first 16
# hex; ionice -c 3, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no profile, no learned profile). Failure modes:
#   C1 the parity arithmetic moved                 par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   C2 the default arithmetic moved (IQ2_XS)       def-S1 = 6a48508206a61cdc, def-P512 = f76e267c85963417 (g5 A4)
#   C4 the Q8_0 default                            q8def = 04c6fe8e573c34db (g5 A3)
#   C5 the read path moves bits (I7): the IQ2_XS default now prefetches (cap 2, promotion, transient drop); with
#      Q4X_PREFETCH=0, with the cap off and with adaptive chunks the S1 logits must be def-S1's; the parity run with
#      prefetch off must be par-iq2's
# usage: acc.sh <bin> [out dir]
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=${2:-$D/y7/acc}; mkdir -p $O
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-27-gate5
S1=$D/sset-prompts/s1.ids
P512=$D/g5/acc/p512.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
declare -A SHA
p() {   # p <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local name=$1 m=$2 idf=$3 n=$4 M=$IQ; shift 4
  [ $m = q8 ] && M=$Q8
  bash $G/memwait.sh 9.5 99
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y7-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $new -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y7-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  SHA[$name]=$(sha256sum < $O/$name.logits.f32 | cut -c1-16)
  echo "$name rc=$rc sha=${SHA[$name]} $(grep -o 'next-layer prefetch [a-z]* (decode reads in flight <= [0-9]*' $O/$name.err | head -1) $(grep -o 'requests promoted [0-9]*' $O/$name.err | tail -1)"
  rm -f $O/$name.logits.f32
}
ck() {   # ck <label> <name> <expected sha or name of another run>
  local want=$3; [ -n "${SHA[$3]:-}" ] && want=${SHA[$3]}
  [ "${SHA[$2]:-x}" = "$want" ] && echo "CHECK $1 $2 = $3 ($want): pass" || echo "CHECK $1 $2 ${SHA[$2]:-missing} != $3 ($want): FAIL"
}
p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p par-iq2-pf0 iq $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1 Q4X_PREFETCH=0
p def-S1 iq $S1 32 Q4X_VRAM_GB=8
p def-P512 iq $P512 1 Q4X_VRAM_GB=8
p pf0-S1 iq $S1 32 Q4X_VRAM_GB=8 Q4X_PREFETCH=0
p cap0-S1 iq $S1 32 Q4X_VRAM_GB=8 Q4X_PREFETCH_INFLIGHT=0
p ch-S1 iq $S1 32 Q4X_VRAM_GB=8 Q4X_READ_CHUNK_KB=0
p q8def q8 $S1 32 Q4X_VRAM_GB=6
ck C1 par-q8 12429824f2e34af5; ck C1 par-iq2 6016aeec93501ea8
ck C2 def-S1 6a48508206a61cdc; ck C2 def-P512 f76e267c85963417
ck C4 q8def 04c6fe8e573c34db
ck C5 par-iq2-pf0 par-iq2; ck C5 pf0-S1 def-S1; ck C5 cap0-S1 def-S1; ck C5 ch-S1 def-S1
