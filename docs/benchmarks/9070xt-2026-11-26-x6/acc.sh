#!/bin/bash
# Lane x6 correctness (g5's accept.sh runner: one engine run per line, --dump-logits of every position, sha256
# first 16 hex; ionice -c 3, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no learned profile). Failure modes:
#   C1 the parity arithmetic moved                par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   C2 the default arithmetic moved (IQ2_XS)      def-v8-S1 = 6a48508206a61cdc, def-v8-P512 = f76e267c85963417 (g5 A4)
#   C4 the Q8_0 default (batched prefill with cancel)  q8def-v6 = 04c6fe8e573c34db (g5 A3)
#   C3 the diagnostics or the rank windows move bits: with Strata's profile loaded, windows 0 vs 100000 (arena and
#      VRAM) and Q4X_PREFILL_TRACE / Q4X_READ_TRACE on give the same P512 and S1 logits
# usage: acc.sh <bin>
set -u
new=$1
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=${ACC_O:-$D/x6/acc}; mkdir -p $O
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-25-gate3
S1=$D/sset-prompts/s1.ids
P512=$D/g5/acc/p512.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PROF=Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
W="Q4X_RAM_RANK_WINDOW=100000 Q4X_VRAM_RANK_WINDOW=100000"
declare -A SHA
p() {   # p <name> <iq|q8> <idsfile> <n> [VAR=value ...]
  local name=$1 m=$2 idf=$3 n=$4 M=$IQ; shift 4
  [ $m = q8 ] && M=$Q8
  bash $G/memwait.sh 9.5 99
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x6-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $new -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x6-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  SHA[$name]=$(sha256sum < $O/$name.logits.f32 | cut -c1-16)
  echo "$name rc=$rc sha=${SHA[$name]} $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1)"
  rm -f $O/$name.logits.f32
}
ck() {   # ck <label> <name> <expected sha or name of another run>
  local want=$3; [ -n "${SHA[$3]:-}" ] && want=${SHA[$3]}
  [ "${SHA[$2]:-x}" = "$want" ] && echo "CHECK $1 $2 = $3 ($want): pass" || echo "CHECK $1 $2 ${SHA[$2]:-missing} != $3 ($want): FAIL"
}
p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p def-v8-S1 iq $S1 32 Q4X_VRAM_GB=8
p def-v8-P512 iq $P512 1 Q4X_VRAM_GB=8
p prof-P512 iq $P512 1 Q4X_VRAM_GB=8 $PROF
p rank-P512 iq $P512 1 Q4X_VRAM_GB=8 $PROF $W Q4X_PREFILL_TRACE=1 Q4X_READ_TRACE=$O/rank-P512.reads.tsv
p prof-S1 iq $S1 32 Q4X_VRAM_GB=8 $PROF
p rank-S1 iq $S1 32 Q4X_VRAM_GB=8 $PROF $W
p q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
ck C1 par-q8 12429824f2e34af5; ck C1 par-iq2 6016aeec93501ea8
ck C2 def-v8-S1 6a48508206a61cdc; ck C2 def-v8-P512 f76e267c85963417
ck C4 q8def-v6 04c6fe8e573c34db
ck C3 prof-P512 def-v8-P512; ck C3 rank-P512 def-v8-P512; ck C3 prof-S1 def-v8-S1; ck C3 rank-S1 def-v8-S1
rm -f $O/rank-P512.reads.tsv
