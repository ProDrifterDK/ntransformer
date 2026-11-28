#!/bin/bash
# Lane x7 correctness (x6's acc.sh runner: one engine run per line, --dump-logits of every position, sha256 first 16
# hex; ionice -c 3, Q4X_RAM_GB=5, Q4X_DEVICE_MAX_GB=14.45, no learned profile), then ctest on HIP. Failure modes:
#   C1 the parity arithmetic moved                     par-q8 = 12429824f2e34af5, par-iq2 = 6016aeec93501ea8 (recorded)
#   C2 the default arithmetic moved (IQ2_XS)           def-v8-S1 = 6a48508206a61cdc, def-v8-P512 = f76e267c85963417
#   C4 the Q8_0 default (batched prefill)              q8def-v6 = 04c6fe8e573c34db
#   C5 the reader count moves bits                     Q4X_READERS=16 (and the traces) give the def-v8 P512 / S1
#                                                      bytes (the reader count is timing only, I7)
#   T  ctest -R "test_q4x|test_moe|test_quant" on build-hip
# usage: acc.sh <bin> <worktree>        run as its own unit (systemd-run --user --unit x7-acc --collect ...)
set -u
new=$1 wt=$2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=${ACC_O:-$D/x7/acc}; mkdir -p $O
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
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x7-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "$@" $new -m $M --token-ids "$(tr -d '[] \n' < $idf)" -n $n -c 4096 -t 0 -v \
    --dump-logits $O/$name.logits.f32 > /dev/null
  local rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x7-acc-$name.err $O/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  SHA[$name]=$(sha256sum < $O/$name.logits.f32 | cut -c1-16)
  echo "$name rc=$rc sha=${SHA[$name]} $(grep -o 'expert tiers ([^)]*): VRAM [0-9]* slots' $O/$name.err | head -1)"
  rm -f $O/$name.logits.f32
}
ck() {   # ck <label> <name> <expected sha or name of another run>
  local want=$3; [ -n "${SHA[$3]:-}" ] && want=${SHA[$3]}
  [ "${SHA[$2]:-x}" = "$want" ] && echo "CHECK $1 $2 = $3 ($want): pass" || echo "CHECK $1 $2 ${SHA[$2]:-missing} != $3 ($want): FAIL"
}
echo "$(date '+%F %T') binary $(sha256sum < $new | cut -c1-16); HEAD $(git -C $wt rev-parse --short HEAD)"
p par-q8 q8 $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p par-iq2 iq $S1 32 Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
p def-v8-S1 iq $S1 32 Q4X_VRAM_GB=8
p def-v8-P512 iq $P512 1 Q4X_VRAM_GB=8
p r16-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_READERS=16
p tr-P512 iq $P512 1 Q4X_VRAM_GB=8 Q4X_PREFILL_TRACE=1 Q4X_READ_TRACE=$O/tr-P512.reads.tsv
p r16-S1 iq $S1 32 Q4X_VRAM_GB=8 Q4X_READERS=16
p q8def-v6 q8 $S1 32 Q4X_VRAM_GB=6
ck C1 par-q8 12429824f2e34af5; ck C1 par-iq2 6016aeec93501ea8
ck C2 def-v8-S1 6a48508206a61cdc; ck C2 def-v8-P512 f76e267c85963417
ck C4 q8def-v6 04c6fe8e573c34db
ck C5 r16-P512 def-v8-P512; ck C5 tr-P512 def-v8-P512; ck C5 r16-S1 def-v8-S1
rm -f $O/tr-P512.reads.tsv
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh x7-ctest 890 /usr/bin/ctest \
  --test-dir $wt/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x7-ctest.out $O/ctest.out 2>/dev/null
echo "ctest rc=$rc"; tail -4 $O/ctest.out
echo "$(date '+%F %T') acc done"
