#!/bin/bash
# g5: the deliberate mutation accept.sh's merge check A3 must catch. Mutant binary dumps/g5/ntransformer-mut (sha256
# a470f6c4ae643655): the merged tree with z5's HC RMS norm of the batched Q8 prefill (q4x_moe_prefill.cu:104,
# k_hc_rmsnorm_ggml) taking HIP's native __fsqrt_rn instead of the correctly rounded sqrtf (the trap z5 found; same
# kernel and indices, so no out-of-bounds risk). The source was restored and the rebuild is byte-identical to the
# frozen merged binary (303361f0905fd46c).
# Expect: mut-q8def-v6 != accept.sh's q8def-v6 (04c6fe8e573c34db), and the parity sha unchanged (decode kernels).
set -u
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5/acc; mkdir -p $O
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
S1=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/sset-prompts/s1.ids
MUT=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g5/ntransformer-mut
for n in mut-q8def-v6 mut-par-q8; do
  x=(Q4X_VRAM_GB=6); [ $n = mut-par-q8 ] && x=(Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1)
  bash $(dirname "$0")/memwait.sh 9.5
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g5-acc-$n 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none "${x[@]}" $MUT -m $Q8 --token-ids "$(tr -d '[] \n' < $S1)" -n 32 -c 4096 -t 0 -v \
    --dump-logits $O/$n.logits.f32 > /dev/null
  rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g5-acc-$n.err $O/$n.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  m=$(sha256sum < $O/$n.logits.f32 | cut -c1-16); rm -f $O/$n.logits.f32
  echo "$n rc=$rc sha=$m"
  if [ $n = mut-q8def-v6 ]; then
    [ "$m" != 04c6fe8e573c34db ] && echo "MUTANT A3 $m != 04c6fe8e573c34db: caught" || echo "MUTANT A3 $m: NOT caught"
  else
    [ "$m" = 12429824f2e34af5 ] && echo "MUTANT parity sha unchanged (prefill-only mutation): as expected" || echo "MUTANT parity sha moved: $m"
  fi
done
