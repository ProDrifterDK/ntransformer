#!/bin/bash
# Q12: the deliberate mutation accept.sh's merge check A3 must catch. Mutant binary dumps/q12/ntransformer-mut
# (sha256 1ca884e8356a562e): the merged q4x_prefill.h quantizes a Q8_0 layer's routed-expert input m2 with
# ActQ8Round::Ref instead of X86 (the conflict-resolved line; same kernel, so no out-of-bounds risk). The source
# was restored and the rebuild is byte-identical to the gate binary (dfb06aa02777882d).
# Expect: mut-q8def-v6 sha != accept.sh's q8def-v6 and != kl8-q8def-sh0.
set -u
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/acc; mkdir -p $O
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
S1=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/sset-prompts/s1.ids
n=mut-q8def-v6
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q12-acc-$n 900 \
  /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
  Q4X_PROFILE_OUT=none Q4X_VRAM_GB=6 /home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12/ntransformer-mut \
  -m $Q8 --token-ids "$(tr -d '[] \n' < $S1)" -n 32 -c 4096 -t 0 -v --dump-logits $O/$n.logits.f32 > /dev/null
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q12-acc-$n.err $O/$n.err 2>/dev/null
[ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
m=$(sha256sum < $O/$n.logits.f32 | cut -c1-16)
for r in q8def-v6 kl8-q8def-sh0; do
  ref=$(sha256sum < $O/$r.logits.f32 | cut -c1-16)
  [ "$m" != "$ref" ] && echo "mutant $m != $r $ref: caught" || echo "mutant $m == $r $ref: NOT caught"
done
