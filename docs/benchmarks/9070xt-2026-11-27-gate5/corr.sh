#!/bin/bash
# g7 correctness on the gated binary (any time, through the GPU lock, ionice idle), run as its own unit:
#   systemd-run --user --unit g7-corr --collect -p MemoryMax=4G bash corr.sh
#   ctest  ctest -R "test_q4x|test_moe|test_quant" on HIP (build-hip of d46fb77)
#   A1     g6 accept.sh's A1 lines and configuration, unchanged: exact-mode (parity) S1 logits, 32 tokens,
#          Q4X_ACT_Q8=1, Q4X_MISS_SPLIT=gpu, Q4X_VRAM_GB=8, Q4X_RAM_GB=5, no profile, sha256 of every position's logits.
#          Recorded: Q8_0 12429824f2e34af5, IQ2_XS 6016aeec93501ea8. Failure modes: the rewritten model files
#          differ from the old bytes (a copy error the sha256 check missed would move both), or the binary is not
#          the gated one (timed.sh and this script check its sha first).
# exit 3: ABORT present.
set -u
R=/home/prodrifterdk/Documentos/projects/ntransformer-q4x
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g7; mkdir -p $O/acc
BIN=$O/ntransformer-g7
WANT=2e21ae50c1e9497384a9e715aaf7561662b10e08a1814a2bc7de35847309099f
[ "$(sha256sum < $BIN | cut -d' ' -f1)" = $WANT ] || { echo "binary sha mismatch"; exit 2; }
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
echo "$(date '+%F %T') binary $(sha256sum < $BIN | cut -c1-16); HEAD $(git -C $R rev-parse --short HEAD)"
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh g7-ctest 890 /usr/bin/ctest \
  --test-dir $R/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g7-ctest.out $O/ctest.out 2>/dev/null
echo "ctest rc=$rc"; tail -4 $O/ctest.out; [ $rc = 3 ] && exit 3
S1=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/sset-prompts/s1.ids
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
for x in par-q8:$Q8:12429824f2e34af5 par-iq2:$IQ:6016aeec93501ea8; do
  IFS=: read name M want <<< "$x"
  bash $H/memwait.sh 9.5
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g7-acc-$name 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
    Q4X_PROFILE_OUT=none Q4X_VRAM_GB=8 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1 $BIN -m $M --token-ids "$(tr -d '[] \n' < $S1)" \
    -n 32 -c 4096 -t 0 -v --dump-logits $O/acc/$name.logits.f32 > /dev/null
  rc=$?
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g7-acc-$name.err $O/acc/$name.err 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  sha=$(sha256sum < $O/acc/$name.logits.f32 | cut -c1-16)
  [ "$sha" = $want ] && v=pass || v=FAIL
  echo "CHECK A1 $name rc=$rc sha=$sha want=$want: $v"
  rm -f $O/acc/$name.logits.f32
done
echo "$(date '+%F %T') corr done"
