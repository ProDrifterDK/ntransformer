#!/bin/bash
# y7 final correctness on the v8 build: ctest (HIP) + acc.sh C1-C5.
W=/home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w7-y
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7
bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh y7-ctest 890 /usr/bin/ctest \
  --test-dir $W/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
echo "ctest rc=$?"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y7-ctest.out $O/ctest-v8.out
tail -4 $O/ctest-v8.out
mkdir -p $O/acc8
bash $W/docs/benchmarks/9070xt-2026-11-28-y7/acc.sh $O/ntransformer-v8 $O/acc8 > $O/acc8/acc-v8.out 2>&1
grep CHECK $O/acc8/acc-v8.out
echo FINAL_CORR_DONE
