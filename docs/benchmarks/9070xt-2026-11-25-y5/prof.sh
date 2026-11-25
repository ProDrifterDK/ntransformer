#!/bin/bash
# y5 (from wp3): rocprofv3 kernel trace, IQ2_XS S1, 32 tokens, ionice idle, Q4X_VRAM_GB=8 Q4X_RAM_GB=5.
# usage: prof.sh <binary> <tag> [VAR=value ...]   Output: dumps/y5/prof-<tag>/ (+ summary via prof_sum.py)
set -u
bin=$1; tag=$2; shift 2
R=/home/prodrifterdk/.hermes/vendor/rocm-10.2/install
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
ids=$(tr -d '[] \n' < $D/sset-prompts/s1.ids)
P=$D/y5/prof-$tag; rm -rf $P; mkdir -p $P
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y5-prof-$tag 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu "$@" \
    Q4X_STEP_LOG=$P/steps.tsv LD_LIBRARY_PATH=$R/lib \
    $R/bin/rocprofv3 --kernel-trace --stats -d $P -o run --output-format csv -- \
    $bin -m $M --token-ids "$ids" -n 32 -t 0
echo "prof rc=$?"
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y5-prof-$tag.err $P/run.err 2>/dev/null
find $P -name '*kernel_trace.csv' | head -2
