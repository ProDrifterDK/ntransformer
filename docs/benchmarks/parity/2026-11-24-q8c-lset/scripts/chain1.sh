#!/bin/bash
# Q8c GPU chain 1 (frozen binary $B):
#   forced  : P2's forced L1 run (Q4X_ACT_Q8=1, Q4X_FORCE = the oracle's QSA tensors), dump only
#             indexer_q / indexer_score of the QSA layers -> did the rope fix remove the pool deviations?
#   lset    : L1 (2,333 ids) through the batched prefill, default arithmetic, Q8_0, 8 generated tokens,
#             every position's logits + the batched path's QSA scores (Q4X_PREFILL_SCORES)
#   k8-iq2 / k8-q8 : 8,180-token prompt in an 8,192 context, batched prefill, 8 generated tokens,
#             non-finite count over every position (CLI count; logits to /dev/null)
#   par-*   : S1 Q4X_ACT_Q8=1 parity hashes (32 tokens), both files
set -u
H=$(dirname "$(readlink -f "$0")")
B=${B:?frozen binary}
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
C=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q8c
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
QL='(3|7|11|15|19|23|27|31|35|39|43|47)'
TAG=${TAG:-v2}
gm() {   # name timeout model ids envs... -- args...
    local name=$1 tmo=$2 m=$3 idf=$4; shift 4
    local envs=() ; while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    local ids; ids=$(tr -d '[] \n' < "$idf")
    echo "$name loadavg $(cut -d' ' -f1-3 /proc/loadavg) start $(date +%T)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q8c-$name $tmo \
        /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu \
        Q4X_DEVICE_MAX_GB=14.45 "${envs[@]}" $B -m $m --token-ids "$ids" -t 0 -v "$@"
    local rc=$?
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q8c-$name.err $C/$name.err 2>/dev/null
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q8c-$name.out $C/$name.out 2>/dev/null
    echo "$name rc=$rc end $(date +%T)"
    [ $rc -eq 3 ] && { echo ABORT; exit 3; }
    return 0
}
L1=$D/lset-prompts/l1.ids
K8=$D/q8c/k8.ids
S1=$D/sset-prompts/s1.ids
for step in ${STEPS:-forced lset k8iq2 k8q8 par}; do
case $step in
forced)
    rm -rf $C/l1-forced-$TAG
    gm l1-forced-$TAG 3600 $Q8 $L1 Q4X_ACT_Q8=1 Q4X_DUMP=$C/l1-forced-$TAG Q4X_FORCE=$D/l1-oracle-cpu \
        "Q4X_DUMP_FILTER=^(indexer_k_raw|indexer_q|indexer_score)-${QL}\$" -- -n 1 ;;
lset)
    rm -f $C/l1-batched-$TAG.scores
    gm l1-batched-$TAG 1800 $Q8 $L1 Q4X_PREFILL_SCORES=$C/l1-batched-$TAG.scores -- \
        -n 8 -c 4096 --dump-logits $C/l1-batched-$TAG.logits.f32 ;;
k8iq2)
    gm k8-iq2-$TAG 1800 $IQ $K8 -- -n 8 -c 8192 --dump-logits /dev/null ;;
k8q8)
    gm k8-q8-$TAG 2400 $Q8 $K8 -- -n 8 -c 8192 --dump-logits /dev/null ;;
par)
    for f in q8 iq2; do
        NGEN=32 TMO=900 bash $H/run.sh \
            q8c-par-$f-$TAG $f $S1 $B Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_ACT_Q8=1
        [ $? -eq 3 ] && { echo ABORT; exit 3; }
    done ;;
esac
done
echo chain done $(date +%T)
