#!/bin/bash
# m0 merged-tree check (feature/qwen4exp after the fp + q5 merges): both wave-2 chains' own checks on
# one binary. Correctness runs: ionice idle, Q4X_PROFILE=none, Q4X_PROFILE_OUT=none (no profile leaks
# between runs), the budgets of q7c/p3/q8c (Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu
# Q4X_DEVICE_MAX_GB=14.45, STAGE_MEM=16G).
#
# Failure modes and the run that catches each:
#   M1 the merge changed the decode arithmetic         par-q8 / par-iq2: S1 Q4X_ACT_Q8=1 shas
#                                                       12429824f2e34af5 / 6016aeec93501ea8
#   M2 MTP windows stop being exact (verify/commit)     *-mtp, *-mtp-wrong: sha == the plain run's
#   M3 the token-path default arithmetic moved           tok: Q4X_PREFILL=0 IQ2_XS default = q7c's
#                                                       53cb28b3d00dbe34 (plain, MTP, MTP forced-wrong)
#   M4 the batched prompt leaves the MTP block behind    b-mtp: drafts are offered and accepted after a
#      (throw, or drafts from a stale/shifted residual)  batched prompt (acceptance near tok-mtp's);
#                                                       the mutant (row t instead of t - 1) drops it
#   M5 P3's chunk invariance lost                         cset-c19/c3/c1: IQ2_XS S3, Q4X_PREFILL_EXACT=1,
#                                                       every position sha 1e8f4458e97939d5
#   M6 Q8c's rope form lost                               forced: L1 forced run, compare.py 36/36
# usage: merge-check.sh <binary> <tag> [steps...]   steps: e2e cset forced
set -u
bin=$1; tag=$2; shift 2
H=$(dirname "$(readlink -f "$0")")
R=$(readlink -f "$H/../../..")
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/m0; mkdir -p $O
C=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/m0; mkdir -p $C
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
MH=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
B="Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none Q4X_PROFILE_OUT=none"
MT="Q4X_MTP_HEAD=$MH Q4X_MTP_DEPTH=3"
run() {   # name model idsfile n envs...
    local name=$1 m=$2 idf=$3 n=$4; shift 4
    local ids; ids=$(tr -d '[] \n' < "$idf")
    echo "$name start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh m0-$tag-$name ${TMO:-900} \
        /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 $B "$@" \
        $bin -m $m --token-ids "$ids" -n $n -c 4096 -t 0 -v --dump-logits $O/$tag-$name.logits.f32
    local rc=$?
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-m0-$tag-$name.err $O/$tag-$name.err 2>/dev/null
    echo "$name rc=$rc end $(date +%T)"
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
    return 0
}
S1=$D/sset-prompts/s1.ids
for step in ${*:-e2e cset forced}; do
case $step in
e2e)
    run par-q8 $Q8 $S1 32 Q4X_ACT_Q8=1
    run par-q8-mtp $Q8 $S1 32 Q4X_ACT_Q8=1 $MT
    run par-q8-mtp-wrong $Q8 $S1 32 Q4X_ACT_Q8=1 $MT Q4X_MTP_TEST=wrong
    run par-iq2 $IQ $S1 32 Q4X_ACT_Q8=1
    run par-iq2-mtp $IQ $S1 32 Q4X_ACT_Q8=1 $MT
    run par-iq2-mtp-wrong $IQ $S1 32 Q4X_ACT_Q8=1 $MT Q4X_MTP_TEST=wrong
    run tok $IQ $S1 32 Q4X_PREFILL=0
    run tok-mtp $IQ $S1 32 Q4X_PREFILL=0 $MT
    run tok-mtp-wrong $IQ $S1 32 Q4X_PREFILL=0 $MT Q4X_MTP_TEST=wrong
    run b $IQ $S1 32
    run b-mtp $IQ $S1 32 $MT
    run b-mtp-wrong $IQ $S1 32 $MT Q4X_MTP_TEST=wrong
    for r in par-q8 par-q8-mtp par-q8-mtp-wrong par-iq2 par-iq2-mtp par-iq2-mtp-wrong tok tok-mtp tok-mtp-wrong b b-mtp b-mtp-wrong; do
        f=$O/$tag-$r.logits.f32
        [ -f $f ] || { echo "$r missing"; continue; }
        echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'mtp: [0-9]* windows.*' $O/$tag-$r.err | tail -1)"
    done ;;
mtp512)   # M4 on a long prompt (511 of the block's cells come from the prefill): Strata's P512
    run p512-b-mtp $IQ $O/p512.ids 32 $MT
    run p512-b $IQ $O/p512.ids 32
    [ -n "${TOK:-}" ] && run p512-tok-mtp $IQ $O/p512.ids 32 Q4X_PREFILL=0 $MT
    for r in p512-b-mtp p512-b p512-tok-mtp; do
        f=$O/$tag-$r.logits.f32
        [ -f $f ] && echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'mtp: [0-9]* windows.*' $O/$tag-$r.err | tail -1)"
    done ;;
mtpx)   # M4 bitwise: in Q4X_PREFILL_EXACT=1 the prefill rows do not depend on the chunk, so the MTP
        # block's caught-up cells must not either: chunk 1 (every cell from the previous chunk's last
        # row) and chunk 512 (cells from rows t - 1 of one chunk) give the same draft stream (windows,
        # offered, accepted) and the same logits; a row-index mutant changes the stream
    for c in ${CHUNKS:-512 1}; do
        run p512-x-c$c-mtp $IQ $O/p512.ids 32 $MT Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=$c
    done
    for c in ${CHUNKS:-512 1}; do
        f=$O/$tag-p512-x-c$c-mtp.logits.f32
        [ -f $f ] && echo "p512-x-c$c-mtp $(sha256sum < $f | cut -c1-16) $(grep -o 'mtp: [0-9]* windows.*' $O/$tag-p512-x-c$c-mtp.err | tail -1)"
    done ;;
cset)   # P3's run.sh: every position's sha through a fifo
    for c in 19 3 1; do
        NGEN=1 TMO=900 bash $R/docs/benchmarks/parity/2026-11-24-cset/run.sh m0-$tag-cset-c$c iq2 $D/sset-prompts/s3.ids $bin \
            Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_MISS_SPLIT=gpu Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none Q4X_PROFILE_OUT=none \
            Q4X_PREFILL_EXACT=1 Q4X_PREFILL_CHUNK=$c
        [ $? -eq 3 ] && exit 3
    done ;;
forced)   # Q8c chain1 'forced' step: L1, Q4X_ACT_Q8=1, the oracle's QSA tensors forced
    QL='(3|7|11|15|19|23|27|31|35|39|43|47)'
    rm -rf $C/l1-forced-$tag
    ids=$(tr -d '[] \n' < $D/lset-prompts/l1.ids)
    echo "forced start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh m0-$tag-forced 3600 \
        /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 $B Q4X_ACT_Q8=1 Q4X_DUMP=$C/l1-forced-$tag \
        Q4X_FORCE=$D/l1-oracle-cpu "Q4X_DUMP_FILTER=^(indexer_k_raw|indexer_q|indexer_score)-${QL}\$" \
        $bin -m $Q8 --token-ids "$ids" -t 0 -v -n 1
    rc=$?
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-m0-$tag-forced.err $C/l1-forced-$tag.err 2>/dev/null
    echo "forced rc=$rc end $(date +%T)"
    [ $rc = 3 ] && exit 3 ;;
esac
done
echo "chain done $(date +%T)"
