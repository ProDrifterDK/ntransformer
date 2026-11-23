#!/bin/bash
# T2.3 decode benchmark driver. Every GPU run goes through gpu-test.sh (one GPU job at a time);
# ours and llama.cpp never overlap. Each run: VRAM/NVMe/MemAvailable sampler, /usr/bin/time -v.
# usage: bench.sh sweep | llsel | main | cold   (see the phase functions)
set -u
B=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/bench-t23
R=$B/runs
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh
S=/home/prodrifterdk/.hermes/workspaces/rocm-trial
EVICT=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf
mkdir -p $R
LOG=$B/bench.log
# Ours: budgets used for every benchmark run (VRAM tier <= 9 GB, device <= 14 GB, pinned <= 7 GiB).
OURS_BASE=(Q4X_VRAM_GB=8 Q4X_RAM_GB=7 Q4X_DEVICE_MAX_GB=14)

stamp() { date '+%F %T'; }

wrap() {   # wrap <tag> <cmd...>
    local tag=$1; shift
    rm -f $R/$tag.stop
    bash $B/sampler.sh $R/$tag.samples.tsv $R/$tag.stop &
    local sp=$!
    local t0; t0=$(date +%s.%N)
    bash $G t23-$tag 3600 /usr/bin/time -v -o $R/$tag.time "$@" > $R/$tag.gpu-test.txt 2>&1
    local rc=$?
    local t1; t1=$(date +%s.%N)
    touch $R/$tag.stop; wait $sp
    cp $S/stage-t23-$tag.out $R/$tag.out 2>/dev/null
    cp $S/stage-t23-$tag.err $R/$tag.err 2>/dev/null
    echo -e "$(stamp)\t$tag\trc=$rc\twall=$(echo "$t1 - $t0" | bc)\t$*" >> $LOG
    if [ $rc = 3 ] || grep -q ABORT $R/$tag.gpu-test.txt; then
        echo "$(stamp) ABORT file present after $tag: stopping" >> $LOG
        exit 3
    fi
    return 0
}

ours()  { local tag=$1 n=$2; shift 2; wrap $tag $B/ours-run.sh $tag $n "${OURS_BASE[@]}" "$@"; }
llama() { local tag=$1 nc=$2 n=$3; shift 3; wrap $tag $B/llama-run.sh $nc $n --no-warmup "$@"; }

evict() {  # approximate a cold page cache: stream 20 GiB of an unrelated GGUF through it
    local t0; t0=$(date +%s.%N)
    dd if=$EVICT of=/dev/null bs=16M count=1280 status=none
    echo -e "$(stamp)\tevict\t20GiB of $(basename $EVICT) in $(echo "$(date +%s.%N) - $t0" | bc) s" >> $LOG
}

case "${1:-}" in
sweep)   # readers x read chunk, 32 decode tokens after the 76-token prompt; pipelining A/B
    for rd in 4 6 8 12; do
        for ck in 0 256; do ours sw-r$rd-c$ck 32 Q4X_READERS=$rd Q4X_READ_CHUNK_KB=$ck; done
    done
    for ck in 512 128; do ours sw-r8-c$ck 32 Q4X_READERS=8 Q4X_READ_CHUNK_KB=$ck; done
    ;;
sweep2)  # final budget (VRAM tier 8 GB), two interleaved passes: readers x request size
    for i in 1 2; do
        for cfg in r4-c0 r6-c0 r8-c0 r6-c512 r8-c512 r12-c256; do
            rd=${cfg%-c*}; rd=${rd#r}; ck=${cfg#*-c}
            ours s2-$cfg-$i 32 Q4X_READERS=$rd Q4X_READ_CHUNK_KB=$ck
        done
    done
    ;;
pipeab)  # A/B at the chosen reader config ($2 readers, $3 chunk KiB): all on, pipelining off,
         # per-matrix H2D off, both off (the T2.2 order); 3 interleaved passes
    for i in 1 2 3; do
        ours ab-all-$i 32 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
        ours ab-nopipe-$i 32 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3 Q4X_PIPELINE=0
        ours ab-nopart-$i 32 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3 Q4X_PART_H2D=0
        ours ab-none-$i 32 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3 Q4X_PIPELINE=0 Q4X_PART_H2D=0
    done
    ;;
llsel)   # llama.cpp -ncmoe 48 / 45 / 42, 32 tokens each (keep the best)
    for nc in 48 45 42; do llama ll-sel-nc$nc $nc 32; done
    ;;
main)    # steady state: warm-up pair discarded, then 6 interleaved pairs; 128 decode steps each (ours -n 129: the CLI feeds back n-1; llama -n 128)
    # $2 readers, $3 chunk KiB, $4 llama ncmoe
    # the discarded warm-up also records the routing trace (cache simulator cross-check)
    ours st-ours-warm 129 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3 Q4X_TRACE=$R/st-ours-warm.trace.tsv
    llama st-llama-warm $4 128
    for i in 1 2 3 4 5 6; do
        ours st-ours-$i 129 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
        llama st-llama-$i $4 128
    done
    ;;
cold)    # cold start: each run right after 20 GiB of unrelated reads; 6 interleaved pairs
    for i in 1 2 3 4 5 6; do
        evict; ours cd-ours-$i 129 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
        evict; llama cd-llama-$i $4 128
    done
    ;;
probe)   # drive health probe: the healthy sweep config, 32 tokens
    ours probe-$2 32 Q4X_READERS=6 Q4X_READ_CHUNK_KB=0
    ;;
cycle)   # cold and steady interleaved in one sequence ($2 readers, $3 chunk KiB, $4 llama ncmoe):
         # warm-up pair (32 tokens, discarded), then 6 cycles of
         #   evict, ours cold (32 decode steps), evict, llama cold (32),
         #   ours steady (128 decode steps), llama steady (128)
         # ours -n N+1 gives N decode steps (the CLI feeds back n-1); llama -n N.
         # The llama steady run follows its own cold run on the same prompt (warm page cache).
    ours cy-ours-warm 33 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
    llama cy-llama-warm $4 32
    for i in 1 2 3 4 5 6; do
        evict; ours cd-ours-$i 33 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
        evict; llama cd-llama-$i $4 32
        ours st-ours-$i 129 Q4X_READERS=$2 Q4X_READ_CHUNK_KB=$3
        llama st-llama-$i $4 128
    done
    ;;
*) echo "usage: $0 sweep | pipeab R C | llsel | main R C NC | cold R C NC | probe TAG | cycle R C NC"; exit 2 ;;
esac
echo "$(stamp) phase $1 done" >> $LOG
