#!/bin/bash
# Box A2 rebaseline (2026-11-24: Ryzen 9 9950X, RX 9070 XT on PCIe 5.0 x16, 2 x 16 GB DDR5-4800,
# models on the SK hynix PC801 = nvme2n1). Every step runs under the GPU lock (gpu-test.sh) so no other
# lane's GPU/SSD work overlaps; normal I/O priority (timed).
#   probe   test_hwprobe --file <model drive> --out: H2D/D2H pinned, RAM read, SSD rows, CPU lane rates
#   ssd     test_q4x_streamer --bench: the engine's reader at expert-sized O_DIRECT slices of the real
#           files, readers 1..16 (Q8_0 slice 1,740,800 B per matrix; IQ2_XS its own strides)
#   pool    test_cpu_pool --bench: the CPU expert lane on Q8_0 and the IQ2_XS mix (S5's measure), 8 and
#           16 threads (caller + workers), with the CPU set (CCD placement) given by taskset
#   plan    ntransformer --plan for both files at Strata's budgets; test_moe_planner --plan on the probe
# usage: rebaseline.sh <build dir> <out dir> [steps...]
set -u
B=$(readlink -f "$1"); OUT=$(readlink -f "$2"); shift 2
mkdir -p "$OUT"
Q8=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test.sh
S=/home/prodrifterdk/.hermes/workspaces/rocm-trial
STRATA="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10"
ctx() { echo "loadavg $(cut -d' ' -f1-3 /proc/loadavg) vram_used_dgpu $(cat /sys/class/drm/card*/device/mem_info_vram_used | sort -n | tail -1) $(date +%T)"; }
for step in ${*:-probe ssd pool plan}; do
case $step in
probe)
    for r in 1 2; do
        echo "probe r$r $(ctx)"
        bash $G m0-probe-r$r 300 $B/test_hwprobe --file $IQ --out $OUT/hwprobe-r$r.json
        echo "rc=$?"; cp $S/stage-m0-probe-r$r.out $OUT/hwprobe-r$r.out
    done ;;
ssd)
    for f in q8 iq2; do
        [ $f = q8 ] && M=$Q8 || M=$IQ
        for t in 1 2 4 6 8 12 16; do
            echo "ssd $f threads $t $(ctx)"
            bash $G m0-ssd-$f-$t 120 $B/test_q4x_streamer --bench $M --threads $t --seconds 8 --json $OUT/ssd-$f-t$t.json
            echo "rc=$?"
        done
    done ;;
pool)
    # caller + workers threads; pins: physical-first order inside the taskset CPU set
    for cfg in "8 0-7,16-23 ccd0" "8 0-3,8-11,16-19,24-27 ccd0+ccd1" "16 0-31 both" "16 0-7,16-23 ccd0-smt"; do
        set -- $cfg; th=$1; cpus=$2; name=$3
        for r in 1 2 3; do
            echo "pool $th $name r$r $(ctx)"
            bash $G m0-pool-$th-$name-$r 300 /usr/bin/taskset -c $cpus $B/test_cpu_pool --bench --workers $((th - 1))
            echo "rc=$?"; cp $S/stage-m0-pool-$th-$name-$r.out $OUT/pool-$th-$name-r$r.jsonl
        done
    done ;;
plan)
    for f in q8 iq2; do
        [ $f = q8 ] && M=$Q8 || M=$IQ
        echo "plan $f $(ctx)"
        bash $G m0-plan-$f 300 /usr/bin/env $STRATA $B/ntransformer -m $M --plan
        echo "rc=$?"; cat $S/stage-m0-plan-$f.out $S/stage-m0-plan-$f.err > $OUT/plan-$f.txt
    done ;;
esac
done
echo "done $(date +%T)"
