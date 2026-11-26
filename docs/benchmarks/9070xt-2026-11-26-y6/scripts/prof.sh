#!/bin/bash
# y6: IQ2_XS S1 decode profile at the gate budgets (Q4X_VRAM_GB 9.95, device 14.34, RAM per arg, Strata's
# profile), --bench S1 only (warm-up pass + 1 measured pass, warm tiers), Q4X_STEP_LOG, optional rocprofv3
# kernel + memory-copy trace. Not a timed measurement (rocprof overhead; ionice idle).
# usage: prof.sh <binary> <tag> <ramgb> <rocprof 0|1> [VAR=value ...]   Output: dumps/y6/prof-<tag>/
set -u
bin=$1; tag=$2; ram=$3; rp=$4; shift 4
R=/home/prodrifterdk/.hermes/vendor/rocm-10.2/install
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
M=${MODEL:-/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf}
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
P=$D/y6/prof-$tag; rm -rf $P; mkdir -p $P
python3 -I -c "
import json,sys; p=json.load(open('/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json'))
json.dump([q for q in p if q['name']=='S1'], open(sys.argv[1],'w'))" $P/s1.json
[ -n "${PROMPTS:-}" ] && cp $PROMPTS $P/s1.json   # PROMPTS=<file>: another prompt set (e.g. prompts.json)
bash /home/prodrifterdk/Documentos/projects/ntransformer-q4x-p3w6-y/docs/benchmarks/9070xt-2026-11-25-gate3/memwait.sh $(python3 -I -c "import sys;print(float(sys.argv[1])+4)" $ram) 16
# Bonsai 27B (unit bonsai27b, up to 8.4 GB VRAM when awake): wait up to 10 min for it to sleep; its state before and
# after the run goes to bonsai.txt (active at either end = the run is contaminated)
for k in $(seq 1 60); do systemctl --user is-active -q bonsai27b || break; sleep 10; done
echo "before $(systemctl --user is-active bonsai27b) vram_used $(cat /sys/class/drm/card1/device/mem_info_vram_used)" > $P/bonsai.txt
pre=""
[ $rp = 1 ] && pre="$R/bin/rocprofv3 --kernel-trace --memory-copy-trace --stats -d $P -o run --output-format csv --"
[ $rp = 2 ] && pre="$R/bin/rocprofv3 --kernel-trace -d $P -o run --output-format csv --"
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y6-prof-$tag 900 \
    /usr/bin/ionice -c 3 /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=${DEVMAX:-14.34} Q4X_RAM_GB=$ram Q4X_PROFILE=$PROF \
    Q4X_PROFILE_OUT=none "$@" Q4X_STEP_LOG=$P/steps.tsv LD_LIBRARY_PATH=$R/lib \
    $pre $bin -m $M --bench $P/s1.json --bench-reps 1 --bench-json $P/bench.json -n 128 -c 4096 -t 0 -v
echo "prof rc=$?"
echo "after $(systemctl --user is-active bonsai27b)" >> $P/bonsai.txt
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y6-prof-$tag.err $P/run.err 2>/dev/null
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y6-prof-$tag.out $P/run.out 2>/dev/null
find $P -name '*trace.csv'
