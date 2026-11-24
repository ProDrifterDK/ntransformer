#!/bin/bash
# fx2 gate: IQ2_XS, Strata's prompts (S1, S2, P512), 128 generated tokens, Strata's budgets (VRAM expert
# tier <= 9.27 GiB = Q4X_VRAM_GB 9.95, device <= 14.45 GB incl. the desktop (sysfs), pinned arena 10 GiB,
# 16 GiB cgroup), Strata's expert profile, normal I/O priority. 6 cycles; each cycle runs one bench
# process per mode (warm-up pass discarded, 1 measured pass), modes interleaved with the order flipped
# every cycle. Then one S1 step-log run per mode for the work-part decomposition.
# usage: gate.sh <binary> <tag>   Output: dumps/fx2/gate-<tag>-c<cycle>-<mode>.{json,err} + steps
set -u
cd "$(dirname "$0")"
bin=$1; tag=$2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/fx2; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
P=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_PROFILE=$PROF"
for c in 1 2 3 4 5 6; do
  if [ $((c % 2)) = 1 ]; then order="gpu hybrid"; else order="hybrid gpu"; fi
  for mode in $order; do
    n=gate-$tag-c$c-$mode
    echo "$n loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh fx2-$n 1800 \
        /usr/bin/env $B Q4X_MISS_SPLIT=$mode \
        $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$n.json -n 128 -c 4096 -t 0 > /dev/null 2>&1
    echo "$n rc=$?"
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-fx2-$n.err $O/$n.err 2>/dev/null
  done
done
for mode in gpu hybrid; do
  NOLOGITS=1 bash run.sh gate-$tag-steps-$mode iq2 128 normal $bin $B Q4X_MISS_SPLIT=$mode > /dev/null 2>&1
  echo "steps $mode rc=$?"
  python3 steps.py $O/gate-$tag-steps-$mode.steps.tsv
done
