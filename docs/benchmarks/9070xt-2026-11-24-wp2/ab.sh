#!/bin/bash
# wp2 interleaved A/B (fx2's gate protocol): IQ2_XS, Strata's prompts (S1, S2, P512), 128 generated
# tokens, Strata's budgets (VRAM expert tier <= 9.27 GiB = Q4X_VRAM_GB 9.95, device <= 14.45 GB incl.
# the desktop (sysfs), pinned arena 10 GiB, 16 GiB cgroup), Strata's expert profile, normal I/O
# priority, split mode $MODE (default gpu). Each cycle runs one bench process per binary (warm-up pass
# discarded, 1 measured pass), the order flipped every cycle; load average and disk counters logged.
# usage: ab.sh <tag> <binary A> <binary B> [cycles=6]   Output: dumps/wp2/ab-<tag>-c<cycle>-<A|B>.{json,err}
set -u
cd "$(dirname "$0")"
tag=$1; binA=$2; binB=$3; cycles=${4:-6}; mode=${MODE:-gpu}
D=${DUMPS:-/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps}
O=$D/wp2; mkdir -p $O
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
P=/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_PROFILE=$PROF"
for c in $(seq 1 $cycles); do
  if [ $((c % 2)) = 1 ]; then order="A B"; else order="B A"; fi
  for v in $order; do
    if [ $v = A ]; then bin=$binA; else bin=$binB; fi
    n=ab-$tag-c$c-$v
    echo "$n loadavg $(cut -d' ' -f1-3 /proc/loadavg) disk $(awk '$3=="nvme0n1"{print $6,$10}' /proc/diskstats) start $(date +%T)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh wp2-$n 1800 \
        /usr/bin/env $B Q4X_MISS_SPLIT=$mode \
        $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$n.json -n 128 -c 4096 -t 0 > /dev/null 2>&1
    rc=$?
    echo "$n rc=$rc"
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-wp2-$n.err $O/$n.err 2>/dev/null
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
