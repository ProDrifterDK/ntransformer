#!/bin/bash
# Lane x6 (Phase 3B wave 6): one profile / correctness session of ours on IQ2_XS at the gate's budgets
# (docs/benchmarks/9070xt-2026-11-25-gate3: Q4X_VRAM_GB=9.95, Q4X_DEVICE_MAX_GB=14.34, Q4X_RAM_GB=9.87 = 9.94 GiB
# pinned, Strata's expert profile, no learned profile, STAGE_MEM=16G), prompts.json (S1, S2, P512), warm-up + one
# measured pass, 128 tokens, ctx 4096, ionice -c 3 (not a timed run). Q4X_PREFILL_TRACE=1 and Q4X_READ_TRACE give
# the per-layer timeline and every read (diagnostics; timing only).
# usage: prof.sh <name> <binary> [VAR=value ...]   (output in dumps/x6/<name>.{json,err,reads.tsv})
set -u
name=$1 bin=$2; shift 2
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x6; mkdir -p $O
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
P=${PROMPTS:-/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json}
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-25-gate3
# RAM guard only: these sessions run under the GPU lock, so no other engine holds the device meanwhile
# (timed sessions use the full guard, ab.sh)
bash $G/memwait.sh 12 99
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x6-$name 2400 \
  /usr/bin/ionice -c 3 /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.34 Q4X_RAM_GB=9.87 Q4X_PROFILE=$PROF \
  Q4X_PROFILE_OUT=none Q4X_PREFILL_TRACE=1 Q4X_READ_TRACE=$O/$name.reads.tsv "$@" \
  $bin -m $IQ --bench $P --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x6-$name.err $O/$name.err 2>/dev/null
echo "$(date +%T) $name rc=$rc"
exit $rc
