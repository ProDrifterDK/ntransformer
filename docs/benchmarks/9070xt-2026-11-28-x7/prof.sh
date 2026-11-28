#!/bin/bash
# Lane x7 (Phase 3B wave 3, P512 prefill on the fast drive): one profile / correctness session of ours on IQ2_XS at
# the gate's budgets (gate 5: Q4X_VRAM_GB=9.95, Q4X_DEVICE_MAX_GB=14.34, Q4X_RAM_GB=9.87 = 9.94 GiB pinned, Strata's
# expert profile, no learned profile, STAGE_MEM=16G), prompts.json (S1, S2, P512), warm-up + one measured pass,
# 128 tokens, ctx 4096. Untimed: ionice -c 3 unless IONICE=0. Q4X_PREFILL_TRACE=1 and Q4X_READ_TRACE give the
# per-layer timeline and every read (diagnostics; timing only). x6's prof.sh with the Bonsai check by unit state.
# usage: prof.sh <name> <binary> [VAR=value ...]   (output in dumps/x7/<name>.{json,err,reads.tsv})
set -u
name=$1 bin=$2; shift 2
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x7; mkdir -p $O
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
M=${MODEL:-$IQ}
P=${PROMPTS:-/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json}
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-27-gate5
bash $G/memwait.sh 12 99
until [ "$(systemctl --user is-active bonsai27b)" != active ]; do sleep 15; done
ion="/usr/bin/ionice -c 3"; [ "${IONICE:-1}" = 0 ] && ion=""
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh x7-$name 2400 \
  $ion /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=${DEVMAX:-14.34} Q4X_RAM_GB=${RAMGB:-9.87} Q4X_PROFILE=$PROF \
  Q4X_PROFILE_OUT=none Q4X_PREFILL_TRACE=1 Q4X_READ_TRACE=$O/$name.reads.tsv "$@" \
  $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
post=$(systemctl --user is-active bonsai27b)
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-x7-$name.err $O/$name.err 2>/dev/null
others=$(grep -o 'others [0-9.]*' $O/$name.err | head -1 | grep -o '[0-9.]*$')
echo "$(date +%T) $name rc=$rc bonsai_after=$post others_at_tier=$others load=$(cut -d' ' -f1 /proc/loadavg)" | tee -a $O/sessions.txt
exit $rc
