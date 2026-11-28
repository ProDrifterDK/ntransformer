#!/bin/bash
# Lane y7 (Phase 3B wave 7): one untimed profile session of ours on IQ2_XS at the gate's budgets (gate 5: Q4X_VRAM_GB=9.95,
# Q4X_DEVICE_MAX_GB=14.34, Q4X_RAM_GB=9.87 = Strata (b)'s full 10.00 GiB copy, Strata's expert profile, no learned
# profile, STAGE_MEM=16G), prompts.json (S1, S2, P512), warm-up + one measured pass, 128 tokens, ctx 4096, ionice -c 3.
# Diagnostics: Q4X_STEP_LOG (one line per decode step) and Q4X_READ_TRACE (every read: submit/start/end ns, bytes, prio).
# Not a timed run (no CLEAN_BOX needed); bonsai27b checked by unit state only (never its port).
# usage: prof.sh <name> <binary> [VAR=value ...]   (outputs in dumps/y7/<name>.{json,err,steps.tsv,reads.tsv})
set -u
name=$1 bin=$2; shift 2
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y7; mkdir -p $O
IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
M=${MODEL:-$IQ}
P=${PROMPTS:-/home/prodrifterdk/.hermes/workspaces/strata-data/prompts/prompts.json}
PROF=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin
G=/home/prodrifterdk/Documentos/projects/ntransformer-q4x/docs/benchmarks/9070xt-2026-11-27-gate5
bash $G/memwait.sh 12 99
while systemctl --user is-active -q bonsai27b bonsai27b-proxy; do sleep 30; done
pre=$(systemctl --user is-active bonsai27b)
STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh y7-$name 2400 \
  /usr/bin/ionice -c 3 /usr/bin/env Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=${DEVMAX:-14.34} Q4X_RAM_GB=${RAMGB:-9.87} \
  Q4X_PROFILE=$PROF Q4X_PROFILE_OUT=none Q4X_STEP_LOG=$O/$name.steps.tsv Q4X_READ_TRACE=$O/$name.reads.tsv "$@" \
  $bin -m $M --bench $P --bench-reps 1 --bench-json $O/$name.json -n 128 -c 4096 -t 0 -v > /dev/null 2>&1
rc=$?
cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-y7-$name.err $O/$name.err 2>/dev/null
echo "$(date +%T) $name rc=$rc bonsai=$pre/$(systemctl --user is-active bonsai27b) vram_used_now=$(cat /sys/class/drm/card1/device/mem_info_vram_used) env=$*" | tee -a $O/sessions.txt
exit $rc
