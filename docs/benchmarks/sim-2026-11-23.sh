#!/bin/bash
# Phase 3A task SIM: reproduces docs/benchmarks/sim-2026-11-23.json and
# sim-2026-11-23-exchange-only.json (CPU only, ~10 min, < 1 GiB RAM).
# Inputs (outside the repo): the ISTA IQ2_XS GGUF headers, Strata v0.2.19's shipped expert
# profile, three IQ2_XS routing traces recorded with tools/qwen4exp_oracle (dump.cpp, CPU,
# greedy, --n-gen 129 --dump-gen) on Strata's gate prompts S1/S2/P512, the T0.4 2,749-token
# Q8_0 routing trace, and Strata's measured summary for the comparison columns.
set -eu
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/.hermes/venvs/gguf-convert/bin/python}
D=$HOME/.hermes/workspaces/qwen38-engine/dumps
ARGS=(admission
  --gguf $HOME/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
  --profile $HOME/.hermes/vendor/strata/terminal/data/expert-profile.bin
  --request S1=$D/sim-p3a-traces/iq2xs-S1 --request S2=$D/sim-p3a-traces/iq2xs-S2
  --request P512=$D/sim-p3a-traces/iq2xs-P512 --long $D/routing-trace-2k/dump
  --strata-measured $HOME/.hermes/workspaces/strata-data/runs/summary.json)
$PY tools/q4x_cache_sim.py admission --self-test
$PY tools/q4x_cache_sim.py "${ARGS[@]}" --pcts 0,10,25,50,60,70,80,90 --prots 0,25,50,75 \
    --prompt-admit 1,0 --out docs/benchmarks/sim-2026-11-23.json
$PY tools/q4x_cache_sim.py "${ARGS[@]}" --pcts 0,10,25,50 --prots 0,25 --prompt-admit 0 \
    --strata-exchange-only --out docs/benchmarks/sim-2026-11-23-exchange-only.json
# GPU lane at Strata's settled IQ2_XS PCIe share on Box A (0.40): S8a's upload-and-demote path,
# then the pessimistic bound where GPU-lane reads are neither uploaded nor admitted
$PY tools/q4x_cache_sim.py "${ARGS[@]}" --pcts 0,10,25,50 --prots 25,50 --prompt-admit 0 \
    --gpu-lane-share 0.40 --gpu-lane-upload --out docs/benchmarks/sim-2026-11-23-gpu-lane-0.40-upload.json
$PY tools/q4x_cache_sim.py "${ARGS[@]}" --pcts 0,10,25,50 --prots 25,50 --prompt-admit 0 \
    --gpu-lane-share 0.40 --out docs/benchmarks/sim-2026-11-23-gpu-lane-0.40.json
