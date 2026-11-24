#!/bin/bash
# a1: forced-token KL of each approximate mode against exact mode (Strata's yardstick: KL against
# exact routing at forced-token positions). Per prompt of prompts.json the forced ids are the prompt
# plus exact mode's 128 greedy tokens from an exact bench JSON (measured pass); each mode runs them as
# one prompt (-n 1) at the bench budgets (bench1.sh, ionice idle) and dumps every position's logits
# to the HDD; kl.py compares each mode with exact over the continuation positions.
# usage: kl_runs.sh <binary> <exact bench json> <prompts.json> [modes...]
set -u
bin=$1; EJ=$2; P=$3; shift 3
modes=${*:-"EXACT TAIL PRIOR HCQ8"}
S=$(dirname "$(readlink -f "$0")")
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/a1; mkdir -p $O
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/a1; mkdir -p $H
M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PR="Q4X_PROFILE=/home/prodrifterdk/.hermes/vendor/strata/terminal/data/expert-profile.bin"
B="Q4X_VRAM_GB=9.95 Q4X_DEVICE_MAX_GB=14.45 Q4X_RAM_GB=10 Q4X_MISS_SPLIT=gpu Q4X_PROFILE_OUT=none"
python3 -I - "$EJ" "$P" "$O" <<'EOF'
import json, sys
ej, pj, out = sys.argv[1:4]
runs = [r for r in json.load(open(ej))["runs"] if not r["warmup"]]
for p in json.load(open(pj)):
    gen = next(r["gen_ids"] for r in runs if r["prompt"] == p["name"])
    open(f"{out}/kl-{p['name']}.ids", "w").write(",".join(map(str, p["ids"] + gen)))
    open(f"{out}/kl-{p['name']}.plen", "w").write(str(len(p["ids"])))
EOF
for pn in $(python3 -I -c "import json,sys; print(' '.join(p['name'] for p in json.load(open(sys.argv[1]))))" $P); do
  ids=$(cat $O/kl-$pn.ids)
  for mode in $modes; do
    case $mode in
      EXACT) C="" ;; TAIL) C="Q4X_ROUTE_TAIL_SKIP=7" ;; PRIOR) C="Q4X_ROUTE_PRIOR=1.5" ;; HCQ8) C="Q4X_HC_Q8=1" ;;
      ACTQ8) C="Q4X_ACT_Q8=1" ;;   # reference: the exact engine's own rounding choice (parity mode vs default)
    esac
    n=kl-$mode-$pn
    echo "$n start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
    STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh a1-$n 900 \
        /usr/bin/ionice -c 3 /usr/bin/env $B $PR $C \
        $bin -m $M --token-ids "$ids" -n 1 -c 4096 -t 0 -v --dump-logits $H/$n.f32
    rc=$?
    echo "rc=$rc $n end $(date +%T)"
    cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-a1-$n.err $O/$n.err 2>/dev/null
    [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
  done
done
PY=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
for pn in $(python3 -I -c "import json,sys; print(' '.join(p['name'] for p in json.load(open(sys.argv[1]))))" $P); do
  for mode in $modes; do
    [ $mode = EXACT ] && continue
    echo "KL $mode $pn $($PY -I $S/kl.py $H/kl-EXACT-$pn.f32 $H/kl-$mode-$pn.f32 248320 $(cat $O/kl-$pn.plen) --json)"
  done
done
