#!/bin/bash
# Q5 scoring. usage: analyze.sh <repo> <artifact dir> [forced|free|tokens|kl ...]   (default: all)
# forced: tools/qwen4exp_compare.py --act-q8 --rechunk on the S1 forced dumps (per-op 7.2 rows, per-file profile)
# free:   --act-q8 --free on the S1 free-running dumps (router, l_last-47, logits rows)
# tokens: tools/qwen4exp_parity.py --profile auto on S1-S5, run 1 vs run 2 (S-set row + determinism), merged per file
# kl:     tools/qwen4exp_parity.py --kl on the KL set, ours per mode and llama.cpp Vulkan against llama.cpp CPU
set -u
R=$1; A=$2; shift 2
steps=${*:-forced free tokens kl}
FILES=${FILES:-q8 iq2}   # env: score only these files
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
E=$H/eng
SHA=$(git -C $R rev-parse 404501c)   # the engine build that produced every logits file (ntransformer-404501c)
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
mkdir -p $A
ref_forced() { [ $1 = q8 ] && echo $Q/s1-oracle-cpu-x || echo $Q/s1-iq2xs-oracle-cpu-g32x; }
ref_sset() {   # <file> <prompt>
  if [ $1 = q8 ]; then echo $Q/$2-oracle-cpu-g32
  elif [ $2 = s1 ]; then echo $Q/s1-iq2xs-oracle-cpu-g32x
  else echo $Q/q5/$2-iq2xs-oracle-cpu-g32; fi
}
for st in $steps; do
  case $st in
    forced) for m in $FILES; do for md in pc pg mx; do
              python3 $R/tools/qwen4exp_compare.py $(ref_forced $m) $E/forced-$m-$md-s1-f --act-q8 --rechunk -q \
                  --json $A/forced-$m-$md.json > $A/forced-$m-$md.txt; echo "forced $m $md rc=$? $(tail -1 $A/forced-$m-$md.txt)"
            done; done ;;
    free)   for m in $FILES; do for md in pc pg mx; do
              python3 $R/tools/qwen4exp_compare.py $(ref_forced $m) $E/sset-$m-$md-s1-r1 --act-q8 --free -q \
                  --json $A/free-$m-$md.json > $A/free-$m-$md.txt; echo "free $m $md rc=$? $(tail -1 $A/free-$m-$md.txt)"
            done; done ;;
    tokens) for m in $FILES; do
              outs=()
              for md in pc pg mx; do
                runs=()
                for p in s1 s2 s3 s4 s5; do
                  r2=$E/sset-$m-$md-$p-r2.logits.f32
                  # Q8_0 parity-gpu: the second run is T2.2's (same mode and prompt, Phase 2 build), byte-compared
                  [ ! -f $r2 ] && [ $m-$md = q8-pg ] && r2=$Q/$p-q4x-q8r1.logits.f32
                  runs+=(--run $p:$(ref_sset $m $p):$E/sset-$m-$md-$p-r1.logits.f32:$r2)
                done
                python3 $R/tools/qwen4exp_parity.py --out $A/tokens-$m-$md.json --mode "$m $md Q4X_ACT_Q8=1" --profile auto \
                    --engine-sha $SHA "${runs[@]}" > $A/tokens-$m-$md.txt 2>&1; echo "tokens $m $md rc=$?"; cat $A/tokens-$m-$md.txt
                outs+=($A/tokens-$m-$md.json)
              done
              python3 $R/tools/qwen4exp_parity.py --out $A/tokens-$m.json --engine-sha $SHA --merge "${outs[@]}" && rm -f "${outs[@]}"
            done ;;
    kl)     for m in $FILES; do
              specs=()
              for p in prose code chat spanish; do
                specs+=(--kl $p:$H/kl-$m-$p-cpu:$H/kl-$m-$p-vk:vulkan)
                for md in pc pg mx; do   # a mode whose runs are missing is left out (reported as not measured)
                  [ -f $E/kl-$m-$md-$p-r1.logits.f32 ] && specs+=(--kl $p:$H/kl-$m-$p-cpu:$E/kl-$m-$md-$p-r1.logits.f32:$md)
                done
              done
              $NP $R/tools/qwen4exp_parity.py --out $A/kl-$m.json --engine-sha $SHA "${specs[@]}" > $A/kl-$m.txt 2>&1
              echo "kl $m rc=$?"; cat $A/kl-$m.txt
            done ;;
  esac
done
