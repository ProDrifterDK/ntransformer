#!/bin/bash
# fxw2: the oracle's own S-set disagreement per file (S1-S5, 32 greedy tokens), measured as P1 measured Q8_0:
# ref = llama.cpp CPU at its default -ub 512; other = the CPU at -ub 1 (label cpu-ub1) and Vulkan (cpu-vulkan),
# plus Vulkan run vs rerun (vulkan-rerun) where two runs exist. tools/qwen4exp_parity.py --oracle-self, self_floor.
# usage: floors.sh <repo> <artifact dir>   -> <dir>/floors-q8.json, floors-iq2.json (+ .txt)
set -u
R=$1; A=$2
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
F=$Q/fxw2
mkdir -p $A
echo '{}' > $A/.empty.json
q8=(); iq2=()
for p in s1 s2 s3 s4 s5; do
  q8+=(--oracle-self $p:$Q/$p-oracle-cpu-g32:$Q/$p-oracle-cpu-ub1:cpu-ub1
       --oracle-self $p:$Q/$p-oracle-cpu-g32:$Q/$p-oracle-vulkan-a:cpu-vulkan
       --oracle-self $p:$Q/$p-oracle-vulkan-a:$Q/$p-oracle-vulkan-b:vulkan-rerun)
  case $p in
    s1) ref=$Q/s1-iq2xs-oracle-cpu-g32x; ub1=$Q/s1-iq2xs-oracle-cpu-ub1; vk=$Q/q5/s1-iq2xs-oracle-vulkan ;;
    s4) ref=$Q/q5/s4-iq2xs-oracle-cpu-g32; ub1=$Q/q5/s4-iq2xs-oracle-cpu-ub1; vk=$Q/q5/s4-iq2xs-oracle-vulkan ;;
    *)  ref=$Q/q5/$p-iq2xs-oracle-cpu-g32; ub1=$F/ub1-iq2-$p; vk=$F/vk-iq2-$p ;;
  esac
  iq2+=(--oracle-self $p:$ref:$ub1:cpu-ub1 --oracle-self $p:$ref:$vk:cpu-vulkan)
done
# Box A2 reruns of Q5's dumps (byte-identical; listed so the floor sees them too)
iq2+=(--oracle-self s4:$Q/q5/s4-iq2xs-oracle-vulkan:$F/vk-iq2-s4:vulkan-rerun
      --oracle-self s2:$Q/q5/s2-iq2xs-oracle-cpu-g32:$F/ub512-iq2-s2:cpu-rerun)
python3 $R/tools/qwen4exp_parity.py --out $A/floors-q8.json --update $A/.empty.json "${q8[@]}" > $A/floors-q8.txt 2>&1
echo "q8 rc=$?"; cat $A/floors-q8.txt
python3 $R/tools/qwen4exp_parity.py --out $A/floors-iq2.json --update $A/.empty.json "${iq2[@]}" > $A/floors-iq2.txt 2>&1
echo "iq2 rc=$?"; cat $A/floors-iq2.txt
rm -f $A/.empty.json
