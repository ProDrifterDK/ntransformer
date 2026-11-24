#!/bin/bash
# fxw2 scoring. usage: analyze.sh <repo> <artifact dir> [kl|s1|cset ...]   (default: all)
#   kl:   tools/qwen4exp_parity.py --kl on Q5's KL set: our batched prefill (default arithmetic) per mode
#         (pg, pc, mx share 1; pg0 = share 0) and llama.cpp Vulkan, each against llama.cpp CPU -ub 512 (Q5's dumps,
#         reproduced byte for byte on Box A2); per-position arrays are dropped from the committed JSON
#   s1:   s1_share.py on the S1 runs (share 1 twice, share 0, share 1 with Strata's profile)
#   cset: P3's exact-mode L1 pair on this tree
set -u
R=$1; A=$2; shift 2
steps=${*:-kl s1 cset}
Q=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
H=/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5
E=$Q/fxw2/eng
NP=/home/prodrifterdk/.hermes/venvs/gguf-convert/bin/python
SHA=$(git -C $R rev-parse HEAD)
mkdir -p $A
for st in $steps; do
  case $st in
    kl) for m in ${FILES:-q8 iq2}; do
          specs=()
          for p in prose code chat spanish; do
            specs+=(--kl $p:$H/kl-$m-$p-cpu:$H/kl-$m-$p-vk:vulkan)
            for md in pg pc mx pg0; do specs+=(--kl $p:$H/kl-$m-$p-cpu:$E/kl-$m-$md-$p.logits.f32:$md); done
          done
          $NP $R/tools/qwen4exp_parity.py --out $A/kl-$m.full.json --engine-sha $SHA "${specs[@]}" > $A/kl-$m.txt 2>&1
          echo "kl $m rc=$?"; cat $A/kl-$m.txt
          python3 -c "
import json,sys
d=json.load(open('$A/kl-$m.full.json'))
for e in d['entries']:
    e.pop('kl_test_ref'); e.pop('kl_ref_test')
json.dump(d,open('$A/kl-$m.json','w'),indent=1)"
        done ;;
    s1) for m in q8 iq2; do
          if [ $m = q8 ]; then u1=$Q/s1-oracle-cpu-ub1; u5=$Q/s1-oracle-cpu-g32; else u1=$Q/s1-iq2xs-oracle-cpu-ub1; u5=$Q/s1-iq2xs-oracle-cpu-g32x; fi
          c=(sh1-a=$E/s1-$m-sh1-a.logits.f32 sh1-b=$E/s1-$m-sh1-b.logits.f32 sh0=$E/s1-$m-sh0.logits.f32)
          [ $m = iq2 ] && c+=(sh1-prof=$E/s1-iq2-sh1-prof.logits.f32)
          python3 -I $R/docs/benchmarks/parity/2026-11-24-fxw2/scripts/s1_share.py $A/s1-share-$m.json $m $u1 $u5 "${c[@]}"
        done ;;
    cset) for c in 8192 64; do echo "c$c $(python3 -c "import json;d=json.load(open('$E/cset-iq2-l1-ex-c$c.json'));print(d['positions'],d['sha256'][:16],'nonfinite',d['nonfinite'])")"; done
          python3 -c "
import json
a,b=(json.load(open('$E/cset-iq2-l1-ex-c%d.json'%c)) for c in (8192,64))
d=[i for i,(x,y) in enumerate(zip(a['rows'],b['rows'])) if x!=y]
print('positions differing', len(d), d[:5])" ;;
  esac
done
