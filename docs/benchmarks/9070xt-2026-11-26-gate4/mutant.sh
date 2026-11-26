#!/bin/bash
# g6: the merge resolution's mutants. The conflict in q4x_prefill.h hc_mix joined y6's mix_dense (Q4X_HC_Q8's Q8_0
# down/up and BF16 inject rows through the FP16 GEMM) with s6's inj_type() (the UD-Q4_K_XL file's own-type inject
# rows). Each mutant drops one side; both were built from a `git archive HEAD` copy in scratch, never in the worktree
# (the worktree's build-hip stayed the frozen binary's, 2e21ae50c1e94973). Both are bounds-safe: M1 reads F32 inject
# rows as Q8_0 (fewer bytes than the tensor), M2 routes to the q8_0-activation GEMM d9228f3 used.
#   M1 dumps/g6/ntransformer-mut1: inject rows typed `inject_bf16 ? BF16 : type` (y6's side, no inj_type())
#      caught by: serve-e2e.sh + fnvcmp.py (s6's request bytes on the UD-Q4_K_XL file) -> some fnv differs
#   M2 dumps/g6/ntransformer-mut2: mix_dense never takes the FP16 GEMM (s6's side, plain dense())
#      caught by: accept.sh A13 (Q4X_HC_Q8 S1 / P512 logits = y6's binary: 27b0483e41581e96 / eb9950bf658015e7)
# usage: mutant.sh [m1] [m2]
set -u
H=$(cd "$(dirname "$0")" && pwd)
G=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6
for m in ${*:-m1 m2}; do
  case $m in
    m1) bash $H/serve-e2e.sh mut1 $G/ntransformer-mut1 > /dev/null 2>&1
        r=$(tail -1 $G/serve-mut1/fnvcmp.out)
        echo "M1 serve fnvcmp: $r"
        echo "$r" | grep -q '"ok": false' && echo "MUTANT M1: caught" || echo "MUTANT M1: NOT caught" ;;
    m2) O=$G/acc-mut2; mkdir -p $O
        IQ=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
        for pr in S1:/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/sset-prompts/s1.ids:32:27b0483e41581e96 \
                  P512:$G/acc/p512.ids:1:eb9950bf658015e7; do
          IFS=: read n f k want <<< "$pr"
          bash $H/memwait.sh 9.5
          STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh g6-mut2-$n 900 \
            /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 Q4X_RAM_GB=5 Q4X_DEVICE_MAX_GB=14.45 Q4X_PROFILE=none \
            Q4X_PROFILE_OUT=none Q4X_VRAM_GB=8 Q4X_HC_Q8=1 $G/ntransformer-mut2 -m $IQ --token-ids "$(tr -d '[] \n' < $f)" \
            -n $k -c 4096 -t 0 -v --dump-logits $O/hcq8-$n.logits.f32 > /dev/null
          rc=$?; [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
          got=$(sha256sum < $O/hcq8-$n.logits.f32 | cut -c1-16); rm -f $O/hcq8-$n.logits.f32
          echo "M2 hcq8-$n rc=$rc sha=$got (merged $want)"
          [ "$got" != "$want" ] && echo "MUTANT M2 A13 $n: caught" || echo "MUTANT M2 A13 $n: NOT caught"
        done ;;
  esac
done
