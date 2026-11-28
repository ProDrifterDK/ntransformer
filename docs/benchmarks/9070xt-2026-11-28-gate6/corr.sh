#!/bin/bash
# g8 (gate 6) correctness runbook on the merged binary (any time, through the GPU lock, ionice idle), its own unit:
#   systemd-run --user --unit g8-corr --collect -p MemoryMax=4G bash corr.sh [step...]
# Tree: feature/qwen4exp dd36ac8 + 55d5f7c (merge x7) + 87ac469 (merge y7); its src/tests equal y7's bcf4cb0
# (git diff feature/q4x-p3w7-y HEAD -- src tests include CMakeLists.txt: empty). Frozen binary dumps/g8/ntransformer-g8.
# g6's run-all.sh correctness steps, with wave 7's lane checks instead of wave 6's:
#   ctest    ctest -R "test_q4x|test_moe|test_quant" on HIP (the merged tree's build-hip)
#   lanes    each lane's own correctness acceptance on the merged binary, unchanged scripts:
#              x7 acc.sh (C1 parity, C2 IQ2_XS default S1/P512, C4 Q8_0 default, C5 Q4X_READERS=16 and the traces
#              give the 32-reader bytes; then its ctest run on build-hip),
#              y7 acc.sh (C1, C2, C4, C5 read path: Q4X_PREFETCH=0 / INFLIGHT=0 / READ_CHUNK_KB=0 give the default
#              bytes; parity with prefetch off = parity)
#   accept   g6's accept.sh A1-A15, every recorded sha unchanged (wave 7 claims no default-bit change)
#   kl       kl.sh run gate par (both files, gate budgets) + score: KL(ours || CPU) vs Vulkan; the logits files
#            must be byte-identical to g6's (dumps/g6/kl/SHA256.txt), since the exact default's bits did not move
#   mtpdiv   post.sh mtpdiv (MTP exactness in the default mode, S1/S2/P512)
#   serve    s6's serve E2E (serve-e2e.sh) + fnvcmp.py against s6's run-v1 bytes
#   det      det's acc.sh: 6 cycles x {IQ2_XS, Q8_0} x {MTP off, depth 3}, VRAM hog 0..600 MB; analyze.py
# exit 3: ABORT present (never touched).
set -u
H=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$H/../../.." && pwd)
E=/home/prodrifterdk/.hermes/workspaces/qwen38-engine
O=$E/dumps/g8; mkdir -p $O
BIN=$O/ntransformer-g8
WANT=9da8305d545dee603bd3b0998d46aecca41ca7f05e9d36db512b2b7e1a3e73c1
DS=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/det/attempts/attempt-0001/outputs/scripts
[ "$(sha256sum < $BIN | cut -d' ' -f1)" = $WANT ] || { echo "binary sha mismatch"; exit 2; }
steps=${*:-"ctest lanes accept kl mtpdiv serve det"}
while [ -f /home/prodrifterdk/.hermes/workspaces/rocm-trial/ABORT ]; do sleep 30; done
echo "$(date '+%F %T') binary $(sha256sum < $BIN | cut -c1-16); HEAD $(git -C $R rev-parse --short HEAD)"
stop() { [ "$1" = 3 ] && { echo "$(date +%T) ABORT present: stop"; exit 3; }; }
for st in $steps; do
  echo "=== $(date '+%F %T') $st"
  case $st in
    ctest) bash $E/gpu-test.sh g8-ctest 890 /usr/bin/ctest \
             --test-dir $R/build-hip -R "test_q4x|test_moe|test_quant" --output-on-failure > $O/ctest.log 2>&1
           rc=$?; cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-g8-ctest.out $O/ctest.out 2>/dev/null
           echo "ctest rc=$rc"; tail -4 $O/ctest.out; stop $rc ;;
    lanes) ACC_O=$O/acc-x7 bash $R/docs/benchmarks/9070xt-2026-11-28-x7/acc.sh $BIN $R > $O/acc-x7.out 2>&1; rc=$?
           grep -E 'CHECK|ctest rc|tests passed' $O/acc-x7.out; stop $rc
           bash $R/docs/benchmarks/9070xt-2026-11-28-y7/acc.sh $BIN $O/acc-y7 > $O/acc-y7.out 2>&1; rc=$?
           grep CHECK $O/acc-y7.out; stop $rc ;;
    accept) bash $H/accept.sh $BIN > $O/accept.out 2>&1; rc=$?; grep CHECK $O/accept.out; stop $rc ;;
    kl)    bash $H/kl.sh $BIN run gate par > $O/kl.out 2>&1; rc=$?; cat $O/kl.out; stop $rc
           ( cd $O/kl && sha256sum kl-*.logits.f32 > SHA256.txt )
           python3 -I -c "
import sys
a = dict(l.split()[::-1] for l in open(sys.argv[1]) if l.strip())
b = dict(l.split()[::-1] for l in open(sys.argv[2]) if l.strip())
same = [k for k in a if b.get(k) == a[k]]
print('kl logits byte-identical to g6:', len(same), 'of', len(a), 'missing in g6:', [k for k in a if k not in b],
      'different:', [k for k in a if k in b and b[k] != a[k]])" $O/kl/SHA256.txt $E/dumps/g6/kl/SHA256.txt
           systemd-run --user --scope -q -p MemoryHigh=6G -p MemoryMax=8G -p MemorySwapMax=0 -- nice -n 10 \
             bash $H/kl.sh $R score $H > $O/kl-score.out 2>&1; grep -E 'set:|rc=' $O/kl-score.out
           rm -f $O/kl/kl-*.logits.f32 ;;
    mtpdiv) BIN=$BIN bash $H/post.sh mtpdiv > $O/mtpdiv.out 2>&1; rc=$?; cat $O/mtpdiv.out; stop $rc ;;
    serve) bash $H/serve-e2e.sh v1 $BIN > $O/serve.out 2>&1; rc=$?; cat $O/serve-v1/driver.log; tail -1 $O/serve-v1/fnvcmp.out
           stop $rc ;;
    det)   for c in 0 1 2 3 4 5; do   # one cycle (4 sessions) at a time, each after the RAM guard
             bash $H/memwait.sh 13.5
             LOG=$E/dumps/det/g8-sessions.jsonl bash $DS/acc.sh $BIN g8acc $c >> $O/det-acc.out 2>&1; rc=$?; stop $rc
           done; tail -4 $O/det-acc.out
           python3 -I $DS/analyze.py $E/dumps/det/g8-sessions.jsonl $O/det-determinism.json \
             g8acc-iq-off- g8acc-iq-on- g8acc-q8-off- g8acc-q8-on- > $O/det-analyze.out 2>&1
           tail -12 $O/det-analyze.out ;;
    *) echo "unknown step $st" ;;
  esac
done
echo "$(date '+%F %T') corr done"
