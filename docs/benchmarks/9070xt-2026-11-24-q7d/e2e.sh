#!/bin/bash
# q7d E2E (q7c/e2e.sh shape): S1, 32 generated tokens, ionice idle, logits of every committed position,
# sha256. Batched verify windows (Q4X_VERIFY_BATCH=1, the default) must keep plain greedy's bits: in the
# single-lane gpu split every row is computed with the single-row arithmetic, so the logits file of an
# MTP run (drafts accepted and rejected, windows of T = 1..4) equals the plain run's byte for byte.
# Failure modes and the run that catches each:
#   a batched kernel whose row t differs from decode (column mixing, wrong GDN/attention row, a K6 slot
#     taken from another token, a union group with a wrong token/slot): iq2-mtp != iq2
#   a commit that does not undo the rejected rows the batched path wrote (KV cells, QSA ring, PLE
#     history rows, GDN replay inputs in win.qkv/z/beta/alpha, the hasher): iq2-mtp-wrong != iq2
#   the batched path leaking into the parity modes or the token-major fallback breaking:
#     iq2-act-mtp != 6016aeec..., q8-act-mtp != 12429824..., iq2-mtp-tm (Q4X_VERIFY_BATCH=0) != iq2
#   a vacuous pass (the batched path never ran): the stats line's "batched windows" count is 0
#   token-path prompt (Q4X_PREFILL=0) + batched windows: iq2-pf0-mtp != 53cb28b3d00dbe34
# Expected: iq2 = iq2-mtp = iq2-mtp-wrong = iq2-mtp-tm = 41473df51153cd29 (A2 merge check, batched
# prompt); iq2-pf0 = iq2-pf0-mtp = 53cb28b3d00dbe34; iq2-act(-mtp) 6016aeec93501ea8; q8-act(-mtp)
# 12429824f2e34af5.
# usage: e2e.sh <binary> <tag> [runs...]
set -u
bin=$1; tag=$2; shift 2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
O=$D/q7d; mkdir -p $O
P=$D/sset-prompts/s1.ids
ids=$(tr -d '[] \n' < $P)
H=/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf
runs=${*:-"iq2 iq2-mtp iq2-mtp-wrong iq2-mtp-tm iq2-pf0 iq2-pf0-mtp iq2-act-mtp q8-act-mtp"}
C="Q4X_VRAM_GB=8 Q4X_RAM_GB=5 Q4X_PROFILE=none Q4X_PROFILE_OUT=none Q4X_MISS_SPLIT=gpu"
MT="Q4X_MTP_HEAD=$H Q4X_MTP_DEPTH=3"
for r in $runs; do
  case $r in
    q8-act)             m=q8;  E="Q4X_ACT_Q8=1" ;;
    q8-act-mtp)         m=q8;  E="Q4X_ACT_Q8=1 $MT" ;;
    iq2-act)            m=iq2; E="Q4X_ACT_Q8=1" ;;
    iq2-act-mtp)        m=iq2; E="Q4X_ACT_Q8=1 $MT" ;;
    iq2)                m=iq2; E="" ;;
    iq2-mtp|iq2-mtp2)   m=iq2; E="$MT" ;;
    iq2-mtp-wrong)      m=iq2; E="$MT Q4X_MTP_TEST=wrong" ;;
    iq2-mtp-tm)         m=iq2; E="$MT Q4X_VERIFY_BATCH=0" ;;
    iq2-mtp-d4)         m=iq2; E="Q4X_MTP_HEAD=$H Q4X_MTP_DEPTH=4" ;;
    iq2-pf0)            m=iq2; E="Q4X_PREFILL=0" ;;
    iq2-pf0-mtp)        m=iq2; E="Q4X_PREFILL=0 $MT" ;;
    *) echo "unknown run $r"; continue ;;
  esac
  case $m in
    q8)  M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf ;;
    iq2) M=/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf ;;
  esac
  n=$tag-$r
  echo "$n start $(date +%T) loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  STAGE_MEM=16G bash /home/prodrifterdk/.hermes/workspaces/qwen38-engine/gpu-test-mem.sh q7d-$n 600 \
      /usr/bin/ionice -c 3 /usr/bin/env Q4X_IGNORE_EOS=1 $C $E \
      $bin -m $M --token-ids "$ids" -n 32 -t 0 -v --dump-logits $O/$n.logits.f32
  rc=$?
  echo "rc=$rc $r end $(date +%T)"
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7d-$n.err $O/$n.err 2>/dev/null
  cp /home/prodrifterdk/.hermes/workspaces/rocm-trial/stage-q7d-$n.out $O/$n.out 2>/dev/null
  [ $rc = 3 ] && { echo "ABORT present: stop"; exit 3; }
done
for r in $runs; do
  f=$O/$tag-$r.logits.f32
  [ -f $f ] || { echo "$r missing"; continue; }
  echo "$r $(sha256sum < $f | cut -c1-16) $(grep -o 'mtp: [0-9]* windows.*' $O/$tag-$r.err | tail -1) | $(grep -o '[0-9]* batched windows' $O/$tag-$r.err | tail -1) | $(grep -o 'generated ids: .*' $O/$tag-$r.err | tail -1 | cut -c1-80)"
done
