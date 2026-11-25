#!/bin/bash
# Q12 attribution, non-gating, one session per variant (gate.sh's ob / oc arms, the gate budgets, same desktop
# state as the gate's last cycles), to split the changes against Q11:
#   131 Q4X_PREFILL_CPU_SHARE=1 (det's R1 default 0 vs Q11's 1)    132 Q4X_PREFILL_PREDICT=0 (pfx's stream)
#   133 Q4X_READERS=16 (pfx's reader default reaches only the planner; the engine keeps 6)
#   134 Q11's binary (kl8 outputs/bin/base, 14032151252767fa = Q11's gate binary), Q11's own defaults
# Sessions go to sessions-attrib.jsonl. BIN carries the variable through /usr/bin/env (gate.sh splits $BIN).
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/q12
G=$O/ntransformer-gate2
B=/home/prodrifterdk/.hermes/workspaces/fanout/qwen4exp-p3w4-20261125/kl8/attempts/attempt-0001/outputs/bin/base/ntransformer
export LOG=$O/sessions-attrib.jsonl
for v in "131:/usr/bin/env Q4X_PREFILL_CPU_SHARE=1 $G" "132:/usr/bin/env Q4X_PREFILL_PREDICT=0 $G" \
         "133:/usr/bin/env Q4X_READERS=16 $G" "134:$B"; do
  c=${v%%:*}
  BIN=${v#*:} bash $H/gate.sh $c ob oc || exit $?
done
# 135: the planner's MTP choice on this tree (head given, depth unset), to check the gate's op = ob reading
BIN=$G bash $H/gate.sh 135 op || exit $?
