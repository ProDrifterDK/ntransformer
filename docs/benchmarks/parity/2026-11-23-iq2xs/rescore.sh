#!/bin/bash
# IQ2_XS per-file parity profile: the oracle's own disagreement (S1, -ub 512 vs -ub 1) and Q2's S1
# artifact rescored under it. CPU only. usage: rescore.sh <repo> <outdir>
set -u
R=$1; O=$2
D=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps
A=$D/s1-iq2xs-oracle-cpu-g32x; B=$D/s1-iq2xs-oracle-cpu-ub1
mkdir -p $O
# 1. the oracle against itself (free-running, parity column, rechunked): drift, router counts, layer-1 GEMV
python3 tools/qwen4exp_compare.py $A $B --act-q8 --free --rechunk --profile q8_0 -q --json $O/oracle-self-ub512-vs-ub1.json > $O/oracle-self-ub512-vs-ub1.txt
# 2. S-set self-disagreement floor
python3 - $R $A $B > $O/oracle-self-floor.json <<'EOF'
import json, sys
sys.path.insert(0, sys.argv[1] + '/tools')
import qwen4exp_parity as p
e = p.oracle_self([f's1:{sys.argv[2]}:{sys.argv[3]}:ub512-vs-ub1'])
print(json.dumps({'oracle_self_agreement': [{k: v for k, v in x.items() if k not in ('ref_gen', 'other_gen')} for x in e],
                  'self_disagreement_floor': p.self_floor(e)}, indent=1))
EOF
# 3. Q2's forced and free runs under the iq2_xs profile (auto from the manifest)
python3 tools/qwen4exp_compare.py $A $D/s1-iq2-q2-fq1 --act-q8 --rechunk -q --json $O/q2-forced-iq2xs-profile.json > $O/q2-forced-iq2xs-profile.txt; echo "forced rc=$?"
python3 tools/qwen4exp_compare.py $A $D/s1-iq2-q2-fr1 --act-q8 --free -q --json $O/q2-free-iq2xs-profile.json > $O/q2-free-iq2xs-profile.txt; echo "free rc=$?"
# 4. tokens, with the producing engine commit (Q2's build 95bff22)
python3 tools/qwen4exp_parity.py --out $O/s1-iq2xs-token-parity.json --mode Q4X_ACT_Q8=1 --profile auto \
    --engine-sha 95bff223f455463c55d15f6831ae161e81bf6868 \
    --run s1:$A:$D/s1-iq2-q2-fr1.logits.f32:$D/s1-iq2-q2-fr2.logits.f32; echo "tokens rc=$?"
tail -4 $O/q2-forced-iq2xs-profile.txt; tail -5 $O/q2-free-iq2xs-profile.txt
