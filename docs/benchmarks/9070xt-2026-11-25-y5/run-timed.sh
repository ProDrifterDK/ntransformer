#!/bin/bash
# y5's timed A/B, ready to run in a clean window (both scripts wait for qwen38-engine/CLEAN_BOX). Run it as its own
# unit, e.g.  systemd-run --user --unit g5-y5timed --collect -p MemoryMax=3G bash run-timed.sh
# Frozen binaries (dumps/y5/bin):
#   ntransformer-q11      14032151252767fa  ca1eb4f (Q11's gate binary)
#   ntransformer-d0616d2  dfb06aa02777882d  d0616d2 (Q12's gate binary)
#   ntransformer-y5v6     42e417f2f0790e8f  this lane (da91217; 1dbf26b docs only)
# t1: 6 cycles, order flipped per cycle, arms q11 / d06 / y5 (defaults, no head) / y5op (head given, the planner's
#     MTP choice) / sa (Strata (a), IQ2_XS + MTP) at Strata's budgets (sess.sh). About 15 min per cycle.
#     Rows it answers: decode y5 vs q11 and vs d06 (det's A/B), y5op vs sa (planner MTP >= 1.0x (a)), y5op vs y5
#     (MTP choice never below plain), and the work part (work_ms) of y5 vs Q3's 22 ms.
# t2: 4 cycles, the same-text engine A/B (q11s = Q11 binary at share 0, y5o = y5 with Q11's share-0 prefill bits;
#     identical bits, so the decode difference is the engines', not the generated text). About 5 min per cycle.
# Then t1sum.py writes dumps/y5/t1sum.json (t2's sessions are named t2-*; show.py 't2-*' lists them).
set -u
H=$(cd "$(dirname "$0")" && pwd)
O=/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5
bash $H/t1.sh $O/bin/ntransformer-y5v6 1 2 3 4 5 6 > $O/t1.log 2>&1 || exit $?
bash $H/t2.sh $O/bin/ntransformer-y5v6 1 2 3 4 > $O/t2.log 2>&1 || exit $?
python3 -I $H/t1sum.py $O/t1sum.json > /dev/null
python3 -I $H/show.py 't2-*' > $O/t2-show.txt
