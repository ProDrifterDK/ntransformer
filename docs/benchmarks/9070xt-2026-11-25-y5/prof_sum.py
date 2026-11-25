#!/usr/bin/env python3
# GPU time per decode token by kernel group from a rocprofv3 kernel trace (decode steps only:
# steps after the first `skip`, a step = 48 k_router_topk launches), plus the BF16 GEMV by rows and
# the step's wall time on the GPU timeline (first kernel start -> last kernel end) and its idle part.
# usage: prof_sum.py <kernel_trace.csv> [skip=8] [top=25]
import csv, sys, re, statistics as S
from collections import defaultdict
path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8
top = int(sys.argv[3]) if len(sys.argv) > 3 else 25
NL = 48
rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r['Start_Timestamp']))
ks = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name'], int(r.get('Grid_Size_X') or r.get('Grid_Size') or 0),
       int(r.get('Workgroup_Size_X') or r.get('Workgroup_Size') or 0)) for r in rows]
topk = [i for i, k in enumerate(ks) if 'k_router_topk' in k[2]]
steps = len(topk) // NL
# decode step st spans from just after the last top-k of step st-1 to the last top-k of step st (+ its tail)
bounds = [topk[st * NL + NL - 1] for st in range(steps)]
lo = bounds[skip - 1] + 1
hi = len(ks) if steps == skip else bounds[steps - 1] + 1
n_tok = steps - skip
def short(name):
    n = name.replace('(anonymous namespace)::', '')
    n = re.sub(r'\(.*', '', n)
    n = re.sub(r'^void ', '', n)
    return n[:110]
g = defaultdict(lambda: [0.0, 0])
bf = defaultdict(lambda: [0.0, 0])
for s, e, n, gx, wx in ks[lo:hi]:
    k = short(n)
    g[k][0] += (e - s) / 1e3
    g[k][1] += 1
    if 'k_bf16_gemv' in n:
        rows_ = gx // max(wx, 1) if 'staged<1>' in n or 'stagedILi1' in n else (gx // max(wx, 1)) * 8 if 'staged' in n else gx // 32
        bf[(short(n), rows_)][0] += (e - s) / 1e3
        bf[(short(n), rows_)][1] += 1
busy = sum(v[0] for v in g.values()) / n_tok / 1e3
# per-step GPU wall (first kernel start to last end) and idle
walls, idles = [], []
for st in range(skip, steps):
    a = bounds[st - 1] + 1
    b = bounds[st] + 1 if st < steps - 1 else len(ks)
    seg = ks[a:b]
    if not seg: continue
    w = (max(e for _, e, *_ in seg) - min(s for s, *_ in seg)) / 1e6
    iv = sorted((s, e) for s, e, *_ in seg)
    bsy, cs, ce = 0, None, None
    for s, e in iv:
        if ce is None or s > ce:
            if ce is not None: bsy += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None: bsy += ce - cs
    walls.append(w); idles.append(w - bsy / 1e6)
print(f'{path}: {n_tok} decode tokens (steps {skip}..{steps - 1}), {(hi - lo) / n_tok:.0f} kernels/token, '
      f'GPU busy {busy:.2f} ms/token; GPU-timeline step wall median {S.median(walls):.2f} ms, idle median {S.median(idles):.2f} ms')
for k, (t, c) in sorted(g.items(), key=lambda kv: -kv[1][0])[:top]:
    print(f'  {t / n_tok / 1e3:7.3f} ms/token {c / n_tok:7.1f}/token {t / c:8.1f} us  {k}')
print('BF16 GEMV by kernel and output rows (ms/token, calls/token, mean us):')
for (k, r), (t, c) in sorted(bf.items(), key=lambda kv: -kv[1][0]):
    print(f'  rows {r:6d}: {t / n_tok / 1e3:6.3f} ms/token {c / n_tok:6.1f}/token {t / c:7.1f} us  {k}')
