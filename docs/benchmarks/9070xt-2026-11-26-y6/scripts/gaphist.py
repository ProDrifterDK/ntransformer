#!/usr/bin/env python3
# Histogram of GPU idle gaps between consecutive kernels in decode steps (rocprofv3 kernel trace).
# usage: gaphist.py <kernel_trace.csv> [skip=8]
import csv, sys
path = sys.argv[1]; skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8
NL = 48
rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r['Start_Timestamp']))
ks = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']) for r in rows]
topk = [i for i, k in enumerate(ks) if 'k_router_topk' in k[2]]
steps = len(topk) // NL
bounds = [topk[st * NL + NL - 1] for st in range(steps)]
lo = bounds[skip - 1] + 1; hi = bounds[steps - 1] + 1; n_tok = steps - skip
edges = [0, 2, 3, 4, 5, 6, 8, 12, 20, 50, 100, 1e12]
cnt = [0] * (len(edges) - 1); tot = [0.0] * (len(edges) - 1)
ce = None; busy = 0.0
for s, e, n in ks[lo:hi]:
    busy += (e - s) / 1e3
    if ce is not None and s > ce:
        g = (s - ce) / 1e3
        for b in range(len(edges) - 1):
            if edges[b] <= g < edges[b + 1]:
                cnt[b] += 1; tot[b] += g; break
    ce = e if ce is None else max(ce, e)
print(f'{n_tok} tokens, {(hi - lo) / n_tok:.0f} kernels/token, busy {busy / n_tok / 1e3:.2f} ms/token')
for b in range(len(edges) - 1):
    print(f'  gap [{edges[b]:>4}, {edges[b + 1]:>6}) us: {cnt[b] / n_tok:7.1f}/token {tot[b] / n_tok / 1e3:6.2f} ms/token')
