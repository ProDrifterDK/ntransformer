#!/usr/bin/env python3
# GPU idle gaps in decode steps of a rocprofv3 kernel trace, grouped by (prev kernel -> next kernel).
# usage: gaps.py <kernel_trace.csv> [skip=8] [top=30]
import csv, sys, re
from collections import defaultdict
path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8
top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
NL = 48
rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r['Start_Timestamp']))
ks = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']) for r in rows]
topk = [i for i, k in enumerate(ks) if 'k_router_topk' in k[2]]
steps = len(topk) // NL
bounds = [topk[st * NL + NL - 1] for st in range(steps)]
lo = bounds[skip - 1] + 1
hi = bounds[steps - 1] + 1
n_tok = steps - 1 - skip + 1
def short(n):
    n = n.replace('(anonymous namespace)::', '')
    n = re.sub(r'\(.*', '', n); n = re.sub(r'^void ', '', n)
    n = re.sub(r'nt::(q4x|quant|moe)::', '', n)
    return n[:60]
g = defaultdict(lambda: [0.0, 0])
tot = 0.0
ce = None
for s, e, n in ks[lo:hi]:
    if ce is not None and s > ce[0]:
        gap = (s - ce[0]) / 1e3
        g[(ce[1], short(n))][0] += gap
        g[(ce[1], short(n))][1] += 1
        tot += gap
    if ce is None or e > ce[0]:
        ce = (e, short(n))
print(f'{n_tok} tokens, idle {tot / n_tok / 1e3:.2f} ms/token')
for (a, b), (t, c) in sorted(g.items(), key=lambda kv: -kv[1][0])[:top]:
    print(f'  {t / n_tok / 1e3:6.3f} ms/tok {c / n_tok:6.1f}/tok {t / c:7.1f} us  {a} -> {b}')
