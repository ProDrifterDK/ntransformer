#!/usr/bin/env python3
# GPU idle gaps inside decode steps of a rocprofv3 kernel trace, by the kernel that ends before
# the gap (prev) -> the kernel that starts after it (next). A step = 48 k_router_topk launches.
# usage: gaps.py <kernel_trace.csv> [skip=8] [top=30]
import csv, sys, re
from collections import defaultdict
path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8
top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
NL = 48
rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r['Start_Timestamp']))
def short(n):
    n = n.replace('(anonymous namespace)::', '')
    n = re.sub(r'\(.*', '', n); n = re.sub(r'^void ', '', n)
    n = re.sub(r'nt::(quant|q4x|moe|ds41)::', '', n)
    return n[:60]
ks = [(int(r['Start_Timestamp']), int(r['End_Timestamp']), short(r['Kernel_Name'])) for r in rows]
topk = [i for i, k in enumerate(ks) if 'k_router_topk' in k[2]]
steps = len(topk) // NL
bounds = [topk[st * NL + NL - 1] for st in range(steps)]
lo = bounds[skip - 1] + 1
hi = bounds[steps - 1] + 1
n_tok = steps - 1 - skip + 1
g = defaultdict(lambda: [0.0, 0])
tot_gap = 0.0; tot_busy = 0.0
hist = defaultdict(lambda: [0.0, 0])
for i in range(lo, hi):
    s, e, n = ks[i]
    tot_busy += (e - s)
    if i + 1 < hi:
        gap = ks[i + 1][0] - e
        if gap > 0:
            tot_gap += gap
            g[(n, ks[i + 1][2])][0] += gap
            g[(n, ks[i + 1][2])][1] += 1
            b = '<1us' if gap < 1000 else '<3us' if gap < 3000 else '<10us' if gap < 10000 else '<50us' if gap < 50000 else '>=50us'
            hist[b][0] += gap; hist[b][1] += 1
print(f'{n_tok} tokens: busy {tot_busy/n_tok/1e6:.2f} ms/token, gaps {tot_gap/n_tok/1e6:.2f} ms/token, kernels {(hi-lo)/n_tok:.0f}/token')
for b in ['<1us', '<3us', '<10us', '<50us', '>=50us']:
    if b in hist: print(f'  gap {b:7s}: {hist[b][0]/n_tok/1e6:6.2f} ms/token {hist[b][1]/n_tok:7.1f}/token')
for (a, b), (t, c) in sorted(g.items(), key=lambda kv: -kv[1][0])[:top]:
    print(f'  {t/n_tok/1e6:6.3f} ms/token {c/n_tok:6.1f}/token {t/c/1e3:7.1f} us  {a} -> {b}')
