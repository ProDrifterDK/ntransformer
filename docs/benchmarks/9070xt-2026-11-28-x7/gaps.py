#!/usr/bin/env python3
"""Lane x7: where the drive idles and how deep the queue is inside the last 512-token prefill chunk of a prof.sh
session. Reads <name>.err (Q4X_PREFILL_TRACE layer marks) and <name>.reads.tsv (Q4X_READ_TRACE). Prints each idle gap
(>= 0.2 ms with no read in flight) with its layer and host phase, the in-flight histogram, GB/s by in-flight depth,
and bytes by priority. usage: gaps.py <dumps/x7/name>
"""
import re
import sys
from collections import defaultdict

base = sys.argv[1]
chunks = []
cur = None
for line in open(base + '.err', errors='replace'):
    m = re.search(r'prefill trace start (\d+) ns', line)
    if m:
        cur = {'start': int(m.group(1)), 'layers': []}
        chunks.append(cur)
        continue
    m = re.search(r'prefill trace l (\d+) host ([\d. -]+) gpu ([\d. -]+)', line)
    if m and cur is not None:
        cur['layers'].append((int(m.group(1)), [float(x) for x in m.group(2).split()]))
    m = re.search(r'prefill chunk (\d+) tokens at \d+: ([\d.]+) s', line)
    if m and cur is not None:
        cur['T'] = int(m.group(1))
        cur['wall'] = float(m.group(2))
ch = [c for c in chunks if c.get('T') == 512][-1]
t0 = ch['start']
t1 = t0 + int(ch['wall'] * 1e9)
reads = []
for line in open(base + '.reads.tsv'):
    s, a, e, n, p, pc = line.split()
    s, a, e, n = int(s), int(a), int(e), int(n)
    if e < t0 or a > t1:
        continue
    reads.append((a, e, n, int(p), int(pc), s))
ev = []
for a, e, *_ in reads:
    ev.append((max(a, t0), 1))
    ev.append((min(e, t1), -1))
ev.sort()
depth = 0
last = t0
hist = defaultdict(float)
gaps = []
for t, d in ev:
    if t > last:
        hist[depth] += (t - last) / 1e6
        if depth == 0 and t - last >= 2e5:
            gaps.append((last, t))
    depth += d
    last = t
if t1 > last:
    hist[depth] += (t1 - last) / 1e6
    if t1 - last >= 2e5:
        gaps.append((last, t1))


def where(t):
    ms = (t - t0) / 1e6
    for l, h in ch['layers']:
        # host marks: layer start, ids read, reads issued, last launch, layer end (ms since chunk start)
        if h[0] <= ms <= h[4] + 1e-6:
            ph = ['router_wait', 'issue', 'expert_loop', 'end'][max(0, min(3, sum(ms >= x for x in h[1:4])))]
            return f'l{l} {ph}'
    return 'outside layers'


print(f"chunk {ch['wall']*1e3:.1f} ms, {len(reads)} reads, {sum(r[2] for r in reads)/1e9:.2f} GB")
print('idle gaps (ms since chunk start, length, where):')
for a, b in gaps:
    print(f'  {(a-t0)/1e6:8.1f} {(b-a)/1e6:7.1f}  {where(a)}')
print('in-flight histogram (depth: ms):', {k: round(v, 1) for k, v in sorted(hist.items())})
byp = defaultdict(lambda: [0, 0])
for a, e, n, p, pc, s in reads:
    byp[p][0] += 1
    byp[p][1] += n
print('by priority (0 demand, 1 PLE, 2 prefetch):', {k: (v[0], round(v[1] / 1e9, 2)) for k, v in sorted(byp.items())})
sz = defaultdict(lambda: [0, 0.0, 0])
for a, e, n, p, pc, s in reads:
    k = 'single' if pc == 0 else 'merged'
    sz[k][0] += 1
    sz[k][1] += (e - a) / 1e6
    sz[k][2] += n
for k, v in sz.items():
    print(f'{k}: n {v[0]} mean {v[2]/v[0]/1024:.0f} KiB, mean service {v[1]/v[0]:.2f} ms, {v[2]/1e9:.2f} GB')
