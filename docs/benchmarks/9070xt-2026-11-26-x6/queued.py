#!/usr/bin/env python3
"""Lane x6: how much of the predicted stream is still queued when its layer's router ids arrive.
The stream for layer l + 1 is submitted right after layer l's reads issue (trace mark b of layer l); a read of
that burst (priority 2, submitted within 3 ms before mark b(l)) that starts after the router mark r(l + 1) could
still be cancelled or reordered once the real routing is known. usage: queued.py <dumps/x6/name>
"""
import re
import sys

base = sys.argv[1]
chunks, cur = [], None
for line in open(base + '.err', errors='replace'):
    m = re.search(r'prefill trace start (\d+) ns.*routed (\d+) of (\d+)', line)
    if m:
        cur = {'start': int(m.group(1)), 'used': int(m.group(2)), 'total': int(m.group(3)), 'L': []}
        continue
    m = re.search(r'prefill trace l (\d+) host ([\d. -]+) gpu', line)
    if m and cur is not None:
        cur['L'].append([float(x) for x in m.group(2).split()])
    m = re.search(r'prefill chunk (\d+) tokens', line)
    if m and cur is not None:
        if int(m.group(1)) == 512:
            chunks.append(cur)
        cur = None
c = chunks[-1]
t0, L = c['start'], c['L']
reads = []
for line in open(base + '.reads.tsv'):
    f = line.split()
    ts, tb = (int(f[0]) - t0) / 1e6, (int(f[1]) - t0) / 1e6
    if -1 < ts < L[-1][4] + 1:
        reads.append((ts, tb, int(f[3]), int(f[4])))
tot = late = 0
tot_b = late_b = 0
for l in range(len(L) - 1):
    b, r_next = L[l][2], L[l + 1][1]
    for ts, tb, n, pr in reads:
        if pr == 2 and b - 3.0 <= ts <= b + 0.5:
            tot += 1
            tot_b += n
            if tb > r_next:
                late += 1
                late_b += n
print('predicted stream: %d of %d reads routed (%.1f %% wasted)' % (c['used'], c['total'], 100 - 100.0 * c['used'] / c['total']))
print('stream requests %d (%.2f GB); still queued at the next router readback: %d (%.2f GB, %.1f %%)' %
      (tot, tot_b / 1e9, late, late_b / 1e9, 100.0 * late_b / max(1, tot_b)))
print('cancellable waste if mispredictions are spread evenly: ~%.2f GB' %
      (late_b / 1e9 * (1 - c['used'] / c['total'])))
