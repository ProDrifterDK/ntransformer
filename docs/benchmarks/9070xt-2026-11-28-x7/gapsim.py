#!/usr/bin/env python3
"""Lane x7: requests and bytes of the last P512 chunk's file reads if merged reads also spanned gaps of up to G
unread experts (one submit call = a layer's predicted stream (P) or its demand set (N), as the engine submits them).
Part sizes are IQ2_XS's (gate/up 516 KiB, down 456 KiB; every part tensor is contiguous over the expert ids, merge
cap 4 MiB). usage: gapsim.py <dumps/x7/name>
"""
import re
import sys

PARTS = [528384, 528384, 466944]
CAP = 4 << 20
lines = open(sys.argv[1] + '.err', errors='replace').read().split('\n')
idx = [i for i, l in enumerate(lines) if 'prefill chunk 512' in l][-1]
d = {}
for l in lines[idx - 110: idx + 110]:
    m = re.search(r'prefill trace union (\d+)(.*)', l)
    if m:
        d[int(m.group(1))] = m.group(2)
sets = []
for l in range(48):
    p, n = [], []
    for t in d.get(l, '').split():
        m = re.match(r'(\d+)([VPRN])(\d+)', t)
        if m and m.group(2) in 'PN':
            (p if m.group(2) == 'P' else n).append(int(m.group(1)))
    sets += [sorted(p), sorted(n)]
for G in range(0, 5):
    reqs = 0
    by = 0
    useful = 0
    sizes = []
    for ids in sets:
        if not ids:
            continue
        for part in PARTS:
            run_s = ids[0]
            run_e = ids[0]
            for e in ids[1:] + [None]:
                if e is not None and e - run_e - 1 <= G and (e - run_s + 1) * part <= CAP:
                    run_e = e
                    continue
                reqs += 1
                sizes.append((run_e - run_s + 1) * part)
                by += (run_e - run_s + 1) * part
                if e is not None:
                    run_s = run_e = e
        useful += len(ids) * sum(PARTS)
    sizes.sort()
    print(f'gap <= {G} experts: {reqs} requests, {by/1e9:.2f} GB ({by/useful-1:+.1%} vs needed {useful/1e9:.2f}), '
          f'mean {by/reqs/1024:.0f} KiB, median {sizes[len(sizes)//2]/1024:.0f} KiB')
