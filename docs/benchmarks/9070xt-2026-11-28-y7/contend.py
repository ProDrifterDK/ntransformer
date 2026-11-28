#!/usr/bin/env python3
"""Lane y7: do in-flight prefetch reads slow the decode's demand batches? (Q4X_READ_TRACE of a prof.sh session)

For each decode-sized demand batch (reads.py's rule): latency (last end - first submit), its MB, and the prefetch
requests in flight at its first submit (submitted before, ending after). Prints latency / MB-rate split by that count,
and the share of prefetch bytes still in flight or queued at a demand submit.
usage: contend.py <dumps/y7/name>
"""
import bisect
import statistics as stt
import sys

GAP, MAXREQ = 200_000, 40


def main():
    base = sys.argv[1]
    rec = []
    for line in open(base + '.reads.tsv'):
        f = line.split()
        rec.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4])))
    rec.sort()
    dem = [r for r in rec if r[4] == 0]
    pf = sorted((r for r in rec if r[4] == 2), key=lambda r: r[0])
    batches, cur = [], []
    for r in dem:
        if cur and r[0] - cur[-1][0] > GAP:
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)
    dec = [b for b in batches if len(b) <= MAXREQ]
    pfs = [r[0] for r in pf]
    rows = {}
    for b in dec:
        t = b[0][0]
        i = bisect.bisect_left(pfs, t)
        # prefetch requests submitted before t that end after t (scan back a bounded window)
        n = 0
        mbq = 0
        for r in pf[max(0, i - 64):i]:
            if r[2] > t:
                n += 1
                if r[1] > t:
                    mbq += r[3]
        lat = (max(x[2] for x in b) - t) / 1e3
        mb = sum(x[3] for x in b) / 1e6
        k = min(n, 6)
        rows.setdefault(k, []).append((lat, mb, mbq / 1e6))
    print('prefetch in flight at demand submit -> batches, median latency us, median MB, MB/ms, median queued pf MB')
    for k in sorted(rows):
        v = rows[k]
        lat = stt.median(x[0] for x in v)
        mb = stt.median(x[1] for x in v)
        print(f'  {k}{"+" if k == 6 else " "} -> {len(v):6d} {lat:7.0f} {mb:6.2f} {mb / (lat / 1e3):5.2f} {stt.median(x[2] for x in v):5.2f}')
    one = [x for k in rows for x in rows[k] if 1.4 < x[1] < 1.6]
    for k in sorted(rows):
        v = [x[0] for x in rows[k] if 1.4 < x[1] < 1.6]
        if v:
            print(f'  one-expert batches (1.4-1.6 MB), pf in flight {k}: n {len(v)} median {stt.median(v):.0f} us')


if __name__ == '__main__':
    main()
