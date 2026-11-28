#!/usr/bin/env python3
"""Lane y7: decode read batches from a Q4X_READ_TRACE file (prof.sh <name>.reads.tsv).

Trace columns: t_submit t_start t_end (steady_clock ns), bytes, prio (0 demand / 1 PLE / 2 prefetch), merged pieces.
Demand requests submitted within GAP ns of the previous one form one batch (one begin_layer). Batches of at most
MAXREQ requests are decode batches (a prompt's layer submits hundreds). Steps are cut at the step log's
t_end_ns column when present (q4x_forward.cpp, y7), else not.
Per batch: latency = last end - first submit (what the layer can wait at most), queue = start - submit,
service = end - start, in-flight requests of any priority at the batch's submit.
usage: reads.py <dumps/y7/name> [--from-ns T0] [--to-ns T1]
"""
import statistics as stt
import sys

GAP = 200_000
MAXREQ = 40


def pct(v, p):
    if not v:
        return float('nan')
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    base = sys.argv[1]
    a = sys.argv[2:]
    t0 = int(a[a.index('--from-ns') + 1]) if '--from-ns' in a else 0
    t1 = int(a[a.index('--to-ns') + 1]) if '--to-ns' in a else 1 << 62
    rec = []
    for line in open(base + '.reads.tsv'):
        f = line.split()
        ts, tb, te, n, pr, pc = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5])
        if t0 <= ts <= t1:
            rec.append((ts, tb, te, n, pr, pc))
    rec.sort()
    dem = [r for r in rec if r[4] == 0]
    batches, cur = [], []
    for r in dem:
        if cur and r[0] - cur[-1][0] > GAP:
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)
    dec = [b for b in batches if len(b) <= MAXREQ]
    lat = [(max(x[2] for x in b) - b[0][0]) / 1e3 for b in dec]
    q = [(x[1] - x[0]) / 1e3 for b in dec for x in b]
    sv = [(x[2] - x[1]) / 1e3 for b in dec for x in b]
    sz = [x[3] for b in dec for x in b]
    nreq = [len(b) for b in dec]
    mb = [sum(x[3] for x in b) / 1e6 for b in dec]
    # requests of any priority in flight (submitted, not ended) at each decode batch's first submit
    starts = sorted(r[0] for r in rec)
    import bisect
    ends = sorted(r[2] for r in rec)
    infl = [bisect.bisect_right(starts, b[0][0] - 1) - bisect.bisect_right(ends, b[0][0]) for b in dec]
    pf = [r for r in rec if r[4] == 2]
    print(f'requests {len(rec)} (demand {len(dem)}, prefetch {len(pf)}, ple {sum(1 for r in rec if r[4] == 1)})')
    print(f'demand batches {len(batches)}, decode-sized (<= {MAXREQ} requests) {len(dec)}')
    if not dec:
        return
    print(f'decode batch: requests median {stt.median(nreq)}, MB median {stt.median(mb):.2f} mean {stt.mean(mb):.2f}')
    print(f'decode batch latency us: median {stt.median(lat):.0f} p10 {pct(lat, .1):.0f} p90 {pct(lat, .9):.0f} mean {stt.mean(lat):.0f} sum {sum(lat) / 1e3:.0f} ms')
    print(f'request queue us: median {stt.median(q):.0f} p90 {pct(q, .9):.0f} mean {stt.mean(q):.0f}')
    print(f'request service us: median {stt.median(sv):.0f} p90 {pct(sv, .9):.0f} mean {stt.mean(sv):.0f}')
    print(f'request KiB: median {stt.median(sz) / 1024:.0f} mean {stt.mean(sz) / 1024:.0f}')
    print(f'in flight at batch submit (any prio): median {stt.median(infl)} mean {stt.mean(infl):.2f} share>0 {sum(1 for x in infl if x > 0) / len(infl):.2f}')
    # latency by request count
    by = {}
    for n, l, m in zip(nreq, lat, mb):
        by.setdefault(n, []).append((l, m))
    print('latency by batch request count: n -> count, median us, median MB, MB/ms')
    for n in sorted(by):
        ls = [x[0] for x in by[n]]
        ms = [x[1] for x in by[n]]
        print(f'  {n:3d} -> {len(ls):5d} {stt.median(ls):7.0f} {stt.median(ms):6.2f} {stt.median(ms) / (stt.median(ls) / 1e3):5.2f}')
    if pf:
        sp = [(r[2] - r[1]) / 1e3 for r in pf]
        print(f'prefetch requests {len(pf)}: service median {stt.median(sp):.0f} us, MB {sum(r[3] for r in pf) / 1e6:.0f}')


if __name__ == '__main__':
    main()
