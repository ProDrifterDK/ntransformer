#!/usr/bin/env python3
"""Lane x6: the P512 prefill timeline of one prof.sh session.

Reads <name>.err (Q4X_PREFILL_TRACE lines + the 'prefill chunk' summary) and <name>.reads.tsv (Q4X_READ_TRACE:
t_submit t_start t_end ns, bytes, prio 0 demand / 1 PLE / 2 prefetch, merged pieces) and prints, for the chosen
512-token chunk (default: the last), where the wall time goes:
  host:  router wait (layer start -> ids read), issue (-> reads queued), expert loop (-> last launch), end
  GPU:   dense + shared (stream marks), expert phase (dense done -> layer done, includes stalls)
  drive: busy share (>= 1 read in flight), mean reads in flight, GB/s while busy, request sizes, idle gaps,
         queue wait of demand reads, and the same per phase of the layer (router wait / expert loop).
usage: timeline.py <dumps/x6/name> [--chunk N] [--json out.json]
"""
import json
import re
import sys


def main():
    a = sys.argv[1:]
    base = a[0]
    pick = -1
    out = None
    if '--chunk' in a:
        pick = int(a[a.index('--chunk') + 1])
    if '--json' in a:
        out = a[a.index('--json') + 1]
    chunks = []   # (start_ns, layers, summary)
    cur = None
    for line in open(base + '.err', errors='replace'):
        m = re.search(r'prefill trace start (\d+) ns', line)
        if m:
            cur = {'start': int(m.group(1)), 'layers': []}
            continue
        m = re.search(r'prefill trace l (\d+) host ([\d. -]+) gpu ([\d. -]+)', line)
        if m and cur is not None:
            h = [float(x) for x in m.group(2).split()]
            g = [float(x) for x in m.group(3).split()]
            cur['layers'].append((int(m.group(1)), h, g))
            continue
        m = re.search(r'prefill chunk (\d+) tokens at \d+: ([\d.]+) s', line)
        if m and cur is not None:
            cur['T'] = int(m.group(1))
            cur['secs'] = float(m.group(2))
            cur['summary'] = line.strip()
            chunks.append(cur)
            cur = None
    big = [c for c in chunks if c.get('T') == 512]
    if not big:
        sys.exit('no 512-token chunk with a trace')
    c = big[pick]
    t0 = c['start']
    L = c['layers']
    t_end = t0 + int(c['secs'] * 1e9)   # the chunk's wall time (layers, head, MTP catch-up)
    reads = []
    for line in open(base + '.reads.tsv'):
        f = line.split()
        ts, tb, te, n, pr, pc = int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5])
        if te < t0 or tb > t_end:
            continue
        reads.append(((ts - t0) / 1e6, (tb - t0) / 1e6, (te - t0) / 1e6, n, pr, pc))
    W = (t_end - t0) / 1e6

    def busy(lo, hi):
        """ms with >= 1 read in flight, mean in flight, bytes completed inside [lo, hi] ms."""
        ev = []
        for _, b, e, n, _, _ in reads:
            b2, e2 = max(b, lo), min(e, hi)
            if e2 > b2:
                ev.append((b2, 1))
                ev.append((e2, -1))
        ev.sort()
        k = 0
        last = lo
        on = 0.0
        area = 0.0
        for t, d in ev:
            if k > 0:
                on += t - last
            area += k * (t - last)
            k += d
            last = t
        by = sum(n * max(0.0, min(e, hi) - max(b, lo)) / max(1e-9, e - b) for _, b, e, n, _, _ in reads)
        span = max(1e-9, hi - lo)
        return on, area / span, by

    on, qd, by = busy(0, W)
    res = {'summary': c['summary'], 'wall_ms': W, 'reads': len(reads),
           'GB': sum(r[3] for r in reads) / 1e9,
           'drive_busy_ms': on, 'drive_busy_share': on / W, 'mean_in_flight': qd,
           'GBps_while_busy': by / 1e9 / (on / 1e3) if on else 0}
    sizes = {}
    for r in reads:
        k = 'merged' if r[5] else 'single'
        sizes.setdefault(k, [0, 0])
        sizes[k][0] += 1
        sizes[k][1] += r[3]
    res['requests'] = {k: {'n': v[0], 'GB': v[1] / 1e9, 'mean_KiB': v[1] / v[0] / 1024} for k, v in sizes.items()}
    lat = sorted(r[2] - r[1] for r in reads)
    res['read_ms_p50_p90'] = [lat[len(lat) // 2], lat[int(len(lat) * 0.9)]] if lat else []
    qw = sorted(r[1] - r[0] for r in reads if r[4] == 0)
    res['demand_queue_wait_ms_p50_p90_n'] = [qw[len(qw) // 2], qw[int(len(qw) * 0.9)], len(qw)] if qw else []
    # per-layer phases
    ph = {k: [0.0, 0.0, 0.0] for k in ('router_wait', 'issue', 'expert_loop', 'end')}
    gpu_dense = gpu_exp = 0.0
    rows = []
    for l, h, g in L:
        l0, r, b, w, e = h
        for key, lo, hi in (('router_wait', l0, r), ('issue', r, b), ('expert_loop', b, w), ('end', w, e)):
            o, q, bb = busy(lo, hi)
            ph[key][0] += hi - lo
            ph[key][1] += o
            ph[key][2] += bb
        gpu_dense += g[1] - g[0]
        gpu_exp += g[2] - g[1]
        rows.append({'l': l, 'router_wait': r - l0, 'issue': b - r, 'loop': w - b, 'end': e - w,
                     'gpu_dense': g[1] - g[0], 'gpu_expert': g[2] - g[1]})
    res['host_phase_ms'] = {k: {'ms': v[0], 'drive_busy_ms': v[1], 'GB': v[2] / 1e9} for k, v in ph.items()}
    res['gpu_dense_ms'] = gpu_dense
    res['gpu_expert_phase_ms'] = gpu_exp
    res['head_ms'] = W - (L[-1][1][4] if L else 0)
    # idle gaps of the drive (no read in flight) longer than 1 ms
    iv = sorted((b, e) for _, b, e, _, _, _ in reads)
    gaps = []
    end = 0.0
    for b, e in iv:
        if b > end + 1.0:
            gaps.append((end, b))
        end = max(end, e)
    if W > end + 1.0:
        gaps.append((end, W))
    res['idle_gaps_ms_total'] = sum(b - a for a, b in gaps)
    res['idle_gaps_n'] = len(gaps)
    res['layers'] = rows
    txt = json.dumps({k: v for k, v in res.items() if k != 'layers'}, indent=1)
    print(txt)
    print('l  router_wait issue loop end | gpu_dense gpu_expert')
    for r in rows:
        print('%2d %7.1f %5.1f %6.1f %5.1f | %6.1f %6.1f' % (r['l'], r['router_wait'], r['issue'], r['loop'], r['end'],
                                                          r['gpu_dense'], r['gpu_expert']))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
