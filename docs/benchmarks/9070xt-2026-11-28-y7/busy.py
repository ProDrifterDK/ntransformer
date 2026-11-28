#!/usr/bin/env python3
"""Lane y7: drive use during the last prompt's decode (the measured P512 request of a prof.sh session).

The decode window starts after the last demand batch of more than 40 requests (the prompt's layers) and ends at the
last read. Prints the share of the window with >= 1 read in flight, mean reads in flight, GB/s while busy, and the
bytes by priority.
usage: busy.py <dumps/y7/name>
"""
import sys

GAP, MAXREQ = 200_000, 40


def main():
    rec = [tuple(int(x) for x in l.split()[:5]) for l in open(sys.argv[1] + '.reads.tsv')]
    rec.sort()
    dem = [r for r in rec if r[4] == 0]
    batches, cur = [], []
    for r in dem:
        if cur and r[0] - cur[-1][0] > GAP:
            batches.append(cur)
            cur = []
        cur.append(r)
    batches.append(cur)
    big = [b for b in batches if len(b) > MAXREQ]
    t0 = max(x[2] for x in big[-1])
    t1 = max(r[2] for r in rec)
    win = [r for r in rec if r[0] >= t0]
    ev = sorted([(r[1], 1) for r in win] + [(r[2], -1) for r in win])
    busy = area = 0
    n = 0
    last = t0
    for t, d in ev:
        if n > 0:
            busy += t - last
        area += n * (t - last)
        n += d
        last = t
    span = t1 - t0
    by = [sum(r[3] for r in win if r[4] == p) / 1e9 for p in (0, 1, 2)]
    print(f'decode window {span / 1e9:.2f} s: busy {busy / span:.3f}, mean in flight {area / span:.2f}, '
          f'GB/s while busy {sum(by) / (busy / 1e9):.2f}; GB demand {by[0]:.2f} ple {by[1]:.3f} prefetch {by[2]:.2f}')


if __name__ == '__main__':
    main()
