#!/usr/bin/env python3
"""q9: P512 prompt-pass steps per bench run (step log): each request restarts pos at 0; the P512
requests are the ones whose pos reaches 511. Per P512 request: prompt steps, sum of step time, SSD wait,
swap host time, swaps, and the mean step time of the step after a round vs the others.
usage: prompt_steps.py <steps.tsv> ..."""
import statistics as stt
import sys

for path in sys.argv[1:]:
    reqs, cur = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        pos = int(p[0])
        if pos == 0 and cur:
            reqs.append(cur)
            cur = []
        cur.append((pos, float(p[1]), float(p[11]), float(p[23]), int(p[24])))
    if cur:
        reqs.append(cur)
    k = 0
    for rq in reqs:
        if len(rq) < 512:
            continue
        pr = rq[:512]
        after = [pr[i + 1][1] for i in range(511) if pr[i][4] > 0]
        rs = set(i + 1 for i in range(511) if pr[i][4] > 0)
        other = [pr[i][1] for i in range(512) if i not in rs]
        print(f"{path.rsplit('/', 1)[-1]} P512 #{k}: prompt {sum(x[1] for x in pr):.2f} s, ssd wait {sum(x[2] for x in pr):.2f} s, "
              f"swap host {sum(x[3] for x in pr) * 1e3:.0f} ms, swaps {sum(x[4] for x in pr)}, step after a round "
              f"{stt.mean(after) * 1e3 if after else 0:.1f} ms (n {len(after)}) vs others {stt.mean(other) * 1e3:.1f} ms, "
              f"median {stt.median(other) * 1e3:.1f}")
        k += 1
