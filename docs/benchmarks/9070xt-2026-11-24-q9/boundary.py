#!/usr/bin/env python3
"""q9 swap-boundary cost from Q4X_STEP_LOG files (columns: pos step_s ... swap_s swaps swap_reads).
For each run: rounds, swaps, swap reads, host time in commit_tokens per round, and the step AFTER a
round vs the other steps of the same phase (decode steps: the steps of a request after its prompt,
which the bench marks by pos >= prompt length; here every step whose pos restarts are tracked).
The round's copies (H2D in, D2H demotion) share the copy stream with the next token's misses, so
their cost lands in the next step. usage: boundary.py <steps.tsv> ..."""
import statistics as stt
import sys

for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        rows.append((int(p[0]), float(p[1]), float(p[23]), int(p[24]), int(p[25])))
    rounds = [i for i, r in enumerate(rows) if r[3] > 0]
    after = [rows[i + 1][1] for i in rounds if i + 1 < len(rows) and rows[i + 1][0] == rows[i][0] + 1]
    rs = set(i + 1 for i in rounds)
    other = [r[1] for i, r in enumerate(rows) if i not in rs and r[3] == 0]
    host = [rows[i][2] for i in rounds]
    sw = sum(r[3] for r in rows)
    n = len(rows)
    ma, mo = (stt.median(after) if after else 0), (stt.median(other) if other else 0)
    extra = (ma - mo) * len(after)
    print(f"{path.rsplit('/', 1)[-1]}: steps {n}, rounds with swaps {len(rounds)}, swaps {sw}, swap reads {sum(r[4] for r in rows)}, "
          f"host commit {stt.median(host) * 1e3 if host else 0:.2f} ms/round (max {max(host) * 1e3 if host else 0:.2f}), "
          f"step after a round {ma * 1e3:.1f} ms vs other steps {mo * 1e3:.1f} ms median; boundary cost "
          f"{(sum(host) + extra) / n * 1e3:.2f} ms/step = host {sum(host) / n * 1e3:.2f} + next-step {extra / n * 1e3:.2f}")
