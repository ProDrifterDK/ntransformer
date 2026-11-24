#!/usr/bin/env python3
"""fxw2: paired comparison of two labels of a qwen4exp_parity.py --kl report (full JSON, per-position arrays).

usage: kl_pair.py <kl.full.json> <label_a> <label_b> [--blocks 32] [--reps 4000]
Prints, over the whole set, mean KL(test || ref) of a and b, the mean difference a - b with a 95 % CI from a
block bootstrap over positions (blocks of --blocks consecutive positions inside each prompt, resampled with
replacement, fixed seed), the share of positions where a < b, and the max of each. stdlib only.
"""
import json
import random
import sys


def main():
    args = sys.argv[1:]
    blk, reps = 32, 4000
    if "--blocks" in args:
        i = args.index("--blocks"); blk = int(args[i + 1]); del args[i:i + 2]
    if "--reps" in args:
        i = args.index("--reps"); reps = int(args[i + 1]); del args[i:i + 2]
    path, la, lb = args
    d = json.load(open(path))
    by = {}
    for e in d["entries"]:
        by.setdefault(e["label"], {})[e["prompt"]] = e["kl_test_ref"]
    a, b = by[la], by[lb]
    blocks = []
    for p in a:
        x, y = a[p], b[p]
        for s in range(0, len(x), blk):
            blocks.append((sum(x[s:s + blk]) - sum(y[s:s + blk]), len(x[s:s + blk])))
    n = sum(m for _, m in blocks)
    diff = sum(v for v, _ in blocks) / n
    rng = random.Random(12345)
    bs = []
    for _ in range(reps):
        pick = [blocks[rng.randrange(len(blocks))] for _ in blocks]
        bs.append(sum(v for v, _ in pick) / sum(m for _, m in pick))
    bs.sort()
    xa = [v for p in a for v in a[p]]
    xb = [v for p in a for v in b[p]]
    below = sum(1 for u, v in zip(xa, xb) if u < v) / len(xa)
    print(f"{la} vs {lb}: mean {sum(xa) / n:.6f} vs {sum(xb) / n:.6f}, diff {diff:+.6f} "
          f"(95% CI {bs[int(0.025 * reps)]:+.6f} .. {bs[int(0.975 * reps)]:+.6f}), {la} < {lb} at {below:.3f} of "
          f"{n} positions, max {max(xa):.4f} vs {max(xb):.4f}")


if __name__ == "__main__":
    main()
