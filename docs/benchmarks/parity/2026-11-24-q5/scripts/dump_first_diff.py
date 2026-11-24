#!/usr/bin/env python3
"""First tensor whose bits differ between two qwen4exp-dump-v1 dumps of the same token-by-token prompt.

Execution order is position-major (one engine step per token) and graph order within a step, so the
tensors are walked as (position, manifest order). Prints the first N differing (position, tensor) pairs
with rel-L2 / max-abs, and, for router top-k tensors, the expert ids that switched.
usage: dump_first_diff.py A_DIR B_DIR [N]
"""
import json
import os
import sys

import numpy as np

a_dir, b_dir = sys.argv[1], sys.argv[2]
n_show = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ma = json.load(open(os.path.join(a_dir, "manifest.json")))
tens = ma["tensors"]
cache = {}


# The engine's prompt-pass dump is one chunk of T positions, the token dimension outermost (ggml order);
# T comes from result_output (vocab 248320). Pool-indexed tensors (indexer_k/score) are skipped.
V = 248320
n_pos = os.path.getsize(os.path.join(a_dir, "result_output.bin")) // 4 // V


def chunks(d, t):
    key = (d, t["key"])
    if key not in cache:
        x = np.fromfile(os.path.join(d, t["file"]), dtype="<f4")
        ok = x.size % n_pos == 0 and t["name"] not in ("indexer_k", "indexer_score")
        cache[key] = x.reshape(n_pos, -1) if ok else None
    return cache[key]

shown = 0
for p in range(n_pos):
    for t in tens:
        if not os.path.exists(os.path.join(b_dir, t["file"])):
            continue
        ca, cb = chunks(a_dir, t), chunks(b_dir, t)
        if ca is None or cb is None or p >= len(ca) or p >= len(cb):
            continue
        x, y = ca[p], cb[p]
        if np.array_equal(x, y):
            continue
        d = x.astype(np.float64) - y
        rl = np.linalg.norm(d) / (np.linalg.norm(y) or 1.0)
        extra = ""
        if t["name"] in ("ffn_moe_topk", "ffn_moe_argsort"):
            extra = f" ids only in A {sorted(set(x.astype(int)) - set(y.astype(int)))} only in B {sorted(set(y.astype(int)) - set(x.astype(int)))}"
        print(f"pos {p:2d} {t['key']:28s} rel-L2 {rl:.3e} max-abs {np.abs(d).max():.3e} n_diff {int((x != y).sum())}/{x.size}{extra}")
        shown += 1
        if shown >= n_show:
            sys.exit(0)
print("no more differences" if shown else "identical")
