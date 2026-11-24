#!/usr/bin/env python3
"""Q8c: recover the engine's pooled-key change for P2's three pools from the score rows alone.
Delta(r) = ours(r, j) - oracle(r, j) over every QSA row r in 2051..2332; for a key change delta in a single
element e, Delta(r) = sum_h [q_h . pk > 0] q_h[e] * delta_e / sqrt(128). Fits delta_e for each e by least
squares and reports the best element, its residual, delta in F16 ulps of the oracle's key element, and the
key element's pre-rounding value (distance to the F16 rounding midpoint). stdlib only.
usage: pool_delta_fit.py <oracle dir> <ours forced dir> <model first split> <out.json> [layer:pool ...]"""
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(__file__))
from gguf_f32 import read_f32  # noqa: E402
import pool_emulate as pe  # noqa: E402
from pool_score_check import pooled_key, q_row, chunked_rows  # noqa: E402

d = 128


def f16_ulp(x):
    m, e = math.frexp(abs(x)) if x else (0.5, -13)
    return 2.0 ** (max(e, -13) - 11)


def main():
    O, Q, model, out = sys.argv[1:5]
    res = {}
    cases = [tuple(map(int, a.split(":"))) for a in sys.argv[5:]] or [(3, 139), (23, 352), (43, 211)]
    for il, j in cases:
        gamma = read_f32(model, f"blk.{il}.indexer.k_norm.weight")
        pk = pooled_key(f"{O}/indexer_k_raw-{il}.bin", gamma, j)
        pre = pooled_key(f"{O}/indexer_k_raw-{il}.bin", gamma, j, pre_round=True)
        rows = list(range(max(2051, 4 * j + 3), 2333))
        orc = chunked_rows(O, f"indexer_score-{il}", rows, j)
        our = chunked_rows(Q, f"indexer_score-{il}", rows, j)
        A = []   # A[r][e] = sum over active heads of q_h[e] / sqrt(d)
        for r in rows:
            q = q_row(f"{O}/indexer_q-{il}.bin", r)
            act = [h for h in range(4) if sum(q[h * d + e] * pk[e] for e in range(d)) > 0]
            A.append([sum(q[h * d + e] for h in act) / math.sqrt(d) for e in range(d)])
        delta = [b - a for a, b in zip(orc, our)]
        n2 = sum(x * x for x in delta)
        best = []
        for e in range(d):
            col = [A[i][e] for i in range(len(rows))]
            cc = sum(c * c for c in col)
            if cc == 0:
                continue
            de = sum(c * y for c, y in zip(col, delta)) / cc
            resid = sum((y - c * de) ** 2 for c, y in zip(col, delta))
            best.append((resid / n2, e, de))
        best.sort()
        r0, e, de = best[0]
        mid_dist = None
        u = f16_ulp(pk[e])
        lo = math.floor(pre[e] / u) * u
        mid_dist = (pre[e] - (lo + u / 2)) / u
        res[f"{il}:{j}"] = {"layer": il, "pool": j, "best_element": e, "delta": de, "delta_f16_ulps": de / u,
                   "relative_residual": r0, "second_best": best[1][:2], "key_oracle_f16": pk[e],
                   "key_pre_round_f32": pre[e], "pre_round_offset_from_midpoint_ulps": mid_dist,
                   "max_abs_delta": max(abs(x) for x in delta)}
        print(il, j, res[f"{il}:{j}"], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
