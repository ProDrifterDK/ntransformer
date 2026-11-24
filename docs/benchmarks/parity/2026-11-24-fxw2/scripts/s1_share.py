#!/usr/bin/env python3
"""fxw2: Q8b's S1 comparison of the batched prefill, CPU share 1 (default) against share 0 (all-GPU), stdlib only.

usage: s1_share.py <out.json> <file> <oracle_ub1> <oracle_ub512> NAME=LOGITS ...
Per candidate, over the S1 prompt positions (8), against both CPU oracle runs (-ub 1, -ub 512):
  mean and max KL(oracle || cand) (Q8b's e2e direction) and KL(cand || oracle), worst-position rel-L2,
  argmax equal positions; plus the oracle's own -ub 512 vs -ub 1 numbers (Q8a's 1.25x band) and the sha256
  of every candidate (repeat / I7 pairs are compared by the caller).
Failure modes this catches: a share-1 default that moves KL to the oracle above the all-GPU path (the
ruling's acceptance), an argmax change, rows read from the wrong offset (8 rows of vocab 248320 each).
"""
import array
import hashlib
import json
import math
import sys

V, N = 248320, 8


def rows(path, n=N):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read(4 * V * n))
    if len(a) != V * n:
        raise SystemExit(f"{path}: short file")
    return [a[i * V:(i + 1) * V] for i in range(n)]


def lsm(r):
    m = max(r)
    s = math.log(sum(math.exp(x - m) for x in r))
    return [x - m - s for x in r]


def argmax(r):
    return max(range(len(r)), key=lambda j: (r[j], -j))


def score(cand, ref):
    out = {"kl_ref_cand": [], "kl_cand_ref": [], "rel_l2": [], "argmax_equal": 0}
    for c, r in zip(cand, ref):
        lc, lr = lsm(c), lsm(r)
        out["kl_ref_cand"].append(sum(math.exp(a) * (a - b) for a, b in zip(lr, lc)))
        out["kl_cand_ref"].append(sum(math.exp(b) * (b - a) for a, b in zip(lr, lc)))
        out["rel_l2"].append(math.sqrt(sum((x - y) ** 2 for x, y in zip(c, r)) / sum(y * y for y in r)))
        out["argmax_equal"] += argmax(c) == argmax(r)
    for k in ("kl_ref_cand", "kl_cand_ref"):
        v = out.pop(k)
        out[k + "_mean"], out[k + "_max"] = sum(v) / len(v), max(v)
    out["rel_l2_max"] = max(out.pop("rel_l2"))
    return out


def main():
    out_path, fname, ub1, ub512, *cands = sys.argv[1:]
    refs = {"cpu_ub1": rows(ub1 + "/result_output.bin"), "cpu_ub512": rows(ub512 + "/result_output.bin")}
    res = {"file": fname, "positions": N, "oracle_self": score(refs["cpu_ub512"], refs["cpu_ub1"]), "candidates": {}}
    res["oracle_self"]["band_rel_l2_1.25x"] = 1.25 * res["oracle_self"]["rel_l2_max"]
    for spec in cands:
        name, path = spec.split("=", 1)
        c = rows(path)
        res["candidates"][name] = {"sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()[:16],
                                   **{k: score(c, r) for k, r in refs.items()}}
    json.dump(res, open(out_path, "w"), indent=1)
    o = res["oracle_self"]
    print(f"{fname} oracle -ub 512 vs -ub 1: rel-L2 max {o['rel_l2_max']:.4e} (1.25x {o['band_rel_l2_1.25x']:.4e}), "
          f"KL mean {o['kl_ref_cand_mean']:.4e} max {o['kl_ref_cand_max']:.4e}")
    for name, c in res["candidates"].items():
        for k in refs:
            s = c[k]
            print(f"{fname} {name:>10} vs {k:>9}: KL(ref||c) mean {s['kl_ref_cand_mean']:.4e} max {s['kl_ref_cand_max']:.4e}"
                  f"  KL(c||ref) mean {s['kl_cand_ref_mean']:.4e} max {s['kl_cand_ref_max']:.4e}  rel-L2 max "
                  f"{s['rel_l2_max']:.4e}  argmax {s['argmax_equal']}/{N}  sha {c['sha256']}")


if __name__ == "__main__":
    main()
