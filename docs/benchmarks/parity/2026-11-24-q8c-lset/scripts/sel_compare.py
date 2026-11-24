#!/usr/bin/env python3
"""Q8c: QSA selection of the batched prefill path (Q4X_PREFILL_SCORES records) against the oracle's
indexer_score (P2's l1-oracle-cpu dump), every (position r >= 2051, QSA layer). stdlib only.
Failure modes: (1) a record is missing or short (layer/position not covered) -> counted as missing;
(2) the scores are garbage (NaN, all -inf, wrong stride) -> non-finite count and set mismatch;
(3) mask wrong (visible pools j >= nv(r) not -inf) -> mask errors.
Selection = top-512 pools by score descending, ties to the lower index (engine rule). Reports per layer
equal sets, mean / max symmetric difference, and score rel-L2 (free-running: diagnostic, like P2's).
usage: sel_compare.py <scores file> <oracle dir> <out.json>"""
import json
import math
import struct
import sys

TOP, KP = 512, 4


def top(row, nv):
    idx = sorted(range(nv), key=lambda j: (-row[j] if not math.isnan(row[j]) else math.inf, j))
    return set(idx[:min(TOP, nv)])


def main():
    sp, O, out = sys.argv[1:4]
    m = json.load(open(f"{O}/manifest.json"))
    ours = {}
    nonf = mask_err = 0
    with open(sp, "rb") as f:
        while True:
            h = f.read(16)
            if not h:
                break
            layer, p0, T, stride = struct.unpack("<4i", h)
            vals = struct.unpack("<%df" % (T * stride), f.read(4 * T * stride))
            for t in range(T):
                r = p0 + t
                nv = (r + 1) // KP
                row = vals[t * stride:(t + 1) * stride]
                if r >= 2051:
                    ours[(layer, r)] = row[:nv]
                    nonf += sum(1 for x in row[:nv] if not math.isfinite(x))
                mask_err += sum(1 for x in row[nv:] if not (math.isinf(x) and x < 0))
    res = {"layers": {}, "nonfinite": nonf, "mask_errors": mask_err}
    missing = 0
    tot_eq = tot = 0
    for il in range(3, 48, 4):
        t = next(x for x in m["tensors"] if x["key"] == f"indexer_score-{il}")
        spans, off, pos = [], 0, 0
        for c in t["chunks"]:
            w, n = c["ne"][0], c["ne"][1]
            spans.append((pos, n, w, off))
            off += w * n
            pos += n
        eq = n = 0
        diffs = []
        num = den = 0.0
        with open(f"{O}/{t['file']}", "rb") as f:
            for r in range(2051, 2333):
                p0, cnt, w, o = next(s for s in spans if s[0] <= r < s[0] + s[1])
                nv = (r + 1) // KP
                f.seek((o + (r - p0) * w) * 4)
                ref = struct.unpack("<%df" % nv, f.read(4 * nv))
                row = ours.get((il, r))
                n += 1
                if row is None or len(row) != nv:
                    missing += 1
                    continue
                a, b = top(ref, nv), top(row, nv)
                d = len(a ^ b) // 2
                diffs.append(d)
                eq += d == 0
                num += sum((x - y) ** 2 for x, y in zip(row, ref) if math.isfinite(x))
                den += sum(y * y for y in ref)
        res["layers"][il] = {"rows": n, "equal_sets": eq, "mean_diff_pools": sum(diffs) / max(1, len(diffs)),
                             "max_diff_pools": max(diffs) if diffs else None,
                             "score_rel_l2": math.sqrt(num / den) if den else None}
        tot_eq += eq
        tot += n
        print(il, res["layers"][il], flush=True)
    res.update({"equal_total": tot_eq, "rows_total": tot, "missing": missing})
    print("equal", tot_eq, "/", tot, "missing", missing, "nonfinite", nonf, "mask_errors", mask_err)
    json.dump(res, open(out, "w"), indent=1)
    return 0 if missing == 0 and nonf == 0 and mask_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
