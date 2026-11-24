#!/usr/bin/env python3
"""Score the s1x12 diagnostic: rows 13..19 of every run (teacher-forced S1 + 12 oracle ids) against the
oracle's original decode-path run (s1-oracle-cpu-g32 logits_top5) and, when present, the oracle's own
-ub 512 / -ub 1 runs of the same 20 ids. Prints top-2 at row 19 (step 12) and per-row rel-L2 vs ub512."""
import json
import os
import numpy as np

V = 248320
Q = "/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps"
E = "/media/prodrifterdk/hdd4tb/Resyst/hermes-cold/qwen38-dumps/q5/eng"
o = json.load(open(Q + "/s1-oracle-cpu-g32/logits_top5.json"))
runs = {r: f"{E}/s1x12-q8-{r}.logits.f32" for r in ("pc-a", "pc-b", "pg-a", "mx-a", "mx-b")}
runs["mx-orig"] = None
for k, d in (("ub512", "s1x12-q8-oracle-cpu"), ("ub1", "s1x12-q8-oracle-cpu-ub1")):
    p = f"{Q}/q5/{d}/result_output.bin"
    if os.path.exists(p):
        runs["oracle-" + k] = p
rows = {}
for k, f in runs.items():
    if f is None:
        a = np.fromfile(E + "/sset-q8-mx-s1-r1.logits.f32", dtype="<f4").reshape(-1, V)[:20]
    else:
        a = np.fromfile(f, dtype="<f4").reshape(-1, V)[:20]
    rows[k] = a.astype(np.float64)
for k in ("pc-a", "mx-a"):
    for k2 in (k[:-1] + "b",):
        if k2 in rows:
            print(f"{k} vs {k2}: bitwise {np.array_equal(rows[k], rows[k2])}")
print("oracle (decode path) row 19 top-3:", [(t, round(v, 3)) for t, v in o[19]["top"][:3]])
for k, a in rows.items():
    r = a[19]
    top = [(int(i), round(float(r[i]), 3)) for i in np.argsort(-r)[:3]]
    print(f"{k:12s} row19 top-3 {top}  at oracle's 198/248046: {r[198]:.3f} / {r[248046]:.3f}  margin(198-248046) {r[198]-r[248046]:+.3f}")
ref = rows.get("oracle-ub512")
if ref is not None:
    print("per-row rel-L2 vs oracle -ub 512 (rows 8..19):")
    for k, a in rows.items():
        rl = np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)
        print(f"  {k:12s}", " ".join(f"{x:.3f}" for x in rl[8:20]))
