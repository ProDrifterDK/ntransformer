#!/usr/bin/env python3
"""Reads raw f32 logits [positions][vocab] from a path (fifo) and writes JSON: per-position sha256 (16 hex),
whole-stream sha256, non-finite count; keeps the last 8 rows raw in <json>.tail.f32. stdlib only."""
import array
import hashlib
import json
import math
import sys

V = 248320
src, out = sys.argv[1], sys.argv[2]
whole, rows, nonf, tail = hashlib.sha256(), [], 0, []
with open(src, "rb") as f:
    while True:
        b = f.read(4 * V)
        if not b:
            break
        if len(b) != 4 * V:
            rows.append("SHORT")
            break
        whole.update(b)
        rows.append(hashlib.sha256(b).hexdigest()[:16])
        a = array.array("f")
        a.frombytes(b)
        nonf += sum(1 for x in a if not math.isfinite(x))
        tail = (tail + [b])[-8:]
open(out + ".tail.f32", "wb").write(b"".join(tail))
json.dump({"positions": len(rows), "sha256": whole.hexdigest(), "nonfinite": nonf, "rows": rows}, open(out, "w"))
print(out, len(rows), whole.hexdigest()[:16], "nonfinite", nonf)
