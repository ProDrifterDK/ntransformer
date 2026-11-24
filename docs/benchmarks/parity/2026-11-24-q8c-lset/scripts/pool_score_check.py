#!/usr/bin/env python3
"""Q8c: which side moved? For the three P2 pools (and neighbours), the score of rows r >= 2051 from the
pool key emulated from the oracle's raw keys (llama.cpp CPU arithmetic, pool_emulate.py's fused/glibc
form) against the oracle's dumped indexer_score and our forced run's. q is the oracle's indexer_q
(the forced run used it too). stdlib only.
usage: pool_score_check.py <oracle dir> <ours forced dir> <model first split> <out.json>"""
import json
import math
import struct
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from gguf_f32 import read_f32  # noqa: E402
import pool_emulate as pe  # noqa: E402

d, kpool, n_rot, half = 128, 4, 64, 32


def pooled_key(raw_path, gamma, j, pre_round=False):
    with open(raw_path, "rb") as f:
        f.seek(j * kpool * d * 4)
        k = struct.unpack("<%df" % (kpool * d), f.read(kpool * d * 4))
    row = []
    for i in range(d):
        acc = pe.f16(k[i])
        for m in range(1, kpool):
            acc = pe.f32(acc + pe.f16(k[m * d + i]))
        row.append(pe.f32(acc * 0.25))
    s = 0.0
    for x in row:
        s += pe.f32(x * x)
    mean = pe.f32(s / d)
    scale = pe.f32(1.0 / pe.libm.sqrtf(pe.f32(mean + pe.f32(1e-6))))
    row = [pe.f32(pe.f32(x * scale) * g) for x, g in zip(row, gamma)]
    o = list(row)
    ts = pe.libm.powf(1e7, -2.0 / n_rot)
    theta = pe.f32(float(j * kpool))
    for kk in range(half):
        c, sn = pe.libm.cosf(theta), pe.libm.sinf(theta)
        x0, x1 = row[kk], row[kk + half]
        o[kk] = pe.fma32(x0, c, -pe.f32(x1 * sn))
        o[kk + half] = pe.fma32(x0, sn, pe.f32(x1 * c))
        theta = pe.f32(theta * ts)
    return o if pre_round else [pe.f16(x) for x in o]


def q_row(path, r):
    with open(path, "rb") as f:
        f.seek(r * 4 * d * 4)
        return struct.unpack("<%df" % (4 * d), f.read(4 * d * 4))


def score(q, pk):
    tot = 0.0
    for h in range(4):
        dot = sum(q[h * d + e] * pk[e] for e in range(d))
        tot += max(dot, 0.0) / math.sqrt(d)
    return tot


def chunked_row(D, key, r):
    """Row r of a dumped per-token tensor whose chunks may have different widths."""
    m = json.load(open(f"{D}/manifest.json"))
    t = next(x for x in m["tensors"] if x["key"] == key)
    off, pos = 0, 0
    for c in t["chunks"]:
        w, n = c["ne"][0], c["ne"][1]
        if pos + n > r:
            with open(f"{D}/{t['file']}", "rb") as f:
                f.seek((off + (r - pos) * w) * 4)
                return struct.unpack("<%df" % w, f.read(w * 4))
        off += w * n
        pos += n
    raise IndexError(r)


def chunked_rows(D, key, rows, col):
    """Element col of rows `rows` of a dumped per-token tensor (chunks of any width)."""
    m = json.load(open(f"{D}/manifest.json"))
    t = next(x for x in m["tensors"] if x["key"] == key)
    spans, off, pos = [], 0, 0
    for c in t["chunks"]:
        w, n = c["ne"][0], c["ne"][1]
        spans.append((pos, n, w, off))
        off += w * n
        pos += n
    outv = []
    with open(f"{D}/{t['file']}", "rb") as f:
        for r in rows:
            p0, n, w, o = next(s for s in spans if s[0] <= r < s[0] + s[1])
            f.seek((o + (r - p0) * w + col) * 4)
            outv.append(struct.unpack("<f", f.read(4))[0])
    return outv


def main():
    O, Q, model, out = sys.argv[1:5]
    cases = {3: 139, 23: 352, 43: 211}
    res = {}
    for il, jbad in cases.items():
        gamma = read_f32(model, f"blk.{il}.indexer.k_norm.weight")
        rows = [2051, 2100, 2200, 2332]
        res[il] = {}
        for j in (jbad - 1, jbad, jbad + 1):
            pk = pooled_key(f"{O}/indexer_k_raw-{il}.bin", gamma, j)
            ent = []
            for r in rows:
                q = q_row(f"{O}/indexer_q-{il}.bin", r)
                emu = score(q, pk)
                orc = chunked_row(O, f"indexer_score-{il}", r)[j]
                our = chunked_row(Q, f"indexer_score-{il}", r)[j]
                ent.append({"r": r, "emulated": emu, "oracle": orc, "ours": our,
                            "emu-oracle": emu - orc, "emu-ours": emu - our})
            res[il][j] = ent
            print(il, j, [(e["r"], "%.3e" % e["emu-oracle"], "%.3e" % e["emu-ours"]) for e in ent], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
