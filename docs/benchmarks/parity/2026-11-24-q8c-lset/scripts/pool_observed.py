#!/usr/bin/env python3
"""Q8c: per pool, the largest |ours - oracle| indexer_score over the QSA rows 2051..2332 of P2's forced run,
then the set of pools above f32 accumulation noise against pool_emulate.py's prediction per variant.
Failure modes this guards: (1) the prediction names pools whose scores agree (variant wrong); (2) pools
deviate that the variant does not predict (another cause exists). stdlib only.
usage: pool_observed.py <oracle dir> <ours forced dir> <pool-emulate.json> <out.json> [noise=4e-6]"""
import json
import struct
import sys


def rows_of(D, key):
    m = json.load(open(f"{D}/manifest.json"))
    t = next(x for x in m["tensors"] if x["key"] == key)
    spans, off, pos = [], 0, 0
    for c in t["chunks"]:
        w, n = c["ne"][0], c["ne"][1]
        spans.append((pos, n, w, off))
        off += w * n
        pos += n
    return t["file"], spans


def row(f, spans, r, n):
    p0, cnt, w, o = next(s for s in spans if s[0] <= r < s[0] + s[1])
    f.seek((o + (r - p0) * w) * 4)
    return struct.unpack("<%df" % n, f.read(4 * n))


def main():
    O, Q, emu, out = sys.argv[1:5]
    noise = float(sys.argv[5]) if len(sys.argv) > 5 else 4e-6
    pred = json.load(open(emu))["layers"]
    res = {"noise": noise, "layers": {}}
    allok = {}
    for il in range(3, 48, 4):
        fo, so = rows_of(O, f"indexer_score-{il}")
        fq, sq = rows_of(Q, f"indexer_score-{il}")
        mx = [0.0] * 583
        with open(f"{O}/{fo}", "rb") as a, open(f"{Q}/{fq}", "rb") as b:
            for r in range(2051, 2333):
                nv = (r + 1) // 4
                x, y = row(a, so, r, nv), row(b, sq, r, nv)
                for j in range(nv):
                    dlt = abs(x[j] - y[j])
                    if dlt > mx[j]:
                        mx[j] = dlt
        obs = [j for j in range(583) if mx[j] > noise]
        quiet = max(mx[j] for j in range(583) if j not in obs)
        ent = {"observed": obs, "observed_max": {j: mx[j] for j in obs}, "max_below_noise": quiet}
        for v, p in pred[str(il)].items():
            ent[v] = {"predicted": p["pools"], "match": sorted(p["pools"]) == obs}
            allok.setdefault(v, True)
            allok[v] &= sorted(p["pools"]) == obs
        res["layers"][il] = ent
        print(il, "observed", obs, "quiet max %.2e" % quiet,
              {v: ent[v]["match"] for v in pred[str(il)]}, flush=True)
    res["variant_matches_every_layer"] = allok
    print(allok)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
