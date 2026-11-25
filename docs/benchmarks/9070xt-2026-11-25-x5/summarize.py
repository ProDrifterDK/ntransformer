#!/usr/bin/env python3
"""Lane x5: medians of the timed cycles (cycle 0 discarded) and the acceptance verdicts.

usage: summarize.py [--dumps DIR] [--first 1] [--out gate.json]
Ours: <dumps>/c<k>-<arm>.json (qwen4exp-bench-v1, measured pass), Strata: strata-data/runs/x5-c<k>-<arm>.jsonl
(measured requests). P512 prompt tok/s, Q8_0 P1chat76 prompt seconds, decode tok/s per prompt; ratios against
Strata (b) / (a) / (c) and against d0616d2's binary (ob / oc-b) in the same cycles.
"""
import argparse
import json
import os
import statistics as stx

S = "/home/prodrifterdk/.hermes/workspaces/strata-data/runs"
NTOK = {"S1": 8, "S2": 15, "P512": 512, "P1chat76": 76}   # prompt ids (strata-data prompts, Q12 q8set)


def ours(path):
    d = json.load(open(path))
    out = {}
    for r in d["runs"]:
        if r.get("warmup"):
            continue
        n = NTOK.get(r["prompt"])
        out[r["prompt"]] = {"prompt_s": r["prompt_s"], "decode_tok_s": r["decode_tok_s"],
                            "prompt_tok_s": n / r["prompt_s"] if n and r["prompt_s"] > 0 else None,
                            "gen_hash": r.get("gen_hash")}
    out["_distinct"] = {s["prompt"]: s.get("distinct_outputs") for s in d["summary"]}
    out["_tier"] = d.get("vram_tier_slots")
    out["_peak"] = d.get("device_used_peak_gb")
    return out


def strata(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") != "req" or r.get("phase") == "warmup" or not r.get("done"):
            continue
        dn = r["done"]
        out[r["prompt"]] = {"prompt_s": dn["prompt_ms"] / 1e3, "decode_tok_s": r["decode_tps"],
                            "prompt_tok_s": dn["prompt"] / (dn["prompt_ms"] / 1e3)}
    return out


def med(v):
    v = [x for x in v if x is not None]
    return {"median": round(stx.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)} if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", default="/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/x5")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    arms = {"on": "ours", "ob": "ours", "oc-n": "ours", "oc-b": "ours", "sa": "strata", "sb": "strata", "sc": "strata"}
    data = {k: [] for k in arms}
    for c in range(a.first, 100):
        for arm, kind in arms.items():
            p = f"{a.dumps}/c{c}-{arm}.json" if kind == "ours" else f"{S}/x5-c{c}-{arm}.jsonl"
            if os.path.exists(p):
                try:
                    data[arm].append((c, ours(p) if kind == "ours" else strata(p)))
                except Exception as e:   # a session that died mid-way: reported, not used
                    print(f"skip {p}: {e}")
    res = {"cycles": {k: [c for c, _ in v] for k, v in data.items()}}

    def col(arm, prompt, key):
        return [x[prompt][key] for _, x in data[arm] if prompt in x and x[prompt].get(key) is not None]

    t = {}
    for arm in arms:
        for pr in ("S1", "S2", "P512", "P1chat76"):
            for key in ("prompt_tok_s", "prompt_s", "decode_tok_s"):
                m = med(col(arm, pr, key))
                if m:
                    t.setdefault(arm, {}).setdefault(pr, {})[key] = m
    res["medians"] = t
    g = lambda arm, pr, key: t.get(arm, {}).get(pr, {}).get(key, {}).get("median")
    gates = {}
    pn = g("on", "P512", "prompt_tok_s")
    for s in ("sb", "sa"):
        ps = g(s, "P512", "prompt_tok_s")
        if pn and ps:
            gates[f"P512 prompt tok/s vs {s}"] = {"ours": pn, "strata": ps, "ratio": round(pn / ps, 3), "pass": pn >= ps}
    q, qs = g("oc-n", "P1chat76", "prompt_s"), g("sc", "P1chat76", "prompt_s")
    if q and qs:
        gates["Q8_0 P1 prompt s vs sc (<= 0.8x)"] = {"ours": q, "strata": qs, "ratio": round(q / qs, 3), "pass": q <= 0.8 * qs}
    dec = {}
    for new, base, prs in (("on", "ob", ("S1", "S2", "P512")), ("oc-n", "oc-b", ("P1chat76", "S1"))):
        for pr in prs:
            n, b = g(new, pr, "decode_tok_s"), g(base, pr, "decode_tok_s")
            if n and b:
                dec[f"{new} vs {base} {pr}"] = {"new": n, "base": b, "ratio": round(n / b, 3)}
    gates["decode vs d0616d2"] = dec
    det = {}
    for arm in ("on", "oc-n"):
        hs = {}
        for _, x in data[arm]:
            for pr, v in x.items():
                if not pr.startswith("_") and v.get("gen_hash") is not None:
                    hs.setdefault(pr, set()).add(v["gen_hash"])
        det[arm] = {pr: len(v) for pr, v in hs.items()}
    gates["distinct generated texts across sessions"] = det
    res["gates"] = gates
    res["tiers"] = {arm: [x.get("_tier") for _, x in data[arm]] for arm in ("on", "ob", "oc-n", "oc-b")}
    res["device_peak_gb"] = {arm: [x.get("_peak") for _, x in data[arm]] for arm in ("on", "ob", "oc-n", "oc-b")}
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        open(a.out, "w").write(s + "\n")


if __name__ == "__main__":
    main()
