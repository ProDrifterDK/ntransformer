#!/usr/bin/env python3
"""a1 A/B summary. Files <dir>/ab-c<cycle>-<mode>.json (bench JSON, one warm-up + one measured pass, IQ2_XS).
Per mode (EXACT, TAIL = Q4X_ROUTE_TAIL_SKIP=7, PRIOR = Q4X_ROUTE_PRIOR=1.5, HCQ8 = Q4X_HC_Q8=1) and prompt:
medians over cycles of the measured pass (decode tok/s, work ms, SSD wait ms, VRAM hit, file MB/token), the
speedup vs EXACT (ratio of medians; per-cycle ratios of the interleaved runs too) and its geometric mean.
Checks, any failure exits 1:
  C1 a mode's generated ids per prompt and pass are identical across the cycles that got the same VRAM tier
     (slot count): the routing modes depend on VRAM residency, which evolves the same way in processes with
     equal tiers. The tier moves by a few slots between processes on this box (the sysfs free figure counts
     the desktop); TAIL / PRIOR outputs that change with it are listed under "differ_across_tiers" (info).
  C1b EXACT and HCQ8 (exact routing, gpu split) are identical across every cycle, whatever the tier
  C2 the bench JSON names the mode: "approximate" is [] for EXACT and the mode's entry otherwise; TAIL drops
     entries (tail_skipped > 0), HCQ8 quantizes 192 projections, the others none
--prefix q8: the Q8_0 runs q8-c<cycle>-<mode>.json instead (queue_q8.sh; no HCQ8 there).
usage: ab_sum.py <dumps/a1 dir> [--prefix ab|q8] [--json out]"""
import glob
import json
import math
import os
import statistics as stt
import sys

d = sys.argv[1]
out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
pfx = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else "ab"
WANT = {"EXACT": [], "TAIL": ["route_tail_skip=7"], "PRIOR": ["route_prior=1.5"], "HCQ8": ["hc_q8"]}
rows, gens, tiers, fails = {}, {}, {}, []
res = {"modes": {}, "speedup_vs_exact": {}, "checks": {}}
for f in sorted(glob.glob(os.path.join(d, pfx + "-c*-*.json"))):
    cyc, mode = os.path.basename(f)[len(pfx) + 1:-5].split("-")
    j = json.load(open(f))
    ok = (j.get("approximate") == WANT[mode] and (j.get("tail_skipped", 0) > 0) == (mode == "TAIL")
          and j.get("hc_q8_tensors", 0) == (192 if mode == "HCQ8" else 0))
    res["checks"][f"C2 {os.path.basename(f)} names the mode"] = ok
    if not ok:
        fails.append(f"C2 {f}: approximate {j.get('approximate')} tail_skipped {j.get('tail_skipped')} "
                     f"hc_q8_tensors {j.get('hc_q8_tensors')}")
    for r in j["runs"]:
        gens.setdefault((mode, r["prompt"], r["pass"]), set()).add(tuple(r["gen_ids"]))
        tiers.setdefault((mode, r["prompt"], r["pass"], j["vram_tier_slots"]), set()).add(tuple(r["gen_ids"]))
        if not r["warmup"]:
            rows.setdefault((mode, r["prompt"]), []).append(dict(r, cycle=cyc))
for (mode, p), rs in sorted(rows.items()):
    def med(k):
        return round(stt.median(x[k] for x in rs), 3)
    res["modes"].setdefault(mode, {})[p] = {
        "n": len(rs), "decode_tok_s": med("decode_tok_s"), "decode_tok_s_all": [x["decode_tok_s"] for x in rs],
        "work_ms": med("work_ms"), "ssd_wait_ms": med("ssd_wait_ms"), "vram_hit": med("vram_hit"),
        "file_mb_per_token": med("file_mb_per_token")}
ex = res["modes"].get("EXACT", {})
for mode, ps in res["modes"].items():
    if mode == "EXACT":
        continue
    ratios = {p: round(v["decode_tok_s"] / ex[p]["decode_tok_s"], 4) for p, v in ps.items() if p in ex}
    per_cycle = {}
    for p in ps:
        a = {x["cycle"]: x["decode_tok_s"] for x in rows.get((mode, p), [])}
        b = {x["cycle"]: x["decode_tok_s"] for x in rows.get(("EXACT", p), [])}
        per_cycle[p] = [round(a[c] / b[c], 4) for c in sorted(a) if c in b]
    g = math.exp(sum(math.log(x) for x in ratios.values()) / len(ratios)) if ratios else float("nan")
    res["speedup_vs_exact"][mode] = {"per_prompt": ratios, "per_cycle": per_cycle, "geomean": round(g, 4)}
for (mode, p, ps, slots), s in sorted(tiers.items()):
    ok = len(s) == 1
    res["checks"][f"C1 {mode} {p} pass {ps} tier {slots} identical ids across cycles"] = ok
    if not ok:
        fails.append(f"C1 {mode} {p} pass {ps} tier {slots}: {len(s)} distinct outputs")
differ, across = {}, {}
for (mode, p, ps), s in sorted(gens.items()):
    if mode in ("EXACT", "HCQ8"):
        ok = len(s) == 1
        res["checks"][f"C1b {mode} {p} pass {ps} identical ids across every cycle"] = ok
        if not ok:
            fails.append(f"C1b {mode} {p} pass {ps}: {len(s)} distinct outputs")
    elif len(s) > 1:
        across.setdefault(mode, []).append(f"{p} pass {ps}: {len(s)} outputs")
    e = gens.get(("EXACT", p, ps))
    if mode != "EXACT" and e and len(e) == 1 and len(s) == 1:
        a, b = next(iter(s)), next(iter(e))
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        differ.setdefault(mode, {})[f"{p} pass {ps}"] = first
res["first_token_differing_from_exact"] = differ
res["differ_across_tiers"] = across
txt = json.dumps(res, indent=1)
print(txt)
if out:
    open(out, "w").write(txt + "\n")
print("FAIL: " + "; ".join(fails) if fails else "all checks PASS")
sys.exit(1 if fails else 0)
