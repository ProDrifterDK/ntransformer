#!/usr/bin/env python3
"""q10 A/B summary. Files <dir>/ab-c<cycle>-<cfg>-<model>.json (bench JSON, one warm-up + one measured pass).
Per model, config (OFF default, CH adaptive chunking, P2C v2 prefetch + chunking, P1C v1 prefetch + chunking) and prompt: medians over cycles of
the measured pass (decode tok/s, work ms, SSD wait ms, VRAM hit, file MB/token), and the speedup of each
config vs OFF per prompt (ratio of medians) and per file (geometric mean over prompts).
Prefetch precision is parsed from the stats line (stats_line_last: the last measured request).
Checks, any failure exits 1:
  C1 the generated ids of every request are identical across configs (gpu split: prefetch and chunking
     change only which tier holds an expert, never the bits; a piece read to the wrong place changes them)
  C2 every P1C/P2C run reports predictions taken and precision > 3 x n_used / n_expert (10 / 512): a
     prediction from the wrong layer's router scores at chance
usage: ab_sum.py <dumps/q10 dir> [--json out]"""
import glob
import json
import math
import os
import re
import statistics as stt
import sys

d = sys.argv[1]
out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
CHANCE = 10 / 512
rows, gens, fails = {}, {}, []
res = {"configs": {}, "speedup_vs_off": {}, "precision": {}, "checks": {}}
pre = re.compile(r"prefetch: (\d+) of (\d+) predictions in time, precision ([0-9.]+) \(outside VRAM ([0-9.]+) of (\d+) ids\), "
                 r"reads issued (\d+), skipped (\d+), dropped (\d+), demand waits on a prefetch (\d+)")
for f in sorted(glob.glob(os.path.join(d, "ab-c*-*-*.json"))):
    cyc, cfg, model = os.path.basename(f)[3:-5].split("-")
    j = json.load(open(f))
    m = pre.search(j.get("stats_line_last", ""))
    if cfg in ("P1C", "P2C", "P3C"):
        ok = bool(m) and int(m.group(1)) > 0 and float(m.group(3)) > 3 * CHANCE
        res["checks"][f"C2 {os.path.basename(f)} precision > 3x chance"] = ok
        if not ok:
            fails.append(f"C2 {f}")
        if m:
            res["precision"].setdefault(model, {}).setdefault(cfg, []).append(
                {"cycle": cyc, "taken": int(m.group(1)), "expected": int(m.group(2)), "precision": float(m.group(3)),
                 "precision_outside_vram": float(m.group(4)), "ids_outside_vram": int(m.group(5)),
                 "issued": int(m.group(6)), "skipped": int(m.group(7)), "dropped": int(m.group(8)),
                 "demand_waits_on_prefetch": int(m.group(9))})
    elif m:
        fails.append(f"prefetch stats in a {cfg} run: {f}")
    for r in j["runs"]:
        gens.setdefault((model, r["prompt"], r["pass"]), {}).setdefault(cfg, set()).add(tuple(r["gen_ids"]))
        if r["warmup"]:
            continue
        rows.setdefault((model, cfg, r["prompt"]), []).append(dict(r, cycle=cyc))
for (model, cfg, p), rs in sorted(rows.items()):
    def med(k):
        return round(stt.median(x[k] for x in rs), 3)
    res["configs"].setdefault(model, {}).setdefault(cfg, {})[p] = {
        "n": len(rs), "decode_tok_s": med("decode_tok_s"), "decode_tok_s_all": [x["decode_tok_s"] for x in rs],
        "work_ms": med("work_ms"), "ssd_wait_ms": med("ssd_wait_ms"), "vram_hit": med("vram_hit"),
        "file_mb_per_token": med("file_mb_per_token")}
for model, by in res["configs"].items():
    off = by.get("OFF", {})
    for cfg, ps in by.items():
        if cfg == "OFF":
            continue
        ratios = {p: round(v["decode_tok_s"] / off[p]["decode_tok_s"], 4) for p, v in ps.items() if p in off}
        g = math.exp(sum(math.log(x) for x in ratios.values()) / len(ratios)) if ratios else float("nan")
        res["speedup_vs_off"].setdefault(model, {})[cfg] = {"per_prompt": ratios, "geomean": round(g, 4),
                                                            "min": min(ratios.values()) if ratios else None}
for (model, p, ps), by in sorted(gens.items()):
    allg = set().union(*by.values())
    ok = len(allg) == 1
    res["checks"][f"C1 {model} {p} pass {ps} identical ids across configs"] = ok
    if not ok:
        fails.append(f"C1 {model} {p} pass {ps}")
txt = json.dumps(res, indent=1)
print(txt)
if out:
    open(out, "w").write(txt + "\n")
print("FAIL: " + "; ".join(fails) if fails else "all checks PASS")
sys.exit(1 if fails else 0)
