#!/usr/bin/env python3
"""q9 A/B summary: per config (S static, A adaptive, L learned) and prompt, medians over cycles of the
measured passes: decode tok/s, work ms, SSD wait ms, VRAM hit, file MB/token, swap boundary ms/token,
swaps, swap reads, prompt s. Checks (gpu split: bits do not depend on residency):
  C1 every config's generated ids equal per prompt (a swap that copies wrong bytes changes them)
  C2 swap rounds = floor(committed / 16) in A/L; none in S
usage: ab_sum.py <dumps/q9 dir> [tag=ab] [--json out]"""
import glob
import json
import os
import statistics as stt
import sys

d = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "ab"
out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
rows = {}
gens = {}
seq = {}
fails = []
res = {"configs": {}, "checks": {}}
PLEN = {"S1": 8, "S2": 15, "P512": 512, "S3chat": 20, "P1chat76": 76}
for f in sorted(glob.glob(os.path.join(d, f"{tag}-c*-*.json"))):
    cyc, cfg = os.path.basename(f)[len(tag) + 1:-5].split("-")
    j = json.load(open(f))
    # C2 cadence: every forward step commits one token; a request's decode phase (after mark_stats)
    # must run exactly the rounds of the multiples of `every` its steps cross.
    every = int(j["env"].get("Q4X_SWAP_EVERY", "16"))
    committed, c2 = 0, True
    for r in j["runs"]:
        committed += PLEN[r["prompt"]]
        start = committed
        committed += r["decode_steps"]
        want = 0 if every == 0 else committed // every - start // every
        if r["swap_rounds"] != want:
            c2 = False
            print(f"C2 FAIL {os.path.basename(f)} {r['prompt']} pass {r['pass']}: rounds {r['swap_rounds']} want {want}")
    res["checks"][f"C2 {os.path.basename(f)} cadence"] = c2
    if not c2:
        fails.append(f)
    for r in j["runs"]:
        gens.setdefault(r["prompt"], {}).setdefault(cfg, set()).add(tuple(r["gen_ids"]))
        seq.setdefault(cfg, {})[(cyc, r["pass"], r["prompt"])] = (tuple(r["gen_ids"]), j["vram_tier_slots"])
        if r["warmup"]:   # the cold pass: the first requests after load, where the profile decides the arena
            rows.setdefault((cfg + "-cold", r["prompt"]), []).append(dict(r, cycle=cyc))
            continue
        rows.setdefault((cfg, r["prompt"]), []).append(dict(r, cycle=cyc))
for (cfg, p), rs in sorted(rows.items()):
    def med(k):
        return round(stt.median(x[k] for x in rs), 3)
    res["configs"].setdefault(cfg, {})[p] = {
        "n": len(rs), "decode_tok_s": med("decode_tok_s"), "decode_tok_s_all": [x["decode_tok_s"] for x in rs],
        "work_ms": med("work_ms"), "ssd_wait_ms": med("ssd_wait_ms"), "vram_hit": med("vram_hit"),
        "file_mb_per_token": med("file_mb_per_token"), "h2d_mb_per_token": med("h2d_mb_per_token"),
        "swap_ms_per_token": med("swap_ms"), "swaps": med("swaps"), "swap_reads": med("swap_reads"),
        "swap_rounds": med("swap_rounds"), "prompt_s": med("prompt_s")}
for p, by in gens.items():
    allg = set().union(*by.values())
    res["checks"][f"C1 {p} identical ids across configs (gpu split only)"] = len(allg) == 1
    if len(allg) != 1 and tag != "hy":
        fails.append(p)
# C3 (I7): the profile only seeds the RAM arena, so A (Strata's profile) and L (learned) give the same
# ids in every split mode for the same request position (cycle, pass) and the same VRAM tier size (the
# tier is sized at load from the sysfs device use, which includes the desktop: an input of I7).
n3 = bad3 = skip3 = 0
for (cyc, ps, p), a in seq.get("A", {}).items():
    lrun = seq.get("L", {}).get((cyc, ps, p))
    if not lrun:
        continue
    if a[1] != lrun[1]:
        skip3 += 1
        continue
    n3 += 1
    if a[0] != lrun[0]:
        bad3 += 1
        print(f"C3 FAIL cycle {cyc} pass {ps} {p}: A and L ids differ")
res["checks"]["C3 A == L ids at equal tier size"] = f"{n3 - bad3}/{n3} equal, {skip3} skipped (tier sizes differ)"
if bad3:
    fails.append("C3")
txt = json.dumps(res, indent=1)
print(txt)
for cfg in sorted(res["configs"]):
    for p, v in res["configs"][cfg].items():
        print(f"{cfg} {p:5s} tok/s {v['decode_tok_s']:7.2f} {v['decode_tok_s_all']} work {v['work_ms']:6.1f} wait {v['ssd_wait_ms']:5.1f} "
              f"vram {v['vram_hit']:.4f} fileMB {v['file_mb_per_token']:6.2f} swap {v['swap_ms_per_token']:.3f} ms/tok "
              f"swaps {v['swaps']:.0f} reads {v['swap_reads']:.0f} rounds {v['swap_rounds']:.0f} prompt {v['prompt_s']:.2f}s")
if out:
    open(out, "w").write(txt + "\n")
sys.exit(1 if fails else 0)
