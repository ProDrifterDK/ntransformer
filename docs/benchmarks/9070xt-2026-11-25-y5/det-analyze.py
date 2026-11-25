#!/usr/bin/env python3
"""det: determinism summary of session.sh runs.

usage: analyze.py <sessions.jsonl> <out.json> [group_prefix ...]
A group = the sessions whose name starts with the prefix (e.g. "acc-iq-off-"). For every prompt the group's
requests (every session x every pass, warm-up included) must agree on (generated ids hash, last logits row
hash). Reports per group: distinct (ids, logits) pairs per prompt over sessions and within each session,
VRAM tier slots per session, hog MB, device peak vs Q4X_DEVICE_MAX_GB, decode tok/s medians.
Failure modes it catches: a session that differs (distinct > 1), repeated requests in one process that
differ (within-session distinct > 1), a vacuous group (sessions with the same tier only: tiers_distinct
reported; fewer than 2 tiers is flagged), a missing or failed session (rc != 0 or no JSON), and the cap
(peak > cap) per session.
"""
import json
import os
import statistics
import sys


def load(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return json.load(f)


def main():
    log, out, prefixes = sys.argv[1], sys.argv[2], sys.argv[3:]
    sess = [json.loads(l) for l in open(log) if l.strip()]
    d = os.path.dirname(os.path.abspath(log)) + "/sessions"
    res = {}
    ok_all = True
    for pre in prefixes:
        g = [s for s in sess if s["name"].startswith(pre)]
        per_prompt, within, rows, problems = {}, {}, [], []
        tps = {}
        for s in g:
            j = f"{d}/{s['name']}.json"
            if s["rc"] != 0 or not os.path.exists(j):
                problems.append(f"{s['name']}: rc {s['rc']}, json {os.path.exists(j)}")
                continue
            b = load(j)
            cap = float(b["env"].get("Q4X_DEVICE_MAX_GB", "nan"))
            peak = b["device_used_peak_gb"]
            rows.append({"name": s["name"], "hog_mb": s["hog_mb"], "vram_used_held_gb": round(s["vram_used_held"] / 1e9, 3),
                         "vram_tier_slots": b["vram_tier_slots"], "device_peak_gb": peak, "cap_gb": cap,
                         "cap_holds": peak <= cap, "mtp_depth": b["mtp_depth"], "split": b["split"]})
            if peak > cap:
                problems.append(f"{s['name']}: device peak {peak} > cap {cap}")
            for r in b["runs"]:
                key = (r["gen_hash"], r["logits_hash"])
                per_prompt.setdefault(r["prompt"], {}).setdefault(key, []).append(f"{s['name']}#{r['pass']}")
                within.setdefault((s["name"], r["prompt"]), set()).add(key)
                if not r["warmup"]:
                    tps.setdefault(r["prompt"], []).append(r["decode_tok_s"])
        dist = {p: len(v) for p, v in per_prompt.items()}
        win = max((len(v) for v in within.values()), default=0)
        tiers = sorted({r["vram_tier_slots"] for r in rows})
        if len(rows) < 2 or len(tiers) < 2:
            problems.append(f"vacuous: {len(rows)} sessions, tiers {tiers}")
        ok = not problems and all(v == 1 for v in dist.values()) and win == 1
        ok_all = ok_all and ok
        res[pre] = {"ok": ok, "sessions": len(rows), "requests_per_prompt": {p: sum(len(x) for x in v.values()) for p, v in per_prompt.items()},
                    "distinct_ids_logits_per_prompt": dist, "max_distinct_within_one_session": win,
                    "tiers_distinct": tiers, "hog_mb": sorted({r["hog_mb"] for r in rows}),
                    "decode_tok_s_median": {p: round(statistics.median(v), 3) for p, v in tps.items()},
                    "keys": {p: {f"{k[0]}/{k[1]}": v for k, v in kv.items()} for p, kv in per_prompt.items()},
                    "sessions_detail": rows, "problems": problems}
        print(f"{pre}: ok={ok} sessions={len(rows)} distinct={dist} within={win} tiers={tiers} problems={problems}")
    json.dump({"ok": ok_all, "groups": res}, open(out, "w"), indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
