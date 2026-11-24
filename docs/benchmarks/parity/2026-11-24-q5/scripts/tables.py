#!/usr/bin/env python3
"""Summary tables of the Q5 artifact (reads the reports next to this directory's parent).
usage: tables.py <artifact dir>  -> markdown on stdout and summary.json in the artifact dir"""
import json
import os
import re
import sys

A = sys.argv[1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "tools"))
from qwen4exp_compare import PROFILES  # noqa: E402
MODES = {"pc": "parity-cpu", "pg": "parity-gpu", "mx": "mixed-fixed"}
FILES = {"q8": "Q8_0", "iq2": "IQ2_XS"}
out = {}


def load(name):
    p = os.path.join(A, name)
    return json.load(open(p)) if os.path.exists(p) else None


def forced(m, md):
    p = os.path.join(A, f"forced-{m}-{md}.txt")
    if not os.path.exists(p):
        return None
    t = open(p).read()
    c = re.search(r"compared (\d+) tensors, (\d+) failing", t)
    r = re.search(r"router top-10 sets: (\d+)/(\d+)", t)
    return {"tensors": int(c.group(1)), "failing": int(c.group(2)), "router": f"{r.group(1)}/{r.group(2)}"}


def free(m, md):
    j = load(f"free-{m}-{md}.json")
    if j is None:
        return None
    rows = {r["key"]: r for r in j["results"]}
    return {"l_last_47": rows["l_last-47"]["rel_l2"], "l_last_47_bar": rows["l_last-47"]["tol"]["rel_l2"],
            "logits": rows["result_output"]["rel_l2"], "logits_bar": rows["result_output"]["tol"]["rel_l2"],
            "router_same": j["router"]["same"], "router_outside_escape": j["router"]["outside_escape"],
            "pass": j["status"] == "pass" if isinstance(j.get("status"), str) else j.get("first_failing_tensor") is None}


lines = []
for m, fname in FILES.items():
    tok = load(f"tokens-{m}.json")
    kl = load(f"kl-{m}.json")
    lines.append(f"### {fname}\n")
    lines.append("| Row | parity-cpu | parity-gpu | mixed-fixed |")
    lines.append("|---|---|---|---|")
    row = {k: [] for k in ("forced", "free", "sset", "det", "kl")}
    for md in MODES:
        f = forced(m, md)
        row["forced"].append("n/a" if f is None else f"{f['tensors'] - f['failing']}/{f['tensors']} pass, router {f['router']}")
        fr = free(m, md)
        row["free"].append("n/a" if fr is None else
                           f"l_last-47 {fr['l_last_47']:.3e} / logits {fr['logits']:.3e} (bars {fr['l_last_47_bar']:.3e} / {fr['logits_bar']:.3e}); "
                           f"router {fr['router_same']}/384, {fr['router_outside_escape']} outside escape: {'pass' if fr['pass'] else 'FAIL'}")
        mode = (tok or {}).get("modes", {}).get(f"{m} {md} Q4X_ACT_Q8=1")
        if mode is None:
            row["sset"].append("n/a")
            row["det"].append("n/a")
        else:
            prof = PROFILES[mode["profile"]]
            floor, incl = prof["sset_floor"], prof["sset_floor_inclusive"]
            outside = (lambda v: v > floor) if incl else (lambda v: v >= floor)
            bad = []
            for p in mode["prompts"]:
                if not p["acceptance"]:
                    why = []
                    if p["first_divergence"] is not None and outside(p["oracle_margin_there"]):
                        why.append(f"step {p['first_divergence']} at margin {p['oracle_margin_there']:.3f}")
                    why += [f"prompt pos {x['pos']} at margin {x['oracle_margin']:.3f}" for x in p["prompt_argmax_flips"]
                            if not prof["sset_prompt_flips"] or outside(x["oracle_margin"])]
                    if p["determinism"] and not p["determinism"]["byte_identical"]:
                        why.append("rerun differs")
                    bad.append(f"{p['prompt']}: {', '.join(why)}")
            row["sset"].append(("ACCEPT 5/5" if mode["all_accepted"] else "REJECT: " + "; ".join(bad)))
            dets = [p["determinism"] for p in mode["prompts"] if p["determinism"]]
            row["det"].append(f"{sum(d['byte_identical'] for d in dets)}/{len(dets)} byte-identical" if dets else "n/a")
        if kl and md in kl["summary"]:
            s, b = kl["summary"][md], kl["summary"]["vulkan"]
            row["kl"].append(f"{s['kl_test_ref_mean']:.5f} / {s['kl_ref_test_mean']:.5f} vs Vulkan {b['kl_test_ref_mean']:.5f} / "
                             f"{b['kl_ref_test_mean']:.5f}: {'PASS' if kl['gate'][md]['pass'] else 'FAIL'}")
        else:
            row["kl"].append("not measured")
    names = {"forced": "Forced S1, per-op 7.2 rows (1316 tensors)", "free": "Free-running S1 (router, l_last-47, logits)",
             "sset": "S-set tokens S1-S5 (profile floor)", "det": "Two runs bitwise equal (S1-S5 logits)",
             "kl": "KL set, KL(ours ‖ cpu) / KL(cpu ‖ ours)"}
    for k, v in row.items():
        lines.append(f"| {names[k]} | " + " | ".join(v) + " |")
    lines.append("")
    out[m] = row
print("\n".join(lines))
json.dump(out, open(os.path.join(A, "summary.json"), "w"), indent=1)
