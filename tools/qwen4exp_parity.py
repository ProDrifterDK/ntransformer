#!/usr/bin/env python3
"""qwen4exp token parity report (DESIGN.md section 5.2, S set).

    qwen4exp_parity.py --out REPORT.json --run NAME:ORACLE_DIR:LOGITS.f32[:LOGITS_RERUN.f32] ...
                       --engine-sha SHA [--mode LABEL] [--first-equal 16] [--late-margin 0.05]
                       [--profile auto|q8_0|iq2_xs]

ORACLE_DIR is a qwen4exp_dump output (tokens.json, logits_top5.json, manifest.json) made with
--n-gen N. LOGITS.f32 is our engine's --dump-logits file of the same prompt run greedily for the
same N tokens: one row of vocab f32 logits per evaluated position (prompt positions, then every
fed-back generated token). Our generated token k is the argmax (lowest id on ties, as the engine
and the oracle do) of row prompt_len - 1 + k, so the file alone fixes our token stream.

Acceptance per prompt: the first --first-equal generated tokens equal the oracle's, and the first
divergence after them sits where the oracle's top-2 logit margin is below --late-margin. With a
rerun logits file, both runs must be byte-identical (determinism).

--profile applies the DESIGN-v2b 7.2 S-set row with the per-file oracle self-disagreement floor of
qwen4exp_compare.PROFILES instead (auto: by the oracle manifest's model file): prompt argmax equal
at every position except where the oracle's own top-2 margin is within the floor, and a first
generated divergence only where the oracle margin is within the floor (at most it: each file's floor
is the largest margin at which the oracle disagreed with itself on S1-S5, -ub 1 or Vulkan; prompt
flips are allowed only by a profile that says so).

--engine-sha records the commit of the engine build that produced the logits (the dump's producer,
not this checkout); without it ntransformer_sha is null and tool_sha is this checkout's HEAD.

KL yardstick (DESIGN-v2b 9 Q5, 10 "Quality"):

    qwen4exp_parity.py --out KL.json --kl NAME:REF_DIR:TEST:LABEL ... [--kl-baseline vulkan]

REF_DIR is the llama.cpp CPU oracle dump of a prompt (its result_output.bin: one vocab row of logits
per prompt position, --n-gen 0 or more). TEST is another oracle dump directory (e.g. the Vulkan
build; its prompt ids must equal REF's) or our engine's --dump-logits file of the same prompt ids
(its first prompt_len rows are used). Per position both rows go through a float64 log-softmax and
the tool reports KL(test || ref) = sum p_test (log p_test - log p_ref), KL(ref || test) (llama.cpp
perplexity's --kl-divergence direction) and top-1 agreement. Per LABEL the positions of every prompt
are pooled; the gate is mean KL(label) <= mean KL(baseline label) in both directions, over the set.
Exit 1 when a label misses it. --kl needs numpy (not in the system python); the rest of the tool is
standard library only.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from array import array


def top_k(row, k=5):
    idx = sorted(range(len(row)), key=lambda j: (-row[j], j))[:k]
    return [[j, float(row[j])] for j in idx]


def argmax(row):
    best, bi = None, -1
    for j, v in enumerate(row):
        if v == v and (best is None or v > best):
            best, bi = v, j
    return bi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_rows(path, vocab):
    a = array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if sys.byteorder != "little":
        a.byteswap()
    if len(a) % vocab:
        raise ValueError(f"{path}: {len(a)} floats is not a multiple of vocab {vocab}")
    return [a[i * vocab:(i + 1) * vocab] for i in range(len(a) // vocab)]


def git_sha(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def one(name, oracle_dir, logits, rerun, vocab, first_equal, late_margin, profile=None):
    with open(os.path.join(oracle_dir, "tokens.json")) as f:
        tok = json.load(f)
    with open(os.path.join(oracle_dir, "logits_top5.json")) as f:
        otop = json.load(f)
    with open(os.path.join(oracle_dir, "manifest.json")) as f:
        man = json.load(f)
    prompt, ogen = tok["prompt_ids"], tok["gen_ids"]
    P, N = len(prompt), len(ogen)
    rows = load_rows(logits, vocab)
    if len(rows) != P + N - 1:
        raise ValueError(f"{name}: {len(rows)} logits rows, want prompt {P} + gen {N} - 1")
    ours = [argmax(rows[P - 1 + k]) for k in range(N)]

    positions = []
    for i, row in enumerate(rows):
        o = otop[i] if i < len(otop) else None
        positions.append({
            "pos": i,
            "input_id": prompt[i] if i < P else ours[i - P],
            "oracle_input_id": (o or {}).get("input_id"),
            "ours_top5": top_k(row),
            "oracle_top5": (o or {}).get("top"),
        })

    first_div = next((k for k in range(N) if ours[k] != ogen[k]), None)
    margin = None
    if first_div is not None:
        t = otop[P - 1 + first_div]["top"]
        margin = t[0][1] - t[1][1]
    prompt_argmax_equal = all(positions[i]["ours_top5"][0][0] == otop[i]["top"][0][0] for i in range(P))
    flips = [{"pos": i, "oracle_margin": otop[i]["top"][0][1] - otop[i]["top"][1][1]}
             for i in range(P) if positions[i]["ours_top5"][0][0] != otop[i]["top"][0][0]]
    if profile is None:
        ok = first_div is None or (first_div >= first_equal and margin < late_margin)
    else:
        floor, incl = profile["sset_floor"], profile["sset_floor_inclusive"]
        within = (lambda v: v <= floor) if incl else (lambda v: v < floor)
        flips_ok = all(within(f["oracle_margin"]) for f in flips) if profile["sset_prompt_flips"] else not flips
        ok = flips_ok and (first_div is None or within(margin))

    det = None
    if rerun:
        a, b = sha256(logits), sha256(rerun)
        det = {"rerun": rerun, "sha256": a, "sha256_rerun": b, "byte_identical": a == b}
        ok = ok and a == b
    return {
        "prompt": name,
        "prompt_ids": prompt,
        "oracle_gen": ogen,
        "ours_gen": ours,
        "first_divergence": first_div,
        "oracle_margin_there": margin,
        "ours_at_divergence": None if first_div is None else positions[P - 1 + first_div]["ours_top5"][:2],
        "oracle_at_divergence": None if first_div is None else otop[P - 1 + first_div]["top"][:2],
        "prompt_argmax_equal": prompt_argmax_equal,
        "prompt_argmax_flips": flips,
        "acceptance": ok,
        "determinism": det,
        "oracle_dir": oracle_dir,
        "oracle_sha": man.get("oracle_sha"),
        "logits_file": logits,
        "logits_sha256": sha256(logits),
        "positions": positions,
    }


def margin(top):
    return top[0][1] - top[1][1]


def rel_l2(a_path, b_path):
    """rel-L2 of two raw f32 files of equal size (the prompt-pass result_output), or None."""
    if not (os.path.exists(a_path) and os.path.exists(b_path)) or os.path.getsize(a_path) != os.path.getsize(b_path):
        return None
    a, b = array("f"), array("f")
    with open(a_path, "rb") as f:
        a.frombytes(f.read())
    with open(b_path, "rb") as f:
        b.frombytes(f.read())
    num = sum((x - y) * (x - y) for x, y in zip(a, b))
    den = sum(x * x for x in a)
    return (num / den) ** 0.5 if den else None


def oracle_self(specs):
    """NAME:REF_ORACLE_DIR:OTHER_ORACLE_DIR[:LABEL] -> how two oracle runs of one prompt agree.

    Disagreements are the first differing generated token and every prompt position whose argmax
    differs (same inputs on both sides up to there); each is scored by the ref run's top-2 margin."""
    out = []
    for spec in specs:
        name, a, b, *label = spec.split(":")
        ta, tb = (json.load(open(os.path.join(d, "tokens.json"))) for d in (a, b))
        oa, ob = (json.load(open(os.path.join(d, "logits_top5.json"))) for d in (a, b))
        if ta["prompt_ids"] != tb["prompt_ids"]:
            raise ValueError(f"{name}: the two runs have different prompt ids")
        P, ga, gb = len(ta["prompt_ids"]), ta["gen_ids"], tb["gen_ids"]
        k = next((i for i in range(min(len(ga), len(gb))) if ga[i] != gb[i]), None)
        agreed = range(P - 1, P - 1 + (min(len(ga), len(gb)) if k is None else k))  # gen steps both took
        flips = [{"pos": i, "ref_top2": oa[i]["top"][:2], "other_top2": ob[i]["top"][:2],
                  "ref_margin": margin(oa[i]["top"])}
                 for i in range(P - 1) if oa[i]["top"][0][0] != ob[i]["top"][0][0]]
        out.append({
            "prompt": name, "label": label[0] if label else None, "ref": a, "other": b,
            "ref_gen": ga, "other_gen": gb,
            "first_divergence": k,
            "ref_margin_there": None if k is None else margin(oa[P - 1 + k]["top"]),
            "other_margin_there": None if k is None else margin(ob[P - 1 + k]["top"]),
            "ref_top2_there": None if k is None else oa[P - 1 + k]["top"][:2],
            "other_top2_there": None if k is None else ob[P - 1 + k]["top"][:2],
            # ref top-1 minus the ref logit of the token the other run chose (None: outside the ref top-5)
            "ref_gap_to_other_choice": None if k is None else next(
                (oa[P - 1 + k]["top"][0][1] - v for t, v in oa[P - 1 + k]["top"] if t == gb[k]), None),
            "min_ref_margin_agreed": min((margin(oa[i]["top"]) for i in agreed), default=None),
            "prompt_argmax_flips": flips,
            "prompt_logits_rel_l2": rel_l2(os.path.join(a, "result_output.bin"), os.path.join(b, "result_output.bin")),
        })
    return out


def self_floor(entries):
    """Largest ref margin at which two oracle runs disagreed, per label and overall (DESIGN-v2b 7.2)."""
    by = {}
    for e in entries:
        ms = [e["ref_margin_there"]] if e["ref_margin_there"] is not None else []
        ms += [f["ref_margin"] for f in e["prompt_argmax_flips"]]
        lab = e["label"] or "unlabelled"
        by[lab] = max([by[lab]] + ms if by.get(lab) is not None else ms, default=None)
    vals = [v for v in by.values() if v is not None]
    return {"rule": "largest oracle (ref) top-2 margin at a first generated-token divergence or a prompt "
                    "argmax flip between two oracle runs of an S-set prompt",
            "by_label": by, "value": max(vals) if vals else None}


def kl_entry(spec, vocab, rows_per_block=16):
    """NAME:REF_DIR:TEST:LABEL -> per-position KL both ways and top-1 agreement over the prompt."""
    try:
        import numpy as np
    except ImportError:
        raise SystemExit("--kl needs numpy (e.g. ~/.hermes/venvs/gguf-convert/bin/python)")
    name, ref_dir, test, label = spec.split(":")
    with open(os.path.join(ref_dir, "tokens.json")) as f:
        prompt = json.load(f)["prompt_ids"]
    P = len(prompt)
    if os.path.isdir(test):
        with open(os.path.join(test, "tokens.json")) as f:
            if json.load(f)["prompt_ids"] != prompt:
                raise ValueError(f"{name}: {test} has other prompt ids than {ref_dir}")
        test_file = os.path.join(test, "result_output.bin")
    else:
        test_file = test
    ref_file = os.path.join(ref_dir, "result_output.bin")
    files = {"ref": ref_file, "test": test_file}
    maps = {}
    for k, path in files.items():
        n = os.path.getsize(path) // 4
        if n % vocab or n // vocab < P:
            raise ValueError(f"{name}: {path} holds {n} floats, want at least {P} rows of {vocab}")
        maps[k] = np.memmap(path, dtype="<f4", mode="r", shape=(n // vocab, vocab))[:P]
    kl_tr, kl_rt, top1 = [], [], []
    nonfinite = 0
    for i in range(0, P, rows_per_block):
        r = maps["ref"][i:i + rows_per_block].astype(np.float64)
        t = maps["test"][i:i + rows_per_block].astype(np.float64)
        nonfinite += int((~np.isfinite(t)).sum())
        lr = r - r.max(axis=1, keepdims=True)
        lr -= np.log(np.exp(lr).sum(axis=1, keepdims=True))
        lt = t - t.max(axis=1, keepdims=True)
        lt -= np.log(np.exp(lt).sum(axis=1, keepdims=True))
        d = lt - lr
        kl_tr += (np.exp(lt) * d).sum(axis=1).tolist()
        kl_rt += (np.exp(lr) * -d).sum(axis=1).tolist()
        # argmax picks the lowest id on ties, as the engine and the oracle do
        top1 += (r.argmax(axis=1) == t.argmax(axis=1)).tolist()
    s = sorted(kl_tr)
    return {
        "prompt": name, "label": label, "ref": ref_file, "test": test_file, "positions": P,
        "test_sha256": sha256(test_file), "test_nonfinite": nonfinite,
        "kl_test_ref_mean": sum(kl_tr) / P, "kl_ref_test_mean": sum(kl_rt) / P,
        "kl_test_ref_median": s[P // 2], "kl_test_ref_p99": s[min(P - 1, int(0.99 * P))], "kl_test_ref_max": s[-1],
        "top1_agree": sum(top1) / P,
        "kl_test_ref": kl_tr, "kl_ref_test": kl_rt,
    }


def kl_report(specs, vocab, baseline):
    entries = [kl_entry(s, vocab) for s in specs]
    labels = {}
    for e in entries:
        lab = labels.setdefault(e["label"], {"prompts": [], "positions": 0, "kl_test_ref_sum": 0.0,
                                             "kl_ref_test_sum": 0.0, "top1_sum": 0.0, "nonfinite": 0,
                                             "kl_test_ref_max": 0.0, "kl_ref_test_max": 0.0})
        lab["prompts"].append(e["prompt"])
        lab["positions"] += e["positions"]
        lab["kl_test_ref_sum"] += e["kl_test_ref_mean"] * e["positions"]
        lab["kl_ref_test_sum"] += e["kl_ref_test_mean"] * e["positions"]
        lab["top1_sum"] += e["top1_agree"] * e["positions"]
        lab["nonfinite"] += e["test_nonfinite"]
        lab["kl_test_ref_max"] = max(lab["kl_test_ref_max"], e["kl_test_ref_max"])
        lab["kl_ref_test_max"] = max(lab["kl_ref_test_max"], max(e["kl_ref_test"]))
    summary = {}
    for k, lab in labels.items():
        n = lab["positions"]
        summary[k] = {"prompts": lab["prompts"], "positions": n, "kl_test_ref_mean": lab["kl_test_ref_sum"] / n,
                      "kl_ref_test_mean": lab["kl_ref_test_sum"] / n, "top1_agree": lab["top1_sum"] / n,
                      "kl_test_ref_max": lab["kl_test_ref_max"], "kl_ref_test_max": lab["kl_ref_test_max"],
                      "nonfinite": lab["nonfinite"]}
    gate = {}
    base = summary.get(baseline)
    for k, v in summary.items():
        if k == baseline or base is None:
            continue
        same_set = sorted(v["prompts"]) == sorted(base["prompts"])
        gate[k] = {"same_prompts_as_baseline": same_set,
                   "kl_test_ref": [v["kl_test_ref_mean"], base["kl_test_ref_mean"]],
                   "kl_ref_test": [v["kl_ref_test_mean"], base["kl_ref_test_mean"]],
                   "pass": same_set and v["nonfinite"] == 0 and v["kl_test_ref_mean"] <= base["kl_test_ref_mean"]
                   and v["kl_ref_test_mean"] <= base["kl_ref_test_mean"]}
    return {"format": "qwen4exp-kl-v1",
            "rule": f"per label, mean over every position of every prompt: KL(test || ref) and KL(ref || test) "
                    f"each <= the '{baseline}' label's (ref = llama.cpp CPU oracle); no non-finite logits",
            "baseline": baseline, "summary": summary, "gate": gate,
            "all_pass": bool(gate) and all(g["pass"] for g in gate.values()), "entries": entries}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kl", action="append", default=[], metavar="NAME:REF_DIR:TEST:LABEL",
                    help="KL of TEST (oracle dump dir or engine --dump-logits file) against the CPU oracle REF_DIR")
    ap.add_argument("--kl-baseline", default="vulkan", help="label the other --kl labels are gated against")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", nargs="+", metavar="REPORT.json",
                    help="combine per-mode reports into --out instead of running (keys by their mode)")
    ap.add_argument("--oracle-self", action="append", default=[], metavar="NAME:REF_DIR:OTHER_DIR[:LABEL]",
                    help="with --merge or --update: record how two oracle runs of a prompt agree "
                         "(e.g. -ub 512 vs -ub 1, CPU vs Vulkan)")
    ap.add_argument("--update", metavar="MERGED.json",
                    help="rewrite only the oracle_self_agreement and self_disagreement_floor of a merged "
                         "report from the --oracle-self runs into --out (modes kept as they are)")
    ap.add_argument("--run", action="append", help="NAME:ORACLE_DIR:LOGITS[:RERUN_LOGITS]")
    ap.add_argument("--mode", default="", help="label of the engine mode (e.g. Q4X_ACT_Q8=1)")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--first-equal", type=int, default=16)
    ap.add_argument("--late-margin", type=float, default=0.05)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--engine-sha", help="commit of the engine build that produced the logits")
    ap.add_argument("--profile", help="per-file S-set rule from qwen4exp_compare.PROFILES (auto: by the oracle "
                                      "manifest's model file)")
    args = ap.parse_args()
    tool_sha = git_sha(args.repo)
    if not args.engine_sha:
        print("warning: no --engine-sha: ntransformer_sha is recorded as null", file=sys.stderr)

    if args.kl:
        try:
            rep = kl_report(args.kl, args.vocab, args.kl_baseline)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        rep["ntransformer_sha"], rep["tool_sha"] = args.engine_sha, tool_sha
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=1)
        for e in rep["entries"]:
            print(f"{e['label']:>14} {e['prompt']:>8}: KL(test||ref) {e['kl_test_ref_mean']:.6f}  "
                  f"KL(ref||test) {e['kl_ref_test_mean']:.6f}  top1 {e['top1_agree']:.4f}  ({e['positions']} pos)")
        for k, v in rep["summary"].items():
            g = rep["gate"].get(k)
            print(f"{k:>14} set: KL(test||ref) {v['kl_test_ref_mean']:.6f}  KL(ref||test) {v['kl_ref_test_mean']:.6f}  "
                  f"top1 {v['top1_agree']:.4f}  max {v['kl_test_ref_max']:.6f} / {v['kl_ref_test_max']:.6f}  "
                  f"({v['positions']} pos)"
                  + ("" if g is None else f"  -> {'PASS' if g['pass'] else 'FAIL'} vs {args.kl_baseline}"))
        print(f"all pass: {rep['all_pass']}")
        return 0 if rep["all_pass"] else 1

    if args.update:
        with open(args.update) as f:
            merged = json.load(f)
        merged["oracle_self_agreement"] = oracle_self(args.oracle_self)
        merged["self_disagreement_floor"] = self_floor(merged["oracle_self_agreement"])
        with open(args.out, "w") as f:
            json.dump(merged, f, indent=1)
        for e in merged["oracle_self_agreement"]:
            d = e["first_divergence"]
            print(f"{e['prompt']} {e['label']}: first divergence {'none' if d is None else d}"
                  + ("" if d is None else f" (ref margin {e['ref_margin_there']:.4f}, other {e['other_margin_there']:.4f})")
                  + f", prompt argmax flips {len(e['prompt_argmax_flips'])}, prompt logits rel-L2 "
                  + ("n/a" if e["prompt_logits_rel_l2"] is None else f"{e['prompt_logits_rel_l2']:.3e}"))
        print(f"self-disagreement floor: {merged['self_disagreement_floor']}")
        return 0
    if args.merge:
        modes = {}
        for path in args.merge:
            with open(path) as f:
                r = json.load(f)
            modes[r["mode"] or os.path.basename(path)] = r
        merged = {"format": "qwen4exp-parity-v1-merged",
                  "ntransformer_sha": args.engine_sha, "tool_sha": tool_sha,
                  "all_accepted": {k: v["all_accepted"] for k, v in modes.items()},
                  "oracle_self_agreement": oracle_self(args.oracle_self),
                  "modes": modes}
        merged["self_disagreement_floor"] = self_floor(merged["oracle_self_agreement"])
        with open(args.out, "w") as f:
            json.dump(merged, f, indent=1)
        print(f"merged {list(modes)} into {args.out}; accepted: {merged['all_accepted']}")
        return 0
    if not args.run:
        ap.error("--run is required unless --merge is given")

    results = []
    prof_name, prof = None, None
    for spec in args.run:
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            print(f"error: bad --run {spec}", file=sys.stderr)
            return 2
        if args.profile:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import qwen4exp_compare
            prof_name, prof = qwen4exp_compare.profile_for(parts[1], args.profile)
        results.append(one(parts[0], parts[1], parts[2], parts[3] if len(parts) == 4 else None, args.vocab,
                           args.first_equal, args.late_margin, prof))
    if prof is None:
        rule = (f"first {args.first_equal} generated tokens equal; a later first divergence only "
                f"where the oracle's top-2 margin < {args.late_margin}; reruns byte-identical")
    else:
        rel = "<=" if prof["sset_floor_inclusive"] else "<"
        flips = (f"prompt argmax equal except where the oracle margin {rel} {prof['sset_floor']}"
                 if prof["sset_prompt_flips"] else "prompt argmax equal at every position")
        rule = (f"7.2 S-set row, profile {prof_name}: {flips}; a first generated divergence only where the oracle margin {rel} "
                f"{prof['sset_floor']} (the oracle's self-disagreement floor on this file); reruns byte-identical")
    report = {
        "format": "qwen4exp-parity-v1",
        "mode": args.mode,
        "acceptance_rule": rule,
        "profile": prof_name,
        "ntransformer_sha": args.engine_sha,
        "tool_sha": tool_sha,
        "oracle_sha": sorted({r["oracle_sha"] for r in results}),
        "all_accepted": all(r["acceptance"] for r in results),
        "prompts": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for r in results:
        d = r["first_divergence"]
        line = f"{r['prompt']}: first divergence {'none' if d is None else d}"
        if d is not None:
            line += f" (oracle margin {r['oracle_margin_there']:.4f})"
        line += f", prompt argmax equal {r['prompt_argmax_equal']}"
        if r["determinism"]:
            line += f", rerun identical {r['determinism']['byte_identical']}"
        print(line + f" -> {'ACCEPT' if r['acceptance'] else 'REJECT'}")
    print(f"all accepted: {report['all_accepted']}")
    return 0 if report["all_accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
