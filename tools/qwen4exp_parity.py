#!/usr/bin/env python3
"""qwen4exp token parity report (DESIGN.md section 5.2, S set).

    qwen4exp_parity.py --out REPORT.json --run NAME:ORACLE_DIR:LOGITS.f32[:LOGITS_RERUN.f32] ...
                       [--mode LABEL] [--first-equal 16] [--late-margin 0.05]

ORACLE_DIR is a qwen4exp_dump output (tokens.json, logits_top5.json, manifest.json) made with
--n-gen N. LOGITS.f32 is our engine's --dump-logits file of the same prompt run greedily for the
same N tokens: one row of vocab f32 logits per evaluated position (prompt positions, then every
fed-back generated token). Our generated token k is the argmax (lowest id on ties, as the engine
and the oracle do) of row prompt_len - 1 + k, so the file alone fixes our token stream.

Acceptance per prompt: the first --first-equal generated tokens equal the oracle's, and the first
divergence after them sits where the oracle's top-2 logit margin is below --late-margin. With a
rerun logits file, both runs must be byte-identical (determinism).

Standard library only.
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


def one(name, oracle_dir, logits, rerun, vocab, first_equal, late_margin):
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
    ok = first_div is None or (first_div >= first_equal and margin < late_margin)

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
        "acceptance": ok,
        "determinism": det,
        "oracle_dir": oracle_dir,
        "oracle_sha": man.get("oracle_sha"),
        "logits_file": logits,
        "logits_sha256": sha256(logits),
        "positions": positions,
    }


def oracle_self(specs):
    """NAME:REF_ORACLE_DIR:OTHER_ORACLE_DIR -> how two oracle runs of one prompt agree."""
    out = []
    for spec in specs:
        name, a, b = spec.split(":")
        ta, tb = (json.load(open(os.path.join(d, "tokens.json"))) for d in (a, b))
        oa = json.load(open(os.path.join(a, "logits_top5.json")))
        P, ga, gb = len(ta["prompt_ids"]), ta["gen_ids"], tb["gen_ids"]
        k = next((i for i in range(min(len(ga), len(gb))) if ga[i] != gb[i]), None)
        m = None if k is None else oa[P - 1 + k]["top"][0][1] - oa[P - 1 + k]["top"][1][1]
        out.append({"prompt": name, "ref": a, "other": b, "ref_gen": ga, "other_gen": gb,
                    "first_divergence": k, "ref_margin_there": m})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge", nargs="+", metavar="REPORT.json",
                    help="combine per-mode reports into --out instead of running (keys by their mode)")
    ap.add_argument("--oracle-self", action="append", default=[], metavar="NAME:REF_DIR:OTHER_DIR",
                    help="with --merge: record how two oracle runs of a prompt agree (e.g. -ub 512 vs -ub 1)")
    ap.add_argument("--run", action="append", help="NAME:ORACLE_DIR:LOGITS[:RERUN_LOGITS]")
    ap.add_argument("--mode", default="", help="label of the engine mode (e.g. Q4X_ACT_Q8=1)")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--first-equal", type=int, default=16)
    ap.add_argument("--late-margin", type=float, default=0.05)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()

    if args.merge:
        modes = {}
        for path in args.merge:
            with open(path) as f:
                r = json.load(f)
            modes[r["mode"] or os.path.basename(path)] = r
        merged = {"format": "qwen4exp-parity-v1-merged",
                  "ntransformer_sha": git_sha(args.repo),
                  "all_accepted": {k: v["all_accepted"] for k, v in modes.items()},
                  "oracle_self_agreement": oracle_self(args.oracle_self),
                  "modes": modes}
        with open(args.out, "w") as f:
            json.dump(merged, f, indent=1)
        print(f"merged {list(modes)} into {args.out}; accepted: {merged['all_accepted']}")
        return 0
    if not args.run:
        ap.error("--run is required unless --merge is given")

    results = []
    for spec in args.run:
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            print(f"error: bad --run {spec}", file=sys.stderr)
            return 2
        results.append(one(parts[0], parts[1], parts[2], parts[3] if len(parts) == 4 else None, args.vocab,
                           args.first_equal, args.late_margin))
    report = {
        "format": "qwen4exp-parity-v1",
        "mode": args.mode,
        "acceptance_rule": f"first {args.first_equal} generated tokens equal; a later first divergence only "
                           f"where the oracle's top-2 margin < {args.late_margin}; reruns byte-identical",
        "ntransformer_sha": git_sha(args.repo),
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
