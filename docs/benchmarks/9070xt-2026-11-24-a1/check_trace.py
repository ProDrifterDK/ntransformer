#!/usr/bin/env python3
"""A1: checks an engine routing trace (Q4X_TRACE: n_past, layer, ids, weights, sources V/R/N) of an
approximate mode against the mode's definition. Failure modes it catches:
  tail R  - a rank < R dropped (a line with fewer than R entries); an expert outside VRAM kept at
            rank >= R (after compaction every entry past index R must be a VRAM hit); the dropped
            weight renormalised over the rest (a short line's weights must sum below a full line's);
            the mode silently off (no short line at all).
  prior   - weights not renormalised over the picked experts (every line must sum like the exact
            router); the bias not applied (VRAM share of the routed entries must exceed --min-vram).
  exact   - the reference: every line has n_used entries and sums to the same value.
usage: check_trace.py <trace> tail <R> | prior <min_vram_share> | exact
Prints a JSON verdict; exit 1 on a failed check.
"""
import json
import sys


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        sys.exit(2)
    lines = []
    for raw in open(a[0]):
        f = raw.rstrip("\n").split("\t")
        if len(f) < 5:
            continue
        ids = [int(x) for x in f[2].split(",") if x]
        w = [float(x) for x in f[3].split(",") if x]
        src = f[4]
        lines.append((ids, w, src))
    if not lines:
        sys.exit("empty trace")
    n_used = max(len(i) for i, _, _ in lines)
    full = [sum(w) for i, w, _ in lines if len(i) == n_used]
    if not full:
        sys.exit("no line with n_used entries")
    s_full = sorted(full)[len(full) // 2]
    mode = a[1]
    bad = []
    r: dict = {"lines": len(lines), "n_used": n_used, "full_weight_sum_median": s_full}
    if mode == "tail":
        R = int(a[2])
        short = [(i, w, s) for i, w, s in lines if len(i) < n_used]
        r["short_lines"] = len(short)
        r["dropped_entries"] = sum(n_used - len(i) for i, _, _ in short)
        for k, (i, w, s) in enumerate(lines):
            if len(i) < R:
                bad.append(f"line {k}: {len(i)} entries < R {R}")
            if any(c != "V" for c in s[R:]):
                bad.append(f"line {k}: non-VRAM entry kept at rank >= {R}: {s}")
            if len(i) < n_used and not sum(w) < s_full - 1e-7:
                bad.append(f"line {k}: short line sums {sum(w)} >= full {s_full} (renormalised?)")
        if not short:
            bad.append("no entry dropped: the mode did nothing")
    elif mode == "prior":
        need = float(a[2])
        v = sum(s.count("V") for _, _, s in lines)
        tot = sum(len(s) for _, _, s in lines)
        r["vram_share"] = v / tot
        if v / tot < need:
            bad.append(f"VRAM share {v / tot:.4f} < {need}")
        for k, (i, w, s) in enumerate(lines):
            if len(i) != n_used or abs(sum(w) - s_full) > 1e-5 * max(1.0, abs(s_full)):
                bad.append(f"line {k}: {len(i)} entries, weights sum {sum(w)} vs {s_full}")
    elif mode == "exact":
        v = sum(s.count("V") for _, _, s in lines)
        r["vram_share"] = v / sum(len(s) for _, _, s in lines)
        for k, (i, w, s) in enumerate(lines):
            if len(i) != n_used or abs(sum(w) - s_full) > 1e-5 * max(1.0, abs(s_full)):
                bad.append(f"line {k}: {len(i)} entries, weights sum {sum(w)}")
    else:
        sys.exit("mode tail|prior|exact")
    r["failures"] = len(bad)
    r["first_failures"] = bad[:5]
    r["verdict"] = "PASS" if not bad else "FAIL"
    print(json.dumps(r))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
