#!/usr/bin/env python3
"""P3 C-set verdict from poshash.py JSONs (stdlib only).

usage: cset_compare.py <out.json> <set-name>=<run.json>,<run.json>,... [...]
Failure modes and checks, per set (one file, one prompt, chunks 8192 / 2048 / 64 / 3 / 1):
  C1 a chunk changes the bits: every run's per-position sha256 list equal to the first run's
  C2 a run lost positions (short stream, crash): same position count, no SHORT row
  C3 out-of-bounds poison: 0 non-finite values
Exit 0 when every check passes, 1 otherwise. A failing set names its first differing position.
"""
import json
import sys


def main():
    out, sets, ok, res = sys.argv[1], sys.argv[2:], True, {}
    for s in sets:
        name, files = s.split("=", 1)
        runs = [(f, json.load(open(f))) for f in files.split(",")]
        ref = runs[0][1]
        r = {"runs": {}, "pass": True}
        for f, d in runs:
            first = next((i for i, (a, b) in enumerate(zip(d["rows"], ref["rows"])) if a != b), None)
            if first is None and len(d["rows"]) != len(ref["rows"]):
                first = min(len(d["rows"]), len(ref["rows"]))
            good = first is None and "SHORT" not in d["rows"] and d["nonfinite"] == 0
            r["runs"][f.rsplit("/", 1)[-1]] = {"positions": d["positions"], "sha256": d["sha256"],
                                               "nonfinite": d["nonfinite"], "first_diff": first, "pass": good}
            r["pass"] &= good
            print(f"{name}: {f.rsplit('/', 1)[-1]} positions {d['positions']} sha {d['sha256'][:16]} "
                  f"nonfinite {d['nonfinite']} first_diff {first} {'PASS' if good else 'FAIL'}")
        ok &= r["pass"]
        res[name] = r
    json.dump({"pass": ok, "sets": res}, open(out, "w"), indent=1)
    print("C-set", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
