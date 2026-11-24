#!/usr/bin/env python3
"""q7c acceptance checks against Strata's measured MTP acceptance (RESULTS.md config (a): 0.805 / 0.921 / 0.656).

usage: acc_compare.py <ref-bench.json> <strata-a-refs.json> [<free-bench.json> ...]

ref-bench: our bench with Q4X_MTP_REF (teacher forcing on Strata's own 128 generated ids of each request, pass k =
Strata's rep k), so each row compares the two drafters on the identical text. free-bench: our free-running greedy MTP
bench (its own text). Checks (failure modes: a wrong MTP block lowers acceptance on every text; a wrong window rule
moves offered counts; a wrong reference mapping makes the texts differ):
  A1 every teacher-forced run decoded exactly Strata's ids (same text), else the comparison is void
  A2 per prompt, the median over Strata's measured reps 1-6 of our acceptance is within +-0.05 of Strata's 0.805/0.921/0.656
  A3 (report) free-running medians next to Strata's
Exit 1 when A1 or A2 fails.
"""
import json
import statistics as st
import sys

STRATA = {"S1": 0.805, "S2": 0.921, "P512": 0.656}


def main():
    ref_bench, refs_path = sys.argv[1], sys.argv[2]
    d = json.load(open(ref_bench))
    refs = {r["name"]: r for r in json.load(open(refs_path))}
    ok = True
    agg = {}
    print("prompt pass  ours acc (acc/off)   strata acc (acc/off)  diff     same text")
    for r in d["runs"]:
        k = "%s#%d" % (r["prompt"], r["pass"])
        s = refs[k]
        ours = r["mtp_accepted"] / r["mtp_offered"] if r["mtp_offered"] else 0.0
        sa = s["strata_accepted"] / s["strata_offered"]
        same = r["gen_ids"] == s["ids"][: len(r["gen_ids"])] and len(r["gen_ids"]) == 128
        ok &= same
        print("%-5s %d     %.4f (%3d/%3d)     %.4f (%3d/%3d)    %+.4f  %s" % (
            r["prompt"], r["pass"], ours, r["mtp_accepted"], r["mtp_offered"], sa, s["strata_accepted"],
            s["strata_offered"], ours - sa, same))
        if r["pass"] > 0:
            agg.setdefault(r["prompt"], []).append((ours, sa))
    print("A1 same text in every run: %s" % ("PASS" if ok else "FAIL"))
    for p in ("S1", "S2", "P512"):
        v = agg.get(p, [])
        if not v:
            print("A2 %s: no runs: FAIL" % p)
            ok = False
            continue
        mo, ms = st.median(x for x, _ in v), st.median(y for _, y in v)
        good = abs(mo - STRATA[p]) <= 0.05
        ok &= good
        print("A2 %-4s teacher-forced on Strata's texts, reps 1-6: ours median %.4f vs Strata %.3f (its reps' median %.4f), "
              "diff %+.4f: %s" % (p, mo, STRATA[p], ms, mo - STRATA[p], "PASS" if good else "FAIL"))
    for f in sys.argv[3:]:
        b = json.load(open(f))
        for s in b["summary"]:
            p = s["prompt"]
            print("A3 %s %-4s free-running (own greedy text): acceptance median %.4f vs Strata %.3f (diff %+.4f), decode "
                  "%.2f tok/s, n %d" % (f.split("/")[-1], p, s["mtp_acceptance_median"], STRATA[p],
                                         s["mtp_acceptance_median"] - STRATA[p], s["decode_tok_s_median"], s["n"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
