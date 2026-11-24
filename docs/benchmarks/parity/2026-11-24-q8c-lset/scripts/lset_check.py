#!/usr/bin/env python3
"""Q8c L-set verdict for one engine logits file against the oracle dump (P2's l1-oracle-cpu). stdlib only.
Checks (P2's acceptance, applied to the batched prefill path):
  L1 first 8 generated tokens equal to the oracle's (our token k = argmax of row prompt_len-1+k)
  L2 0 non-finite logits over every row
  L3 (reported, the floor is the oracle's own) prompt-position argmax flips vs the oracle's top-1, with
     the oracle's top-2 margin at each flip; split 0-2047 / 2048-2332 like P2's -ub 256 self comparison
Exit 0 when L1 and L2 hold.
usage: lset_check.py <oracle dir> <logits.f32> <out.json> [vocab]"""
import array
import json
import math
import sys


def main():
    O, lf, out = sys.argv[1:4]
    V = int(sys.argv[4]) if len(sys.argv) > 4 else 248320
    tok = json.load(open(f"{O}/tokens.json"))
    top5 = json.load(open(f"{O}/logits_top5.json"))
    P, gen = len(tok["prompt_ids"]), tok["gen_ids"]
    nonf, rows, flips, ours_gen = 0, 0, [], []
    with open(lf, "rb") as f:
        while True:
            b = f.read(4 * V)
            if len(b) < 4 * V:
                break
            a = array.array("f")
            a.frombytes(b)
            bi, bv = -1, -math.inf
            for j, v in enumerate(a):
                if not math.isfinite(v):
                    nonf += 1
                elif v > bv:
                    bv, bi = v, j
            r = rows
            if r < P:
                t = top5[r]["top"]
                if bi != t[0][0]:
                    flips.append({"pos": r, "ours": bi, "oracle": t[0][0], "oracle_margin": t[0][1] - t[1][1],
                                  "ours_is_oracle_runner_up": bi == t[1][0]})
            if r >= P - 1 and len(ours_gen) < len(gen):
                ours_gen.append(bi)
            rows += 1
    first8 = ours_gen[:8] == gen[:8]
    res = {"rows": rows, "prompt_len": P, "nonfinite": nonf, "gen_ours": ours_gen, "gen_oracle": gen,
           "first8_equal": first8, "prompt_flips": len(flips),
           "flips_0_2047": sum(1 for x in flips if x["pos"] < 2048),
           "flips_2048_end": sum(1 for x in flips if x["pos"] >= 2048),
           "flip_margin_max": max((x["oracle_margin"] for x in flips), default=None),
           "flip_margin_median": sorted(x["oracle_margin"] for x in flips)[len(flips) // 2] if flips else None,
           "flips_runner_up": sum(1 for x in flips if x["ours_is_oracle_runner_up"]), "flips": flips}
    json.dump(res, open(out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "flips"})
    return 0 if first8 and nonf == 0 and rows >= P + len(gen) - 1 else 1


if __name__ == "__main__":
    sys.exit(main())
