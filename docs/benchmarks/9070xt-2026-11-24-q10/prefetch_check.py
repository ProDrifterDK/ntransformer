#!/usr/bin/env python3
"""q10 correctness checks over correct.sh outputs (dumps/q10/<tag>-<run>.{logits.f32,err}):
  K1 every '-pf' run's logits sha256 equals its run without '-pf' (prefetch + adaptive chunking change only
     which tier holds an expert and how it is read, never the bits; I7)
  K2 q8-gpu-act = 12429824f2e34af5..., iq2-gpu-act = 6016aeec93501ea8... (the fx2/wp2/q9 values)
  K3 every '-pf' run reports predictions taken and decode-phase precision > 3 x n_used / n_expert (10 / 512):
     a prediction from the wrong layer's router (or a desynchronised mailbox) scores at chance
  K4 0 non-finite logits
usage: prefetch_check.py <dumps/q10> <tag> [runs...]  (exit 1 on any failure)"""
import hashlib
import os
import re
import sys

d, tag = sys.argv[1], sys.argv[2]
runs = sys.argv[3:] or ["q8-gpu-act", "q8-gpu-act-pf", "iq2-gpu-act", "iq2-gpu-act-pf", "iq2-hyb", "iq2-hyb-pf"]
WANT = {"q8-gpu-act": "12429824f2e34af5", "iq2-gpu-act": "6016aeec93501ea8"}
CHANCE = 10 / 512
sha, fails = {}, []
for r in runs:
    f = os.path.join(d, f"{tag}-{r}.logits.f32")
    if not os.path.exists(f):
        fails.append(f"{r}: no logits")
        continue
    sha[r] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    err = open(os.path.join(d, f"{tag}-{r}.err"), errors="replace").read()
    nf = re.findall(r"non-finite logits: (\d+) over", err)
    line = f"{r} {sha[r]}"
    if not nf or int(nf[-1]) != 0:
        fails.append(f"K4 {r}: non-finite logits {nf}")
    if r in WANT and sha[r] != WANT[r]:
        fails.append(f"K2 {r}: {sha[r]} != {WANT[r]}")
    if r.endswith("-pf"):
        dec = [x for x in err.splitlines() if "decode phase" in x]
        m = re.search(r"prefetch: (\d+) of (\d+) predictions in time, precision ([0-9.]+) \(outside VRAM ([0-9.]+)",
                      dec[-1] if dec else "")
        if not m or int(m.group(1)) == 0 or float(m.group(3)) <= 3 * CHANCE:
            fails.append(f"K3 {r}: {m.group(0) if m else 'no prefetch stats'}")
        else:
            line += f" | {m.group(0)}"
        base = r[:-3]
        if base in sha and sha[base] != sha[r]:
            fails.append(f"K1 {r}: {sha[r]} != {base} {sha[base]}")
    print(line)
print("FAIL: " + "; ".join(fails) if fails else "all checks PASS")
sys.exit(1 if fails else 0)
