#!/usr/bin/env python3
"""q9: an engine-written learned profile is a valid Strata profile. Strata's own make_profile.py
read_profile + write_profile reproduce its bytes; our tool reads the same pairs; every pair ranked once.
usage: python3 -I strp_check.py <strata tools dir> <q4x tools dir> <profile.strp> ..."""
import os
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
import make_profile as mp  # noqa: E402  (Strata, vendored, read-only)

sys.path.insert(0, sys.argv[2])
import q4x_make_profile as q  # noqa: E402

bad = 0
for p in sys.argv[3:]:
    r = mp.read_profile(p)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x.bin")
        mp.write_profile(out, r)
        same = open(out, "rb").read() == open(p, "rb").read()
    ours = q.read_profile(p)
    ok = same and ours == [tuple(x) for x in r] and len(r) == 48 * 512 and len(set(r)) == len(r)
    bad += not ok
    print(f"{p}: {len(r)} pairs, Strata rewrite identical {same}, tool read equal {ours == [tuple(x) for x in r]}, "
          f"all distinct {len(set(r)) == len(r)} -> {'PASS' if ok else 'FAIL'}")
sys.exit(1 if bad else 0)
