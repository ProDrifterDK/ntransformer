#!/usr/bin/env python3
"""g6: compare every logits_fnv of s6's serve checks (recover / chat / cache results) between a reference run and a
new run, keyed by the JSON path of each value. Failure modes: a request's bytes moved (fnv differs), a check that no
longer produced a value (missing), a new run with no values at all (empty: counts as a failure).
usage: fnvcmp.py <ref run dir> <new run dir>      exit 0 = all equal"""
import json
import os
import sys


def fnvs(d):
    out = {}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == 'logits_fnv' and isinstance(v, str):
                    out[path] = v
                else:
                    walk(v, f'{path}/{k}')
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f'{path}[{i}]')

    for f in ('recover-results.json', 'chat-results.json', 'cache-results.json'):
        p = os.path.join(d, f)
        if os.path.exists(p):
            walk(json.load(open(p)), f)
    return out


ref, new = fnvs(sys.argv[1]), fnvs(sys.argv[2])
bad = 0
for k in sorted(ref):
    v = new.get(k)
    ok = v == ref[k]
    bad += not ok
    print(f"{'equal' if ok else 'DIFF '} {k} ref {ref[k]} new {v}")
print(json.dumps({'ok': bad == 0 and len(ref) > 0, 'compared': len(ref), 'different_or_missing': bad}))
sys.exit(0 if bad == 0 and ref else 1)
