#!/usr/bin/env python3
# y6: scores gate.sh's sessions (dumps/y6/gate/sessions.jsonl): per arm and prompt the median [min-max] decode tok/s
# and work ms over cycles >= 1 (cycle 0 discarded), the ratios ob / sb, ob / sa (no-MTP rows), op / sa (MTP row),
# ob / ob0 and op / op0 (this lane against d9228f3, "beyond noise" = disjoint ranges), the equal-RAM check, and the
# distinct (ids, logits) per arm and prompt (determinism). Writes score.json next to this script.
import json, os, statistics as S, sys
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, '../../../tools'))
import qwen4exp_bench as qb   # strata_session, ours_session
O = os.environ.get('Y6_GATE_DIR', '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y6/gate')   # env: smoke tests
RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
sess = [json.loads(l) for l in open(f'{O}/sessions.jsonl')]
rows = {}   # (arm, prompt) -> list of dicts
eq_ram = []
contaminated = []
for s in sess:
    if s['cycle'] < 1 or s['rc'] != 0:
        continue
    if 'active' in (s['pre'].get('bonsai27b'), s['post'].get('bonsai27b')):   # Bonsai 27B awake: contaminated
        contaminated.append(s['name'])
        continue
    arm = s['arm']
    if arm in ('sa', 'sb'):
        d = qb.strata_session(s['name'], RUNS, prefix=os.environ.get('Y6_STRATA_PREFIX', 'y6'))
    else:
        d = qb.ours_session(s['name'], O)
        if d:
            eq_ram.append({'name': s['name'], 'strata_copy_gib': s['strata_copy_gib'], 'ours_ram_gb': s['ours_ram_gb'],
                           'pinned_gib': d['_summary'].get('pinned_gib'),
                           'holds': d['_summary'].get('pinned_gib') is not None and s['strata_copy_gib'] is not None
                           and d['_summary']['pinned_gib'] <= s['strata_copy_gib']})
    if not d:
        continue
    for p, r in d.items():
        if p.startswith('_'):
            continue
        rows.setdefault((arm, p), []).append(dict(r, cycle=s['cycle']))
def st(vals):
    vals = [v for v in vals if v is not None]
    return {'median': round(S.median(vals), 3), 'min': round(min(vals), 3), 'max': round(max(vals), 3), 'n': len(vals)} if vals else None
out = {'arms': {}, 'ratios': {}, 'equal_ram': eq_ram, 'determinism': {}, 'contaminated_bonsai': contaminated}
for (arm, p), rs in sorted(rows.items()):
    out['arms'].setdefault(arm, {})[p] = {'decode_tok_s': st([r.get('decode_tok_s') for r in rs]),
                                         'work_ms': st([r.get('work_ms') for r in rs])}
    if arm not in ('sa', 'sb'):
        out['determinism'].setdefault(arm, {})[p] = len({(r.get('gen_hash'), r.get('logits_hash')) for r in rs})
def ratio(a, b, p):
    A, B = out['arms'].get(a, {}).get(p), out['arms'].get(b, {}).get(p)
    if not A or not B:
        return None
    ra, rb = A['decode_tok_s'], B['decode_tok_s']
    return {'ratio': round(ra['median'] / rb['median'], 3), 'beyond_noise': ra['min'] > rb['max'] or ra['max'] < rb['min']}
for p in ('S1', 'S2', 'P512'):
    out['ratios'][p] = {f'{a}/{b}': ratio(a, b, p)
                        for a, b in (('ob', 'sb'), ('ob', 'sa'), ('op', 'sa'), ('ob', 'ob0'), ('op', 'op0'),
                                     ('obp', 'sb'), ('opp', 'sa'), ('obp', 'ob'), ('opp', 'op'))}
acc = {
    'no-MTP S1 >= 1.0x Strata (b)': (out['ratios']['S1']['ob/sb'] or {}).get('ratio', 0) >= 1.0,
    'no-MTP S1 >= 1.0x Strata (a)': (out['ratios']['S1']['ob/sa'] or {}).get('ratio', 0) >= 1.0,
    'no-MTP S1 >= 1.0x Strata (b) with Q4X_PREFETCH=1 (obp, report)': (out['ratios']['S1']['obp/sb'] or {}).get('ratio', 0) >= 1.0,
    'work part S1 <= 22 ms': ((out['arms'].get('ob', {}).get('S1') or {}).get('work_ms') or {}).get('median', 99) <= 22.0,
    'MTP rows not lower than d9228f3 beyond noise': all(
        not (r and r['ratio'] < 1.0 and r['beyond_noise']) for r in (out['ratios'][p]['op/op0'] for p in ('S1', 'S2', 'P512'))),
    'equal RAM in every session': all(e['holds'] for e in eq_ram) and bool(eq_ram),
    'determinism 1 distinct per arm and prompt': all(v == 1 for a in out['determinism'].values() for v in a.values()),
}
out['acceptance'] = acc
json.dump(out, open(os.environ.get('Y6_SCORE_JSON', os.path.join(H, 'score.json')), 'w'), indent=1)
for (arm, p), _ in sorted(rows.items()):
    a = out['arms'][arm][p]
    print(f"{arm:4s} {p:5s} tok/s {a['decode_tok_s']}  work {a['work_ms']}")
for p, r in out['ratios'].items():
    print(p, r)
for k, v in acc.items():
    print(('PASS ' if v else 'MISS ') + k)
