#!/usr/bin/env python3
"""y5: summary of the t1 timed sessions (t1.sh). usage: t1sum.py [out.json]
Per arm and prompt: decode tok/s of the measured pass (median [min-max], n), work / SSD wait ms, file MB/token,
VRAM tier slots, the generated-text hashes seen, engine's own device peak vs its cap. Ratios: y5/q11, y5/d06,
d06/q11, y5op/sa, y5op/y5, each as the ratio of medians and per cycle (paired), with how many cycles agree.
"""
import json
import os
import statistics as S
import sys

O = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/y5'
R = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
P = ['S1', 'S2', 'P512']
sess = {}
for l in open(os.path.join(O, 'sessions.jsonl')):
    s = json.loads(l)
    if s['name'].startswith('t1-'):
        sess[s['name']] = s   # last record wins
data = {}   # arm -> cycle -> prompt -> dict
info = {}
for n, s in sess.items():
    _, c, arm = n.split('-', 2)
    c = int(c[1:])
    if s.get('rc', 1) != 0:
        continue
    if arm == 'sa':
        f = os.path.join(R, f'y5-{n}.jsonl')
        if not os.path.exists(f):
            continue
        for l in open(f):
            r = json.loads(l)
            if r.get('kind') == 'req' and r.get('phase') == 'measure':
                data.setdefault(arm, {}).setdefault(c, {})[r['prompt']] = {'tok_s': r['decode_tps'], 'acc': r.get('mtp_accept'),
                                                                            'prompt_tok_s': r.get('prompt_tps')}
        continue
    f = os.path.join(O, 's', n + '.json')
    if not os.path.exists(f):
        continue
    b = json.loads(open(f, 'rb').read().decode('utf-8', 'replace'))
    for x in b['runs']:
        if x['pass'] != 1:
            continue
        data.setdefault(arm, {}).setdefault(c, {})[x['prompt']] = {
            'tok_s': x['decode_tok_s'], 'work': x['work_ms'], 'ssd': x['ssd_wait_ms'], 'file': x['file_mb_per_token'],
            'gen': x['gen_hash'], 'logits': x['logits_hash'], 'acc': x.get('mtp_acceptance'), 'prompt_tok_s': x.get('prompt_tok_s')}
    cap = float(b['env'].get('Q4X_DEVICE_MAX_GB', 14.34))
    info.setdefault(arm, []).append({'cycle': c, 'slots': b['vram_tier_slots'], 'mtp': b['mtp_depth'],
                                     'device_peak': b['device_used_peak_gb'], 'own_peak': b.get('engine_own_peak_gb'),
                                     'own_at_tier': b.get('engine_own_at_tier_gb'), 'others': b.get('others_at_tier_gb'),
                                     'engine_cap': round(cap - b['others_at_tier_gb'], 3) if b.get('others_at_tier_gb') else None,
                                     'box_pre_vram_gb': s['pre']['vram_used'] / 1e9})


def med(arm, p, k='tok_s'):
    v = [d[p][k] for d in data.get(arm, {}).values() if p in d and d[p].get(k) is not None]
    return (round(S.median(v), 3), round(min(v), 3), round(max(v), 3), len(v)) if v else None


out = {'arms': {}, 'ratios': {}, 'info': info}
for arm in data:
    out['arms'][arm] = {p: {'decode_tok_s': med(arm, p), 'work_ms': med(arm, p, 'work'), 'ssd_ms': med(arm, p, 'ssd'),
                            'file_mb': med(arm, p, 'file'), 'acc': med(arm, p, 'acc'),
                            'gen_hashes': sorted({d[p].get('gen') for d in data[arm].values() if p in d and d[p].get('gen')})}
                        for p in P}
for a, b in [('y5', 'q11'), ('y5', 'd06'), ('d06', 'q11'), ('y5op', 'sa'), ('y5op', 'y5'), ('y5op', 'q11')]:
    if a not in data or b not in data:
        continue
    r = {}
    for p in P:
        ma, mb = med(a, p), med(b, p)
        pair = [data[a][c][p]['tok_s'] / data[b][c][p]['tok_s'] for c in data[a] if c in data[b] and p in data[a][c] and p in data[b][c]]
        r[p] = {'ratio_of_medians': round(ma[0] / mb[0], 3) if ma and mb else None,
                'paired': [round(x, 3) for x in pair], 'paired_above_1': sum(x > 1 for x in pair), 'n': len(pair)}
    out['ratios'][f'{a}/{b}'] = r
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
