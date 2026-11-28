#!/usr/bin/env python3
"""g8 (gate 6): g6's score.py (9070xt-2026-11-26-gate4) with the lab and lanes parts for wave 7 (x7, y7: their
timed.sh write dumps/x7/ab and dumps/y7/ab; G6_DIR defaults to dumps/g8). g6's text:
g6 scoring from the raw files (no session is re-run); g5's score.py with the lab and lanes parts for wave 6.

usage: score.py <out_dir>        (writes <out_dir>/equal-ram.json, lab.json, gate2.json; prints tables)
  equal-ram  every gated session of ours next to its partner Strata session of the same cycle (gate.sh's pins):
             Strata's RAM copy, our Q4X_RAM_GB and the pinned GiB our engine reported. The rule holds for a session
             when ours' pinned total <= Strata's copy and >= Strata's copy - 0.2 GiB (or Strata's copy is 10.00 and
             ours is at Q12's 9.87 arena, 9.94 GiB pinned). Failure modes: a pin that was not applied (pinned_gib
             far below or above the copy), a session without a partner copy (rc 7), a Strata log without the copy line.
  lab        the lanes' A/B arms (lab.sh): per arm and prompt the median [min-max] over cycles 1-6 of each session's
             per-pass median (decode tok/s, prompt s, work ms, file MB/token), n sessions, distinct gen hashes.
  gate2      Gate 2 verdicts of section 10 from gate.json (geomeans >= 1.3, Q8_0 decode >= 1.5 each, prefill
             P512 >= 1.3x, Q8_0 P1 <= 0.8x).
"""
import glob
import json
import math
import os
import statistics
import sys

DU = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps'
G = os.environ.get('G6_DIR', DU + '/g8')
OD = '.'
RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
PARTNER = {'ob': 'sb', 'oh': 'sb', 'oa': 'sa', 'op': 'sa', 'oc': 'sc'}


def load(p):
    with open(p, encoding='utf-8', errors='replace') as f:
        return json.load(f)


def stat(v):
    v = [x for x in v if isinstance(x, (int, float))]
    if not v:
        return None
    return {'median': round(statistics.median(v), 3), 'min': round(min(v), 3), 'max': round(max(v), 3), 'n': len(v)}


def equal_ram():
    if not os.path.exists(G + '/sessions.jsonl'):
        return {'all_measured_hold': None, 'sessions': [], 'note': 'no gate session yet'}
    sess = [json.loads(l) for l in open(G + '/sessions.jsonl') if l.strip()]
    last = {}
    for s in sess:
        last[s['name']] = s
    rows, ok = [], True
    for name, s in sorted(last.items(), key=lambda kv: (kv[1]['cycle'], kv[1]['pre']['t'])):
        arm = s['arm']
        if arm not in PARTNER:
            continue
        j = G + f'/{name}.json'
        pinned = load(j).get('pinned_gib') if os.path.exists(j) else None
        copy = s.get('strata_copy_gib')
        holds = None
        if isinstance(copy, (int, float)) and isinstance(pinned, (int, float)):
            holds = pinned <= copy + 0.005 and pinned >= min(copy, 9.94) - 0.2
        if s['cycle'] >= 1 and not holds:
            ok = False
        rows.append({'cycle': s['cycle'], 'arm': arm, 'partner': f"c{s['cycle']}-{PARTNER[arm]}", 'strata_copy_gib': copy,
                     'ours_Q4X_RAM_GB': s.get('ours_ram_gb'), 'ours_pinned_gib': pinned, 'rc': s['rc'], 'rule_holds': holds})
    strata = {}
    for s in last.values():
        if s['arm'] in ('sa', 'sb', 'sc'):
            strata.setdefault(s['arm'], {})[s['cycle']] = s.get('strata_copy_gib')
    return {'rule': 'ours Q4X_RAM_GB = min(9.87, Strata copy - 0.13) per session, Strata copy from its engine log '
                    '"RAM copy built (X GiB)" of the same cycle; holds when ours pinned <= copy and >= min(copy, 9.94) - 0.2',
            'all_measured_hold': ok, 'strata_copies': strata, 'sessions': rows}


def passes(j):
    """per prompt: median over a session's measured passes."""
    d = load(j)
    per = {}
    for r in d.get('runs', []):
        if r.get('warmup'):
            continue
        per.setdefault(r['prompt'], []).append(r)
    out = {}
    for p, rs in per.items():
        out[p] = {k: statistics.median([r[k] for r in rs if isinstance(r.get(k), (int, float))])
                  for k in ('decode_tok_s', 'prompt_s', 'work_ms', 'file_mb_per_token', 'ssd_wait_ms')
                  if any(isinstance(r.get(k), (int, float)) for r in rs)}
        out[p]['gen_hash'] = sorted({r.get('gen_hash') for r in rs})
        out[p]['logits_hash'] = sorted({str(r.get('logits_hash')) for r in rs})
    out['_slots'] = d.get('vram_tier_slots')
    out['_pinned'] = d.get('pinned_gib')
    return out


LAB = {'x7': DU + '/x7/ab', 'y7': DU + '/y7/ab'}   # g8: the lanes' own timed.sh write here (their scripts' dirs)


def clean(s):
    """a lab session that counts: rc 0, cycle >= 1, Bonsai inactive (x7 records bonsai_after, y7 bonsai pre/post)."""
    return (s['rc'] == 0 and s['cycle'] >= 1 and s.get('bonsai_after', '000') == '000'
            and s.get('bonsai', 'inactive/inactive') == 'inactive/inactive')


def lab_ranges(lane):
    """g8: per our arm and prompt, decode tok/s and prompt s [median, min, max, n] over the clean measured sessions
    (the lanes' scorers give medians only for some rows; 'beyond noise' needs the ranges)."""
    d = LAB[lane]
    sp = d + '/sessions.jsonl'
    if not os.path.exists(sp):
        return {}
    v = {}
    for s in (json.loads(l) for l in open(sp) if l.strip()):
        if s['arm'].startswith('s') or not clean(s) or not os.path.exists(f"{d}/{s['name']}.json"):
            continue
        for p, x in passes(f"{d}/{s['name']}.json").items():
            if p.startswith('_'):
                continue
            for k in ('decode_tok_s', 'prompt_s'):
                if k in x:
                    v.setdefault(s['arm'], {}).setdefault(p, {}).setdefault(k, []).append(x[k])
    return {a: {p: {k: stat(xs) for k, xs in kv.items()} for p, kv in pv.items()} for a, pv in v.items()}


def lab():
    """g8: the lanes' own scorers (x7 abscore.py, y7 score.py) on dumps/<lane>/ab; their outputs are loaded here.
    Plus the equal-RAM rule on every lab session of ours (the lanes' scripts pin like gate.sh), and ranges."""
    res = {}
    for lane, f in (('x7', 'lab-x7.json'), ('y7', 'lab-y7.json')):
        p = os.path.join(OD, f)
        res[lane] = load(p) if os.path.exists(p) else None
        res[lane + '_ranges'] = lab_ranges(lane)
    rows, ok = [], True
    for lane in ('x7', 'y7'):
        sp = LAB[lane] + '/sessions.jsonl'
        if not os.path.exists(sp):
            continue
        for s in (json.loads(l) for l in open(sp) if l.strip()):
            if s['arm'].startswith('s'):
                continue
            j = LAB[lane] + f"/{s['name']}.json"
            pinned = load(j).get('pinned_gib') if os.path.exists(j) else None
            copy = s.get('strata_copy_gib')
            holds = (isinstance(copy, (int, float)) and isinstance(pinned, (int, float))
                     and pinned <= copy + 0.005 and pinned >= min(copy, 9.94) - 0.2)
            if s['cycle'] >= 1 and s['rc'] == 0 and not holds:
                ok = False
            rows.append({'lane': lane, 'name': s['name'], 'strata_copy_gib': copy, 'ours_Q4X_RAM_GB': s.get('ours_ram_gb'),
                         'ours_pinned_gib': pinned, 'rc': s['rc'], 'rule_holds': holds})
    res['equal_ram'] = {'all_measured_hold': ok if rows else None, 'sessions': rows}
    return res


def ratio(labr, a, b, p, k):
    x = labr.get(a, {}).get('prompts', {}).get(p, {}).get(k)
    y = labr.get(b, {}).get('prompts', {}).get(p, {}).get(k)
    return round(x['median'] / y['median'], 3) if x and y else None


def geo(v):
    v = [x for x in v if x]
    return round(math.exp(sum(math.log(x) for x in v) / len(v)), 3) if v else None


def gate2(gj):
    g = gj['gates']
    out = {}
    for k in ('decode_iq2xs_nomtp', 'decode_iq2xs_mtp_planner', 'decode_iq2xs_mtp_depth3'):
        if k in g:
            gm = g[k].get('gate2_geomean')
            out[k] = {'gate2': '>= 1.3x geomean', 'geomean': round(gm, 3) if gm else None, 'pass': bool(gm and gm >= 1.3)}
    if 'decode_q8_0' in g:
        m = g['decode_q8_0'].get('gate2_min')
        out['decode_q8_0'] = {'gate2': '>= 1.5x each', 'min': m, 'pass': bool(m and m >= 1.5)}
    if 'prefill_iq2xs_p512' in g:
        r = g['prefill_iq2xs_p512']['rows']
        out['prefill_iq2xs_p512'] = {'gate2': '>= 1.3x', 'vs_b': r['vs_b']['ratio'], 'vs_a': r['vs_a']['ratio'],
                                     'pass': all(x['ratio'] and x['ratio'] >= 1.3 for x in r.values())}
    if 'prefill_q8_0_p1' in g:
        r = g['prefill_q8_0_p1']['row']['ratio']
        out['prefill_q8_0_p1'] = {'gate2': '<= 0.8x', 'ratio': r, 'pass': bool(r and r <= 0.8)}
    return out


def disjoint_lower(labr, a, b, p, k='decode_tok_s'):
    """a lower than b beyond noise: a's max below b's min (n6 ranges)."""
    x = labr.get(a, {}).get('prompts', {}).get(p, {}).get(k)
    y = labr.get(b, {}).get('prompts', {}).get(p, {}).get(k)
    return bool(x and y and x['max'] < y['min'])


def not_lower(rng, a, b, prompts, k='decode_tok_s'):
    """g8: arm a vs arm b per prompt: [median ratio a/b, 'beyond noise' | 'noise'] (disjoint ranges = beyond noise);
    'worse' is lower tok/s, or a longer time for k = prompt_s. met = no row worse beyond noise."""
    rows, met = {}, True
    for p in prompts:
        x, y = rng.get(a, {}).get(p, {}).get(k), rng.get(b, {}).get(p, {}).get(k)
        if not (x and y):
            rows[p] = None
            met = None if met is True else met
            continue
        r = round(x['median'] / y['median'], 3)
        beyond = x['max'] < y['min'] or y['max'] < x['min']
        rows[p] = [r, 'beyond noise' if beyond else 'noise']
        worse = r > 1.0 if k == 'prompt_s' else r < 1.0
        if beyond and worse:
            met = False
    return {'rows': rows, 'met': met}


def lanes(labr, gj, det):
    """wave 7 acceptance rows (w9-x7.md / w9-y7.md) from the lanes' A/Bs (their scorers + ranges) and the gate."""
    g = gj['gates']
    out = {}
    x, y = labr.get('x7') or {}, labr.get('y7') or {}
    xr, yr = labr.get('x7_ranges') or {}, labr.get('y7_ranges') or {}
    pre = g['prefill_iq2xs_p512']['rows']
    xa = x.get('acceptance', {})
    b, a = xa.get('P512 new / Strata (b)'), xa.get('P512 new MTP / Strata (a)')
    out['x7'] = {
        'acceptance': 'P512 prompt tok/s >= Strata (b) and (a), interleaved, >= 6 cycles, medians, drive probe before '
                      'and after; no regression of the other prefill and decode rows beyond noise',
        'p512_prefill_vs_strata_b_a_lab': {'b': b, 'a': a, 'met': all(v is not None and v >= 1.0 for v in (b, a))},
        'p512_prefill_vs_strata_b_a_gate_merged': {'b': pre['vs_b']['ratio'], 'a': pre['vs_a']['ratio'],
                                                   'met': all(r['ratio'] and r['ratio'] >= 1.0 for r in pre.values())},
        'new_vs_base_lab': x.get('new_vs_base'),
        'other_rows_no_regression': {
            'plain decode obn/obb': not_lower(xr, 'obn', 'obb', ['S1', 'S2', 'P512']),
            'MTP decode oan/oab': not_lower(xr, 'oan', 'oab', ['S1', 'S2', 'P512']),
            'Q8_0 decode ocn/ocb': not_lower(xr, 'ocn', 'ocb', ['P1chat76', 'S1']),
            'Q8_0 P1 prompt s ocn/ocb': not_lower(xr, 'ocn', 'ocb', ['P1chat76'], 'prompt_s'),
            'MTP P512 prompt s oan/oab': not_lower(xr, 'oan', 'oab', ['P512'], 'prompt_s')},
        'dropped_bonsai': x.get('dropped_bonsai'), 'cycles': x.get('cycles')}
    ya = y.get('acceptance', {})
    gn = g['decode_iq2xs_nomtp']
    out['y7'] = {
        'acceptance': 'no-MTP S1 and P512 >= 1.0x Strata (b), geomean of S1/S2/P512 reported against the 1.3x row; MTP '
                      'rows and Q8_0 rows not lower beyond noise',
        'nomtp_lab_yb_sb': {'S1': ya.get('no-MTP S1 >= 1.0 (yb/sb)'), 'P512': ya.get('no-MTP P512 >= 1.0 (yb/sb)'),
                            'geomean': ya.get('geomean vs the 1.3x row'),
                            'met': all(v is not None and v >= 1.0 for v in (ya.get('no-MTP S1 >= 1.0 (yb/sb)'),
                                                                          ya.get('no-MTP P512 >= 1.0 (yb/sb)')))},
        'nomtp_gate_merged_ob_sb': {p: gn['rows'][p]['ratio'] for p in ('S1', 'S2', 'P512')} |
                                   {'geomean': gn.get('gate2_geomean'),
                                    'met': all(gn['rows'][p]['ratio'] and gn['rows'][p]['ratio'] >= 1.0 for p in ('S1', 'P512'))},
        'mtp_rows_ya_oa': not_lower(yr, 'ya', 'oa', ['S1', 'S2', 'P512']),
        'q8_0_rows_yc_oc': not_lower(yr, 'yc', 'oc', ['P1chat76', 'S1', 'S2', 'P512']),
        'plain_yb_ob': not_lower(yr, 'yb', 'ob', ['S1', 'S2', 'P512']),
        'ratios': y.get('ratios')}
    out['determinism_hog_6_of_6'] = {
        'groups': {k: v['distinct_ids_logits_per_prompt'] for k, v in det['groups'].items()} if det else None,
        'met': bool(det) and all(all(v2 == 1 for v2 in v['distinct_ids_logits_per_prompt'].values())
                                 for v in det['groups'].values())}
    return out


def main():
    global OD
    od = OD = sys.argv[1]
    er = equal_ram()
    json.dump(er, open(od + '/equal-ram.json', 'w'), indent=1)
    print('equal-RAM rule holds in every measured session:', er['all_measured_hold'])
    for r in er['sessions']:
        print('  c{cycle} {arm:3s} <- {partner}: strata {strata_copy_gib} GiB, ours Q4X_RAM_GB {ours_Q4X_RAM_GB}, '
              'pinned {ours_pinned_gib}, rc {rc}, holds {rule_holds}'.format(**r))
    lr = lab()
    json.dump(lr, open(od + '/lab.json', 'w'), indent=1)
    print('lab equal-RAM rule holds in every measured session:', lr['equal_ram']['all_measured_hold'],
          len(lr['equal_ram']['sessions']), 'sessions')
    if os.path.exists(od + '/gate.json'):
        g2 = gate2(load(od + '/gate.json'))
        json.dump(g2, open(od + '/gate2.json', 'w'), indent=1)
        for k, v in g2.items():
            print('gate2', k, v)
        dp = G + '/det-determinism.json'
        la = lanes(lr, load(od + '/gate.json'), load(dp) if os.path.exists(dp) else None)
        json.dump(la, open(od + '/lanes-acceptance.json', 'w'), indent=1)
        print(json.dumps(la, indent=1))


if __name__ == '__main__':
    main()
