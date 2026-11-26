#!/usr/bin/env python3
"""g6 scoring from the raw files (no session is re-run); g5's score.py with the lab and lanes parts for wave 6.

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
G = os.environ.get('G6_DIR', DU + '/g6')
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


def lab():
    """g6: the lanes' own scorers (x6 abscore.py, y6 score.py) on dumps/g6/lab/<lane>; their outputs are loaded here.
    Plus the equal-RAM rule on every lab session of ours (the lanes' scripts pin like gate.sh)."""
    res = {}
    for lane, f in (('x6', 'lab-x6.json'), ('y6', 'lab-y6.json')):
        p = os.path.join(OD, f)
        res[lane] = load(p) if os.path.exists(p) else None
    rows, ok = [], True
    for lane in ('x6', 'y6'):
        sp = G + f'/lab/{lane}/sessions.jsonl'
        if not os.path.exists(sp):
            continue
        for s in (json.loads(l) for l in open(sp) if l.strip()):
            if s['arm'].startswith('s'):
                continue
            j = G + f"/lab/{lane}/{s['name']}.json"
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


def lanes(labr, gj, det):
    """wave 6 acceptance rows from the lanes' scorers and the gate."""
    g = gj['gates']
    out = {}
    x, y = labr.get('x6') or {}, labr.get('y6') or {}
    pre = g['prefill_iq2xs_p512']['rows']
    xa = x.get('acceptance', {})
    xn = x.get('new_vs_base', {})
    out['x6'] = {
        'p512_prefill_vs_strata_b_a_lab': {'b': xa.get('P512 new / Strata (b)'), 'a': xa.get('P512 new MTP / Strata (a)'),
                                           'met': all(v is not None and v >= 1.0 for v in
                                                      (xa.get('P512 new / Strata (b)'), xa.get('P512 new MTP / Strata (a)')))},
        'p512_prefill_vs_strata_b_a_gate': {'b': pre['vs_b']['ratio'], 'a': pre['vs_a']['ratio'],
                                            'met': all(r['ratio'] >= 1.0 for r in pre.values())},
        'q8_0_p1_prompt_new_vs_base_time': xa.get('Q8_0 P1 prompt new / base (time)'),
        'decode_not_lower_than_d9228f3': {'rows': {k: v for k, v in xn.items() if 'decode' in k},
                                          'met': (not any(v[0] < 1.0 and v[1] == 'beyond noise'
                                                          for k, v in xn.items() if 'decode' in k))
                                          if any('decode' in k for k in xn) else None},
        'dropped_bonsai': x.get('dropped_bonsai')}
    out['y6'] = {'acceptance': y.get('acceptance'), 'ratios_S1': (y.get('ratios') or {}).get('S1'),
                 'contaminated_bonsai': y.get('contaminated_bonsai'),
                 'determinism_hog_6_of_6': {'groups': {k: v['distinct_ids_logits_per_prompt'] for k, v in det['groups'].items()} if det else None,
                                            'met': bool(det) and all(all(v2 == 1 for v2 in v['distinct_ids_logits_per_prompt'].values())
                                                                     for v in det['groups'].values())}}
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
