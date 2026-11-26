#!/usr/bin/env python3
"""g5 scoring from the raw files (no session is re-run).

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
G = DU + '/g5'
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
    arms = {   # label -> glob of session JSONs (cycle in the name)
        'x5:on (x5f IQ2_XS)': G + '/lab/x5/c{c}-on.json', 'x5:ob (d0616d2 IQ2_XS)': G + '/lab/x5/c{c}-ob.json',
        'x5:oc-n (x5f Q8_0)': G + '/lab/x5/c{c}-oc-n.json', 'x5:oc-b (d0616d2 Q8_0)': G + '/lab/x5/c{c}-oc-b.json',
        'x5e:oc-n (x5e Q8_0, before c144ab4)': G + '/lab/x5e/c{c}-oc-n.json',
        'x5m:oc-n (merged Q8_0)': G + '/lab/x5m/c{c}-oc-n.json',
        'y5:q11 (ca1eb4f IQ2_XS)': DU + '/y5/s/g5lab-c{c}-q11.json', 'y5:g5 (merged IQ2_XS)': DU + '/y5/s/g5lab-c{c}-g5.json',
        't2:q11s (ca1eb4f share 0)': DU + '/y5/s/g5lab-t2-c{c}-q11s.json',
        't2:g5o (merged, Q11 prefill bits)': DU + '/y5/s/g5lab-t2-c{c}-g5o.json',
        'z5:q8-new (z5 d7be235)': DU + '/z5/bench/g5lab-c{c}-q8-new.json',
        'z5:q8-base (d0616d2)': DU + '/z5/bench/g5lab-c{c}-q8-base.json',
        'z5:iq2-new (z5 d7be235)': DU + '/z5/bench/g5lab-c{c}-iq2-new.json',
        'z5:iq2-base (d0616d2)': DU + '/z5/bench/g5lab-c{c}-iq2-base.json'}
    res = {}
    for lab_, pat in arms.items():
        ses = {}
        for c in range(1, 7):
            p = pat.format(c=c)
            if os.path.exists(p):
                try:
                    ses[c] = passes(p)
                except Exception as e:   # noqa: BLE001 - a broken JSON is reported, not hidden
                    ses[c] = {'_error': str(e)}
        prompts = sorted({p for s in ses.values() for p in s if not p.startswith('_')})
        row = {'cycles': sorted(ses), 'slots': [s.get('_slots') for s in ses.values()], 'prompts': {}}
        for p in prompts:
            v = [s[p] for s in ses.values() if p in s]
            row['prompts'][p] = {k: stat([x.get(k) for x in v]) for k in
                                 ('decode_tok_s', 'prompt_s', 'work_ms', 'file_mb_per_token', 'ssd_wait_ms')}
            row['prompts'][p]['distinct_gen_hash'] = len({h for x in v for h in x['gen_hash']})
        res[lab_] = row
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
    g = gj['gates']
    X5F, D06, X5E = 'x5:on (x5f IQ2_XS)', 'x5:ob (d0616d2 IQ2_XS)', 'x5e:oc-n (x5e Q8_0, before c144ab4)'
    Q8N, Q8B = 'x5:oc-n (x5f Q8_0)', 'x5:oc-b (d0616d2 Q8_0)'
    Y5Q, Y5G, T2Q, T2G = 'y5:q11 (ca1eb4f IQ2_XS)', 'y5:g5 (merged IQ2_XS)', 't2:q11s (ca1eb4f share 0)', 't2:g5o (merged, Q11 prefill bits)'
    out = {}
    pre = g['prefill_iq2xs_p512']['rows']
    x5dec = {p: {'ratio': ratio(labr, X5F, D06, p, 'decode_tok_s'), 'lower_beyond_noise': disjoint_lower(labr, X5F, D06, p)}
             for p in ('S1', 'S2', 'P512')}
    x5q8 = {p: {'ratio': ratio(labr, Q8N, Q8B, p, 'decode_tok_s'), 'lower_beyond_noise': disjoint_lower(labr, Q8N, Q8B, p)}
            for p in ('P1chat76', 'S1')}
    out['x5'] = {
        'p512_prefill_vs_strata_b_a': {'ratios': [pre['vs_b']['ratio'], pre['vs_a']['ratio']],
                                       'met': all(x['ratio'] >= 1.0 for x in pre.values())},
        'q8_0_p1_prefill_le_0.8x': {'ratio': g['prefill_q8_0_p1']['row']['ratio'],
                                    'met': g['prefill_q8_0_p1']['row']['ratio'] <= 0.8},
        'decode_not_lower_than_d0616d2': {'iq2xs': x5dec, 'q8_0': x5q8,
                                          'met': not any(v['lower_beyond_noise'] for v in list(x5dec.values()) + list(x5q8.values()))},
        'c144ab4_q8_0_effect_x5f_vs_x5e': {p: {'decode': ratio(labr, Q8N, X5E, p, 'decode_tok_s'),
                                                'prompt_s': ratio(labr, Q8N, X5E, p, 'prompt_s')} for p in ('P1chat76', 'S1')},
        'prefill_vs_d0616d2_prompt_s_ratio': {'IQ2_XS P512': ratio(labr, X5F, D06, 'P512', 'prompt_s'),
                                               'Q8_0 P1chat76': ratio(labr, Q8N, Q8B, 'P1chat76', 'prompt_s')}}
    yd = {p: {'ratio': ratio(labr, Y5G, Y5Q, p, 'decode_tok_s'), 'lower_beyond_noise': disjoint_lower(labr, Y5G, Y5Q, p)}
          for p in ('S1', 'S2', 'P512')}
    yt = {p: {'ratio': ratio(labr, T2G, T2Q, p, 'decode_tok_s'), 'lower_beyond_noise': disjoint_lower(labr, T2G, T2Q, p)}
          for p in ('S1', 'S2', 'P512')}
    pl = g['decode_iq2xs_mtp_planner']['rows']
    out['y5'] = {
        'decode_ge_q11_binary': {'default_vs_default': yd, 'same_text_t2': yt,
                                 'met': all(v['ratio'] and v['ratio'] >= 1.0 for v in yd.values())},
        'planner_mtp_ge_1.0x_a': {'ratios': {p: v['ratio'] for p, v in pl.items()}, 'met': g['decode_iq2xs_mtp_planner']['gate1_pass']},
        'determinism_hog_6_of_6': {'groups': {k: v['distinct_ids_logits_per_prompt'] for k, v in det['groups'].items()} if det else None,
                                   'met': bool(det) and all(all(x == 1 for x in v['distinct_ids_logits_per_prompt'].values())
                                                            for v in det['groups'].values())},
        'work_part_s1_ms': labr.get(Y5G, {}).get('prompts', {}).get('S1', {}).get('work_ms')}
    zq = {f'{f} {p}': ratio(labr, f'z5:{f}-new (z5 d7be235)', f'z5:{f}-base (d0616d2)', p, 'prompt_s')
          for f in ('q8', 'iq2') for p in ('P1chat76', 'P512')}
    out['z5'] = {'prompt_time_ratio_new_vs_d0616d2': zq,
                 'kl_q8_0_le_vulkan_both': gj.get('quality_gate', {}).get('gate1_pass', {}).get('q8_0'),
                 'kl_iq2xs_still_passes': gj.get('quality_gate', {}).get('gate1_pass', {}).get('iq2xs')}
    return out


def main():
    od = sys.argv[1]
    er = equal_ram()
    json.dump(er, open(od + '/equal-ram.json', 'w'), indent=1)
    print('equal-RAM rule holds in every measured session:', er['all_measured_hold'])
    for r in er['sessions']:
        print('  c{cycle} {arm:3s} <- {partner}: strata {strata_copy_gib} GiB, ours Q4X_RAM_GB {ours_Q4X_RAM_GB}, '
              'pinned {ours_pinned_gib}, rc {rc}, holds {rule_holds}'.format(**r))
    lr = lab()
    json.dump(lr, open(od + '/lab.json', 'w'), indent=1)
    for k, v in lr.items():
        for p, s in v['prompts'].items():
            f = lambda m: f"{s[m]['median']:.2f} [{s[m]['min']:.2f}-{s[m]['max']:.2f}] n{s[m]['n']}" if s.get(m) else '-'
            print(f'{k:40s} {p:9s} decode {f("decode_tok_s")}  prompt {f("prompt_s")} s  work {f("work_ms")} ms  '
                  f'distinct {s["distinct_gen_hash"]}')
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
