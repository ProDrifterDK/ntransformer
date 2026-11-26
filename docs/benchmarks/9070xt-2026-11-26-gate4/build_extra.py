#!/usr/bin/env python3
"""g6 (g5's build_extra.py, wave-6 artifacts added): extra.json for qwen4exp_bench.py --gate (merged into gate.json) from the raw artifacts.

usage: build_extra.py <gate3 dir>
Reads dumps/g6/{accept.out, mutant.out, ctest.out, mtpdiv.out, det-determinism.json, det-determinism-all.json,
sessions-post.jsonl, ...}, <gate3>/{kl-q8.json, kl-iq2.json, equal-ram.json, lab.json} and writes <gate3>/extra.json.
Nothing is typed in by hand except the labels; a missing artifact becomes "not run".
"""
import glob
import json
import os
import re
import statistics
import sys

G = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/g6'
RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'


def rd(p):
    return open(p, errors='replace').read() if os.path.exists(p) else None


def lj(p):
    return json.load(open(p, errors='replace')) if os.path.exists(p) else None


def kl(path):
    d = lj(path)
    if not d:
        return None
    return {lab: {'kl_test_ref': round(s['kl_test_ref_mean'], 6), 'kl_ref_test': round(s['kl_ref_test_mean'], 6),
                  'top1': round(s['top1_agree'], 4)} for lab, s in d['summary'].items()}, \
        {lab: g['pass'] for lab, g in d['gate'].items()}


def ours_runs(p):
    d = lj(p)
    if not d:
        return None
    out = {'slots': d.get('vram_tier_slots'), 'pinned_gib': d.get('pinned_gib'), 'approximate': d.get('approximate')}
    for r in d['runs']:
        if not r['warmup']:
            out[r['prompt']] = {'decode_tok_s': round(r['decode_tok_s'], 2), 'prompt_s': round(r['prompt_s'], 3),
                                'mtp_acceptance': r.get('mtp_acceptance')}
    return out


def strata_runs(name):
    p = f'{RUNS}/g6-{name}.jsonl'
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get('kind') == 'req' and r.get('phase') == 'measure' and r.get('done'):
            d = r['done']
            out[r['prompt']] = {'decode_tok_s': round(d['generated'] / d['decode_ms'] * 1e3, 2),
                                'prompt_tok_s': round(d['prompt'] / d['prompt_ms'] * 1e3, 1)}
    return out


def main():
    od = sys.argv[1]
    ex: dict = {'lane': 'g6 (Phase 3B wave 6 gates)', 'date': os.environ.get('G6_DATE', '2026-11-26'),
          'box': 'Box A2: Ryzen 9 9950X, RX 9070 XT PCIe 5.0 x16, 2x16 GB DDR5-4800, models on SK hynix PC801 (nvme2n1)'}
    acc = rd(G + '/accept.out') or ''
    ex['accept'] = {'checks': re.findall(r'^CHECK (.*)$', acc, re.M),
                    'all_pass': bool(acc) and 'FAIL' not in acc and 'CHECK' in acc,
                    'mutant': re.findall(r'^MUTANT (.*)$', rd(G + '/mutant.out') or '', re.M)}
    ct = {}
    for k, f in (('first (before the test_moe_store race fix)', 'ctest.out'), ('final', 'ctest2.out')):
        m = re.search(r'(\d+)% tests passed, (\d+) tests failed out of (\d+)', rd(G + '/' + f) or '')
        ct[k] = f'test_q4x|test_moe|test_quant on HIP: {m.group(0)}' if m else 'not run'
    ex['ctest'] = ct
    sf = sorted(glob.glob(G + '/store/fix-*.out'))
    ex['test_moe_store_fixed_reruns'] = {os.path.basename(f): ('PASS' if 'FAIL' not in rd(f) else 'FAIL') for f in sf}
    y6 = rd(G + '/y6.out') or ''
    ex['y6_hc_q8'] = {'bench': re.findall(r'^(\S+ pass \d distinct ids \d+ of \d+)', y6, re.M),
                      'kl_logits': re.findall(r'^(hckl-\S+ sha \w+)$', y6, re.M),
                      'kl': rd(G + '/hc/kl/kl-hc.txt'),
                      'json_strict': re.findall(r'^(strict load .*|STRICT LOAD FAIL.*)$', y6, re.M),
                      'json_fuzz': re.findall(r'^(.*cases.*fail.*)$', y6, re.M | re.I)}
    ex['serve_e2e'] = {'driver': rd(G + '/serve-v1/driver.log'), 'fnvcmp_vs_s6_run_v1': rd(G + '/serve-v1/fnvcmp.out')}
    q8, iq = kl(od + '/kl-q8.json'), kl(od + '/kl-iq2.json')
    ex['quality_gate'] = {'set': 'Q5 KL set (prose, code, chat, spanish; 1989 positions)',
                          'reference': 'llama.cpp CPU -ub 512 (Q5 dumps)',
                          'kl': {'q8': q8[0] if q8 else None, 'iq2': iq[0] if iq else None},
                          'gate1_pass': {'q8_0': q8[1].get('gate') if q8 else None, 'iq2xs': iq[1].get('gate') if iq else None},
                          'q8_0_parity_mode_pass': q8[1].get('par') if q8 else None}
    md = rd(G + '/mtpdiv.out') or ''
    ex['mtp_exactness'] = {
        'parity_gpu': [c for c in ex['accept']['checks'] if c.startswith('A12')],
        'default_mode_single_requests': re.findall(r'^(margin .*)$', md, re.M),
        'default_mode_runs': re.findall(r'^(div-\S+ rc=\d+ sha \w+.*)$', md, re.M)}
    det = lj(G + '/det-determinism.json')
    if det:
        ex['determinism_hog'] = {g: {k: v[k] for k in ('ok', 'sessions', 'distinct_ids_logits_per_prompt',
                                                       'max_distinct_within_one_session', 'tiers_distinct', 'hog_mb',
                                                       'problems', 'decode_tok_s_median')}
                                 for g, v in det['groups'].items()}
    deta = lj(G + '/det-determinism-all.json')
    if deta:
        ex['determinism_hog_game_era_included'] = {g: {k: v[k] for k in ('ok', 'distinct_ids_logits_per_prompt',
                                                                         'tiers_distinct', 'problems')}
                                                   for g, v in deta['groups'].items()}
    ex['equal_ram'] = lj(od + '/equal-ram.json') or 'not run'
    ex['lanes_ab'] = lj(od + '/lab.json') or 'not run'
    ex['lanes_acceptance'] = lj(od + '/lanes-acceptance.json') or 'not run'
    ex['gate2'] = lj(od + '/gate2.json') or 'not run'
    post = [json.loads(l) for l in open(G + '/sessions-post.jsonl')] if os.path.exists(G + '/sessions-post.jsonl') else []
    sec = {}
    for s in post:
        n = s['name']
        sec[n] = {'rc': s['rc'], 'ours_ram_gb': s.get('ours_ram_gb'), 'strata_copy_gib': s.get('strata_copy_gib'),
                  'box_pre_vram_gb': round(s['pre']['vram_used'] / 1e9, 3),
                  'result': strata_runs(n) if s['arm'].endswith('strata') else ours_runs(f'{G}/{n}.json')}
    ex['secondary'] = sec or 'not run'
    json.dump(ex, open(od + '/extra.json', 'w'), indent=1)
    print('extra.json written:', {k: (v if isinstance(v, (bool, str)) else type(v).__name__) for k, v in ex.items()})


if __name__ == '__main__':
    main()
