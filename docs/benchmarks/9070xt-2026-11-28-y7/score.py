#!/usr/bin/env python3
"""Lane y7: score the timed A/B (cycles.sh). Medians over the measured cycles (1..6, rc 0, Bonsai inactive before and
after) of the measured pass: ours from <dir>/c<N>-<arm>.json (--bench JSON), Strata from
strata-data/runs/y7-ab-c<N>-<arm>.jsonl (serve_driver, phase "measure").
Rows: decode tok/s per prompt; ratios yb/sb and ob/sb (no-MTP S1/S2/P512 + geomean vs the 1.3x row), ya/sa and
oa/sa (MTP depth 3), yc/sc and oc/sc (Q8_0); P512 prompt tok/s yb/sb, ob/sb; y7 vs gated per row (yb/ob, ya/oa,
yc/oc); distinct outputs per arm and prompt.
usage: score.py <dumps/y7/ab> [--json out]
"""
import json
import math
import os
import statistics as stt
import sys

RUNS = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'
PLEN = {'S1': 8, 'S2': 15, 'P512': 512}


def ours(path):
    d = json.load(open(path))
    out = {}
    for r in d['runs']:
        if r['warmup']:
            continue
        out[r['prompt']] = {'tok_s': r['decode_tok_s'], 'prompt_s': r['prompt_s'], 'gen': r.get('gen_hash')}
    return out


def strata(path):
    out = {}
    for line in open(path):
        j = json.loads(line)
        if j.get('kind') != 'req' or j.get('phase') == 'warmup' or not j.get('done'):
            continue
        dn = j['done']
        out[j['prompt']] = {'tok_s': dn['generated'] / dn['decode_ms'] * 1e3, 'prompt_s': dn['prompt_ms'] / 1e3,
                            'gen': hash(tuple(j.get('ids') or []))}
    return out


def main():
    d = sys.argv[1]
    sess = [json.loads(l) for l in open(f'{d}/sessions.jsonl')] if os.path.exists(f'{d}/sessions.jsonl') else []
    ok = {(s['cycle'], s['arm']) for s in sess if s['rc'] == 0 and s['cycle'] >= 1 and s['bonsai'] == 'inactive/inactive'}
    data = {}
    for (c, a) in sorted(ok):
        try:
            data[(c, a)] = strata(f'{RUNS}/{os.environ.get("STRATA_PREFIX", "y7-ab")}-c{c}-{a}.jsonl') if a.startswith('s') else ours(f'{d}/c{c}-{a}.json')
        except (OSError, ValueError, KeyError):
            pass
    def med(arm, p, k='tok_s'):
        v = [data[(c, a)][p][k] for (c, a) in data if a == arm and p in data[(c, a)]]
        return (stt.median(v), len(v)) if v else (None, 0)
    res = {'rows': {}}
    for arm in sorted({a for (_, a) in data}):
        for p in ['P1chat76', 'S1', 'S2', 'P512']:
            m, n = med(arm, p)
            if m is not None:
                gens = {data[(c, a)][p]['gen'] for (c, a) in data if a == arm and p in data[(c, a)]}
                res['rows'][f'{arm} {p}'] = {'tok_s': round(m, 3), 'n': n, 'distinct_outputs': len(gens)}
    def ratio(a, b, p, k='tok_s', inv=False):
        x, y = med(a, p, k)[0], med(b, p, k)[0]
        if x is None or y is None:
            return None
        return round(y / x if inv else x / y, 4)
    rat = {}
    for o, s_ in [('yb', 'sb'), ('ob', 'sb'), ('ya', 'sa'), ('oa', 'sa'), ('yc', 'sc'), ('oc', 'sc'), ('yb', 'ob'),
                  ('ya', 'oa'), ('yc', 'oc')]:
        prompts = ['P1chat76', 'S1', 'S2', 'P512'] if o.endswith('c') else ['S1', 'S2', 'P512']
        r = {p: ratio(o, s_, p) for p in prompts}
        g = [v for v in (r.get('S1'), r.get('S2'), r.get('P512')) if v]
        if len(g) == 3:
            r['geomean_S1_S2_P512'] = round(math.exp(sum(math.log(v) for v in g) / 3), 4)
        rat[f'{o}/{s_}'] = r
    rat['P512 prompt yb/sb'] = ratio('yb', 'sb', 'P512', 'prompt_s', inv=True)
    rat['P512 prompt ob/sb'] = ratio('ob', 'sb', 'P512', 'prompt_s', inv=True)
    res['ratios'] = rat
    res['acceptance'] = {
        'no-MTP S1 >= 1.0 (yb/sb)': rat['yb/sb'].get('S1'),
        'no-MTP P512 >= 1.0 (yb/sb)': rat['yb/sb'].get('P512'),
        'geomean vs the 1.3x row': rat['yb/sb'].get('geomean_S1_S2_P512'),
        'MTP rows ya/oa (not lower beyond noise)': rat['ya/oa'],
        'Q8_0 rows yc/oc (not lower beyond noise)': rat['yc/oc'],
    }
    print(json.dumps(res, indent=1))
    if '--json' in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
