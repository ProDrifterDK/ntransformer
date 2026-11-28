#!/usr/bin/env python3
"""Lane x7 (x6's abscore.py): score ab.sh sessions. Medians [min-max] over cycles >= --first (default 1: cycle 0 discarded).
Rows: IQ2_XS P512 prompt tok/s (obn / obb vs sb, oan / oab vs sa), IQ2_XS decode tok/s S1 / S2 / P512 (new vs base,
plain and MTP), Q8_0 P1chat76 prompt s and decode P1chat76 / S1 (new vs base, vs sc). 'Beyond noise' = disjoint
ranges. usage: abscore.py <dumps/x7/ab> [--first N] [--out gate.json]
"""
import json
import os
import statistics
import sys

S = '/home/prodrifterdk/.hermes/workspaces/strata-data/runs'


def ours(o, name):
    p = os.path.join(o, name + '.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8', errors='replace'))   # d9228f3's bench JSON: raw gen_text bytes (fixed in 8035a70)
    r = {'slots': d.get('vram_tier_slots'), 'pinned_gib': d.get('pinned_gib')}
    for s in d['summary']:
        r['dec_' + s['prompt']] = s['decode_tok_s_median']
        r['pp_' + s['prompt']] = s['prompt_tok_s_median']
    for x in d['runs']:
        if not x.get('warmup'):
            r['prompt_s_' + x['prompt']] = x['prompt_s']
    return r


def strata(name):
    p = os.path.join(S, 'x7ab-' + name + '.jsonl')
    if not os.path.exists(p):
        return None
    r = {}
    for line in open(p):
        d = json.loads(line)
        if d.get('kind') != 'req' or d.get('phase') != 'measure' or not d.get('done'):
            continue
        x = d['done']
        r['pp_' + d['prompt']] = 1000.0 * x['prompt'] / x['prompt_ms']
        r['prompt_s_' + d['prompt']] = x['prompt_ms'] / 1000.0
        r['dec_' + d['prompt']] = 1000.0 * x['generated'] / x['decode_ms']
    return r


def med(v):
    v = [x for x in v if x is not None]
    return [round(statistics.median(v), 3), round(min(v), 3), round(max(v), 3), len(v)] if v else None


def main():
    o = sys.argv[1]
    first = int(sys.argv[sys.argv.index('--first') + 1]) if '--first' in sys.argv else 1
    out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
    rows = [json.loads(line) for line in open(os.path.join(o, 'sessions.jsonl'))]
    cyc = sorted({r['cycle'] for r in rows if r['cycle'] >= first and r['rc'] == 0})
    res_dropped = [r['name'] for r in rows if r.get('bonsai_after', '000') != '000']
    data = {}
    for r in rows:
        if r['cycle'] < first or r['rc'] != 0 or r.get('bonsai_after', '000') != '000':
            continue   # failed, or Bonsai woke during the session (contaminated)
        v = strata(r['name']) if r['arm'] in ('sa', 'sb', 'sc') else ours(o, r['name'])
        if v:
            data.setdefault(r['arm'], {})[r['cycle']] = v
    res = {'cycles': cyc, 'dropped_bonsai': res_dropped, 'rows': {}}

    def row(label, arm, key):
        res['rows'][label] = med([data.get(arm, {}).get(c, {}).get(key) for c in cyc])

    for a in ('sb', 'obn', 'obb', 'sa', 'oan', 'oab'):
        row('P512 prompt tok/s ' + a, a, 'pp_P512')
        for p in ('S1', 'S2', 'P512'):
            row('decode %s %s' % (p, a), a, 'dec_' + p)
    for a in ('sc', 'ocn', 'ocb'):
        row('Q8_0 P1chat76 prompt s ' + a, a, 'prompt_s_P1chat76')
        for p in ('P1chat76', 'S1'):
            row('Q8_0 decode %s %s' % (p, a), a, 'dec_' + p)
    R = res['rows']

    def ratio(a, b):
        return round(R[a][0] / R[b][0], 3) if R.get(a) and R.get(b) else None

    res['acceptance'] = {
        'P512 new / Strata (b)': ratio('P512 prompt tok/s obn', 'P512 prompt tok/s sb'),
        'P512 new MTP / Strata (a)': ratio('P512 prompt tok/s oan', 'P512 prompt tok/s sa'),
        'P512 base / Strata (b)': ratio('P512 prompt tok/s obb', 'P512 prompt tok/s sb'),
        'P512 base MTP / Strata (a)': ratio('P512 prompt tok/s oab', 'P512 prompt tok/s sa'),
        'Q8_0 P1 prompt new / base (time)': ratio('Q8_0 P1chat76 prompt s ocn', 'Q8_0 P1chat76 prompt s ocb'),
        'Q8_0 P1 prompt new / Strata (time)': ratio('Q8_0 P1chat76 prompt s ocn', 'Q8_0 P1chat76 prompt s sc'),
    }
    noise = {}
    for n, b in (('obn', 'obb'), ('oan', 'oab'), ('ocn', 'ocb')):
        for k in [k for k in R if k.endswith(' ' + n)]:
            kb = k[:-len(n)] + b
            if R.get(k) and R.get(kb):
                lo_n, hi_n, lo_b, hi_b = R[k][1], R[k][2], R[kb][1], R[kb][2]
                # g6: arm names in the key (with ' new/base' the MTP pair overwrote the plain pair's row)
                noise[k[:-len(n) - 1] + f' {n}/{b}'] = [round(R[k][0] / R[kb][0], 3),
                                                        'beyond noise' if hi_n < lo_b or hi_b < lo_n else 'noise']
    res['new_vs_base'] = noise
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
