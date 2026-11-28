#!/usr/bin/env python3
"""Lane y7: medians of the untimed prof.sh sessions per arm (session name lists below), with the projection onto
gate 5 (ours g7 ob medians x the arm/gated ratio, against Strata (b)'s gate-5 medians).
usage: summary.py <dumps/y7> [--json out]
"""
import json
import math
import statistics as stt
import sys

ARMS = {
    'gated d46fb77 (g7 binary)': ['q8a-g', 'q8b-g', 'q8c-g'],
    'y7 final (bcf4cb0, v8)': ['q8a-y', 'q8b-y', 'q8c-y', 'q9a-y', 'q9b-y', 'q10a-v8', 'q10b-v8'],
    'y7 final, old read defaults (Q4X_PREFETCH=0 Q4X_READ_CHUNK_KB=-1)': ['q8a-yold', 'q8b-yold', 'q8c-yold'],
    'MTP depth 3, y7 final': ['q8a-ymtp', 'q8b-ymtp'],
    'MTP depth 3, gated': ['q8a-gmtp', 'q8b-gmtp'],
    'Q8_0 S1/S2, y7 final': ['q8a-yq8', 'q8b-yq8'],
    'Q8_0 S1/S2, gated': ['q8a-gq8', 'q8b-gq8'],
}
GATE5_OURS = {'S1': 24.94, 'S2': 19.21, 'P512': 19.34}     # gate 5 ob medians (compare.md)
GATE5_STRATA_B = {'S1': 25.33, 'S2': 14.23, 'P512': 22.13}
GATE5_P512_PROMPT = {'ours_tok_s': 215.76, 'strata_b_tok_s': 225.85}


def main():
    d = sys.argv[1]
    out = {}
    for arm, names in ARMS.items():
        per = {}
        for n in names:
            try:
                j = json.load(open(f'{d}/{n}.json'))
            except OSError:
                continue
            for r in j['runs']:
                if r['warmup']:
                    continue
                per.setdefault(r['prompt'], {'tok_s': [], 'work': [], 'wait': [], 'mb': [], 'prompt_s': [], 'gen': set()})
                c = per[r['prompt']]
                c['tok_s'].append(r['decode_tok_s'])
                c['work'].append(r['work_ms'])
                c['wait'].append(r['ssd_wait_ms'])
                c['mb'].append(r['file_mb_per_token'])
                c['prompt_s'].append(r['prompt_s'])
                c['gen'].add(r['gen_hash'])
        out[arm] = {p: {'n': len(c['tok_s']), 'tok_s': round(stt.median(c['tok_s']), 3),
                        'range': [round(min(c['tok_s']), 2), round(max(c['tok_s']), 2)],
                        'work_ms': round(stt.median(c['work']), 2), 'ssd_wait_ms': round(stt.median(c['wait']), 2),
                        'file_mb_per_token': round(stt.median(c['mb']), 1), 'prompt_s': round(stt.median(c['prompt_s']), 3),
                        'distinct_outputs': len(c['gen'])} for p, c in per.items()}
    g, y = out['gated d46fb77 (g7 binary)'], out['y7 final (bcf4cb0, v8)']
    proj = {}
    for p in ('S1', 'S2', 'P512'):
        r = y[p]['tok_s'] / g[p]['tok_s']
        proj[p] = {'y7/gated': round(r, 4), 'projected_tok_s': round(GATE5_OURS[p] * r, 2),
                   'projected_vs_strata_b': round(GATE5_OURS[p] * r / GATE5_STRATA_B[p], 3)}
    proj['geomean_vs_strata_b'] = round(math.exp(sum(math.log(proj[p]['projected_vs_strata_b']) for p in ('S1', 'S2', 'P512')) / 3), 3)
    pr = g['P512']['prompt_s'] / y['P512']['prompt_s']
    proj['P512_prompt'] = {'gated/y7 time': round(pr, 4),
                           'projected_vs_strata_b': round(GATE5_P512_PROMPT['ours_tok_s'] * pr / GATE5_P512_PROMPT['strata_b_tok_s'], 3)}
    res = {'note': 'untimed (ionice -c 3, no CLEAN_BOX), gate budgets, one warm-up + one measured pass per session',
           'arms': out, 'projection_onto_gate5': proj}
    print(json.dumps(res, indent=1))
    if '--json' in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
