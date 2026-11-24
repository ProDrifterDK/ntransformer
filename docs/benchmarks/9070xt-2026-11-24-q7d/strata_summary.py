#!/usr/bin/env python3
"""Strata serve_driver JSONL (strata-data/scripts/run_qwen.sh) -> per prompt decode tok/s (generated /
decode_ms, Strata's own rate), acceptance and prefill tok/s over the measured reps; medians.
usage: strata_summary.py <run.jsonl>... [--json out.json]"""
import json, statistics, sys

files = [a for a in sys.argv[1:] if a.endswith('.jsonl')]
by = {}
peaks = []
for f in files:
    for line in open(f):
        r = json.loads(line)
        if r.get('kind') == 'summary':
            peaks.append(r.get('vram_used_peak'))
        if r.get('kind') != 'req' or r.get('phase') != 'measure':
            continue
        d = r['done']
        o = by.setdefault(r['prompt'], {'tok_s': [], 'acc': [], 'prefill': []})
        o['tok_s'].append(round(d['generated'] / d['decode_ms'] * 1e3, 3))
        o['acc'].append(d['drafts_accepted'] / max(1, d['drafts_offered']))
        o['prefill'].append(d['prompt'] / d['prompt_ms'] * 1e3)
out = {'files': files, 'vram_used_peak_bytes': peaks}
for p in ('S1', 'S2', 'P512'):
    if p not in by:
        continue
    o = by[p]
    out[p] = {'n': len(o['tok_s']), 'tok_s': o['tok_s'], 'median_tok_s': round(statistics.median(o['tok_s']), 2),
              'median_acceptance': round(statistics.median(o['acc']), 3),
              'median_prefill_tok_s': round(statistics.median(o['prefill']), 1)}
    print(p, out[p])
print('vram_used_peak', peaks)
if '--json' in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
