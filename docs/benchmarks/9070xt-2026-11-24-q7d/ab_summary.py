#!/usr/bin/env python3
"""q7d A/B summary: per mode and prompt, the measured passes (warm-up excluded) of every bench JSON
matching a glob. Prints tok/s per pass, the median, and median work / SSD wait / file MB / VRAM hit.
usage: ab_summary.py '<glob of bench JSONs>' [--json out.json]"""
import glob, json, statistics, sys

files = sorted(glob.glob(sys.argv[1]))
out = {}
for f in files:
    d = json.load(open(f))
    mode = 'MTP' if d.get('mtp_depth', 0) else 'PLAIN'
    if 'VERIFY_BATCH=0' in json.dumps(d.get('env', '')):
        mode = 'MTPTM'
    for r in d['runs']:
        if r.get('warmup'):
            continue
        o = out.setdefault(mode, {}).setdefault(r['prompt'], {'tok_s': [], 'work_ms': [], 'ssd_wait_ms': [],
                                                              'file_mb': [], 'vram_hit': [], 'acc': [], 'slots': [],
                                                              'files': []})
        o['tok_s'].append(r['decode_tok_s'])
        o['work_ms'].append(r['work_ms'])
        o['ssd_wait_ms'].append(r['ssd_wait_ms'])
        o['file_mb'].append(r['file_mb_per_token'])
        o['vram_hit'].append(r['vram_hit'])
        o['slots'].append(d['vram_tier_slots'])
        o['files'].append(f.split('/')[-1])
        if 'mtp_acceptance' in r:
            o['acc'].append(r['mtp_acceptance'])
summary = {}
for mode in sorted(out):
    for p in ('S1', 'S2', 'P512'):
        if p not in out[mode]:
            continue
        o = out[mode][p]
        med = {k: round(statistics.median(v), 3) for k, v in o.items() if v and k not in ('files', 'slots')}
        summary.setdefault(mode, {})[p] = {'n': len(o['tok_s']), 'tok_s_passes': o['tok_s'],
                                           'vram_tier_slots': sorted(set(o['slots'])), **{'median_' + k: v for k, v in med.items()}}
        print(f"{mode:6s} {p:5s} n={len(o['tok_s'])} tok/s {o['tok_s']} median {med['tok_s']:.2f} | work {med['work_ms']:.1f} "
              f"ssd_wait {med['ssd_wait_ms']:.1f} file_mb {med['file_mb']:.1f} vram_hit {med['vram_hit']:.3f} "
              f"acc {med.get('acc', '-')} slots {sorted(set(o['slots']))}")
if '--json' in sys.argv:
    json.dump(summary, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
