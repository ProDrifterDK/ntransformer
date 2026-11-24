#!/usr/bin/env python3
# Medians over the A/B cycles of ab.sh: decode tok/s, work and SSD wait per (variant, prompt),
# next to Strata's no-MTP numbers. usage: ab_sum.py <tag> [--json OUT]
import glob, json, statistics as S, sys
tag = sys.argv[1]
D = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/wp2'
STRATA = {'S1': 19.99, 'S2': 10.16, 'P512': 13.85}   # strata-data/RESULTS.md config (b), no MTP
rows, meta = {}, {}
for f in sorted(glob.glob(f'{D}/ab-{tag}-c*-*.json')):
    b = json.load(open(f))
    v = f.rsplit('-', 1)[1][:-5]
    meta.setdefault(v, []).append({k: b.get(k) for k in ('split', 'vram_tier_slots', 'ram_tier_slots', 'device_used_peak_gb',
                                                         'pinned_gib')})
    for s in b['summary']:
        r = rows.setdefault((v, s['prompt']), {'tok_s': [], 'work': [], 'wait': [], 'file_mb': []})
        r['tok_s'].append(s['decode_tok_s_median']); r['work'].append(s['work_ms_median'])
        r['wait'].append(s['ssd_wait_ms_median']); r['file_mb'].append(s['file_mb_per_token_median'])
out = {}
print(f"{'var':3s} {'prompt':6s} {'n':>2s} {'tok/s med':>9s} {'range':>13s} {'Strata':>6s} {'ratio':>5s} {'work ms':>8s} {'work range':>13s} {'wait ms':>8s} {'file MB/tok':>11s}")
for (v, p), r in sorted(rows.items(), key=lambda kv: (['S1', 'S2', 'P512'].index(kv[0][1]), kv[0][0])):
    t = S.median(r['tok_s'])
    o = {'n': len(r['tok_s']), 'tok_s_median': t, 'tok_s_min': min(r['tok_s']), 'tok_s_max': max(r['tok_s']),
         'work_ms_median': S.median(r['work']), 'work_ms_min': min(r['work']), 'work_ms_max': max(r['work']),
         'ssd_wait_ms_median': S.median(r['wait']), 'file_mb_per_token_median': S.median(r['file_mb']),
         'strata_tok_s': STRATA[p], 'ratio': t / STRATA[p], 'tok_s_runs': r['tok_s'], 'work_ms_runs': r['work']}
    out.setdefault(v, {})[p] = o
    print(f"{v:3s} {p:6s} {o['n']:2d} {t:9.2f} {o['tok_s_min']:6.2f}-{o['tok_s_max']:6.2f} {STRATA[p]:6.2f} {o['ratio']:5.2f} "
          f"{o['work_ms_median']:8.1f} {o['work_ms_min']:6.1f}-{o['work_ms_max']:6.1f} {o['ssd_wait_ms_median']:8.1f} {o['file_mb_per_token_median']:11.1f}")
for m, v in meta.items():
    print(m, 'vram slots', sorted({x['vram_tier_slots'] for x in v}), 'ram slots', sorted({x['ram_tier_slots'] for x in v}),
          'device peak GB', max(x['device_used_peak_gb'] or 0 for x in v), 'pinned GiB', max(x['pinned_gib'] or 0 for x in v))
if '--json' in sys.argv:
    json.dump({'per_variant': out, 'meta': meta}, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
