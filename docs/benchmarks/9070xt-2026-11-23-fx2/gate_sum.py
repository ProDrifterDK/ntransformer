#!/usr/bin/env python3
# Medians over the gate cycles: decode tok/s, work and SSD wait per (mode, prompt), next to Strata.
# usage: gate_sum.py <tag> [--json OUT]
import glob, json, statistics as S, sys
tag = sys.argv[1]
D = '/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/fx2'
STRATA = {'S1': 19.99, 'S2': 10.16, 'P512': 13.85}   # strata-data/RESULTS.md config (b), no MTP
rows = {}
meta = {}
for f in sorted(glob.glob(f'{D}/gate-{tag}-c*-*.json')):
    b = json.load(open(f))
    mode = f.rsplit('-', 1)[1][:-5]
    meta.setdefault(mode, []).append({k: b.get(k) for k in ('split', 'vram_tier_slots', 'ram_tier_slots', 'device_used_peak_gb',
                                                            'pinned_gib', 'pool_workers', 'plan_vram_cache_gb')})
    for s in b['summary']:
        r = rows.setdefault((mode, s['prompt']), {'tok_s': [], 'work': [], 'wait': [], 'pool': [], 'file_mb': []})
        r['tok_s'].append(s['decode_tok_s_median']); r['work'].append(s['work_ms_median'])
        r['wait'].append(s['ssd_wait_ms_median']); r['pool'].append(s['pool_gbps_median'])
        r['file_mb'].append(s['file_mb_per_token_median'])
out = {}
print(f"{'mode':7s} {'prompt':6s} {'n':>2s} {'tok/s med':>9s} {'range':>13s} {'Strata':>6s} {'ratio':>5s} {'work ms':>8s} {'wait ms':>8s} {'pool GB/s':>9s} {'file MB/tok':>11s}")
for (mode, p), r in sorted(rows.items(), key=lambda kv: (kv[0][0], ['S1', 'S2', 'P512'].index(kv[0][1]))):
    t = S.median(r['tok_s'])
    o = {'n': len(r['tok_s']), 'tok_s_median': t, 'tok_s_min': min(r['tok_s']), 'tok_s_max': max(r['tok_s']),
         'work_ms_median': S.median(r['work']), 'ssd_wait_ms_median': S.median(r['wait']),
         'pool_gbps_median': S.median(r['pool']), 'file_mb_per_token_median': S.median(r['file_mb']),
         'strata_tok_s': STRATA[p], 'ratio': t / STRATA[p], 'tok_s_runs': r['tok_s'], 'work_ms_runs': r['work']}
    out.setdefault(mode, {})[p] = o
    print(f"{mode:7s} {p:6s} {o['n']:2d} {t:9.2f} {o['tok_s_min']:6.2f}-{o['tok_s_max']:6.2f} {STRATA[p]:6.2f} {o['ratio']:5.2f} "
          f"{o['work_ms_median']:8.1f} {o['ssd_wait_ms_median']:8.1f} {o['pool_gbps_median']:9.1f} {o['file_mb_per_token_median']:11.1f}")
for m, v in meta.items():
    print(m, 'vram slots', sorted({x['vram_tier_slots'] for x in v}), 'ram slots', sorted({x['ram_tier_slots'] for x in v}),
          'device peak GB', max(x['device_used_peak_gb'] or 0 for x in v), 'pinned GiB', max(x['pinned_gib'] or 0 for x in v))
if '--json' in sys.argv:
    json.dump({'per_mode': out, 'meta': meta}, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
