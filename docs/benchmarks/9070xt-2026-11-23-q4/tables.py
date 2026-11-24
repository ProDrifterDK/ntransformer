#!/usr/bin/env python3
"""Markdown tables of Q4 bench JSONs next to Strata's numbers (strata-data/RESULTS.md, no-MTP configs).
usage: tables.py <bench.json> ...   (file names: <model>-<split>.json, model iq2|q8)"""
import json
import os
import sys

# strata-data/RESULTS.md "Full per-prompt tables" (decode tok/s median, range, GPU expert hit, file-tier MB/token)
# and DESIGN-v2b 1.3 (work / SSD wait ms per token, from Strata's own counters).
STRATA = {
    'iq2': {'S1': (19.987, '17.74-27.81', 0.831, 36.743, 19.6, 30.8),
            'S2': (10.165, '9.83-12.09', 0.672, 101.554, 24.8, 74.1),
            'P512': (13.852, '12.21-16.77', 0.709, 70.253, 26.3, 46.8)},
    'q8': {'S1': (1.919, '1.83-2.10', 0.437, 1126.019, None, None),
           'S2': (1.685, '1.63-1.75', 0.413, 1316.391, None, None),
           'P512': (1.623, '1.49-1.73', 0.368, 1322.573, None, None)},
}
LABEL = {'iq2': 'ISTA IQ2_XS', 'q8': 'Unsloth Q8_0'}


def main():
    rows = {}
    for path in sys.argv[1:]:
        b = json.load(open(path))
        model, split = os.path.basename(path)[:-5].split('-', 1)
        rows.setdefault(model, []).append((split, b))
    for model in ('iq2', 'q8'):
        if model not in rows:
            continue
        print(f'\n### {LABEL[model]}: decode tok/s, median over n measured passes (warm-up pass discarded)\n')
        print('| engine / split | prompt | n | decode tok/s median | range | vs Strata | work ms/token | SSD wait ms/token '
              '| VRAM hit | RAM-CPU | RAM-PCIe | SSD-CPU | SSD-GPU | pool GB/s | file MB/token | distinct outputs |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for p in ('S1', 'S2', 'P512'):
            s = STRATA[model][p]
            w = f'{s[4]:.1f}' if s[4] else '-'
            ww = f'{s[5]:.1f}' if s[5] else '-'
            print(f'| Strata (b) no MTP | {p} | 6 | **{s[0]:.2f}** | {s[1]} | 1.00x | {w} | {ww} | {s[2]:.3f} | - | - | - '
                  f'| - | - | {s[3]:.1f} | 6/2/4 (S1/S2/P512) |' if model == 'iq2' else
                  f'| Strata (c) no MTP | {p} | 6 | **{s[0]:.2f}** | {s[1]} | 1.00x | - | - | {s[2]:.3f} | - | - | - | - '
                  f'| - | {s[3]:.1f} | - |')
            for split, b in sorted(rows[model], key=lambda x: ('hybrid', 'gpu', 'cpu').index(x[0].split('-')[0])):
                for r in b['summary']:
                    if r['prompt'] != p:
                        continue
                    ls = r['lane_share_median']
                    print(f"| ours {split} | {p} | {r['n']} | **{r['decode_tok_s_median']:.2f}** | "
                          f"{r['decode_tok_s_min']:.2f}-{r['decode_tok_s_max']:.2f} | "
                          f"{r['decode_tok_s_median'] / s[0]:.2f}x | {r['work_ms_median']:.1f} | "
                          f"{r['ssd_wait_ms_median']:.1f} | {ls['vram']:.3f} | {ls['ram_cpu']:.3f} | {ls['ram_pcie']:.3f} | "
                          f"{ls['ssd_cpu']:.3f} | {ls['ssd_gpu']:.3f} | {r['pool_gbps_median']:.1f} | "
                          f"{r['file_mb_per_token_median']:.1f} | {r['distinct_outputs']} |")
        print()
        for split, b in rows[model]:
            print(f"- ours {split}: {b['regime']}; VRAM tier {b['vram_tier_slots']} slots (plan {b['plan_vram_cache_gb']:.2f} GB), "
                  f"arena {b['ram_tier_slots']} slots (plan {b['plan_ram_arena_gib']:.2f} GiB), pinned peak "
                  f"{b['pinned_gib']:.2f} GiB, device used peak (sysfs, all processes) {b['device_used_peak_gb']:.2f} GB, "
                  f"pool {b['pool_workers']} workers + caller, profile {os.path.basename(b['profile']) or 'none'}, "
                  f"env {b['env']}")


if __name__ == '__main__':
    main()
