#!/usr/bin/env python3
"""Replay an engine routing trace (Q4X_TRACE) through the T0.4 cache simulator (T2.3).

Checks that the engine's two-tier cache behaves like the simulator's model of it, and turns
the measured hit rates into the DESIGN.md 3.2 / T0.4 decode estimate at a given NVMe rate.

The trace has one line per (position, layer): pos, layer, ids (top-k order), weights, and the
source of each expert as the engine saw it (V = VRAM tier, R = pinned RAM tier, N = NVMe).
The replay uses q4x_cache_sim.SlruIndex (the port of ds41::ExpertCacheIndex) with the
near-exclusive two-tier rule of DESIGN 2.4 (VRAM hits do not touch the RAM index; a VRAM miss
looks up / inserts into RAM).

usage: q4x_trace_replay.py <trace.tsv> --vram-slots N --ram-slots N [--vram-prot 75] [--ram-prot 50]
       [--from-pos P] [--nvme-gbps 3.34] [--pcie-gbps 14.4] [--t-fixed 0.045] [--json out.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4x_cache_sim import SlruIndex, N_EXPERTS, TOPK, tok_s  # noqa: E402

EXPERT_BYTES = 5222400
N_LAYERS = 48


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            p = line.rstrip('\n').split('\t')
            rows.append((int(p[0]), int(p[1]), [int(x) for x in p[2].split(',')], p[4]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--vram-slots', type=int, required=True)
    ap.add_argument('--ram-slots', type=int, required=True)
    ap.add_argument('--vram-prot', type=int, default=75)
    ap.add_argument('--ram-prot', type=int, default=50)
    ap.add_argument('--from-pos', type=int, default=0, help='first position counted in the rates')
    ap.add_argument('--nvme-gbps', type=float, default=3.34)
    ap.add_argument('--pcie-gbps', type=float, default=14.4)
    ap.add_argument('--t-fixed', type=float, default=0.045)
    ap.add_argument('--json')
    a = ap.parse_args()
    rows = load(a.trace)
    vram = SlruIndex(a.vram_slots, a.vram_prot)
    ram = SlruIndex(a.ram_slots, a.ram_prot)
    cnt = {'eng': {'V': 0, 'R': 0, 'N': 0}, 'sim': {'V': 0, 'R': 0, 'N': 0}}
    agree = total = 0
    for pos, layer, ids, src in rows:
        vram.begin_batch()
        ram.begin_batch()
        for k, e in enumerate(ids):
            key = layer * N_EXPERTS + e
            hit, _, _ = vram.lookup_or_reserve(key)
            if hit:
                s = 'V'
            else:
                rhit, _, _ = ram.lookup_or_reserve(key)
                s = 'R' if rhit else 'N'
            if pos >= a.from_pos:
                cnt['sim'][s] += 1
                cnt['eng'][src[k]] += 1
                agree += s == src[k]
                total += 1
    out = {'trace': a.trace, 'positions_counted_from': a.from_pos, 'accesses': total,
           'per_access_agreement': agree / total if total else None,
           'tiers': {'vram_slots': a.vram_slots, 'ram_slots': a.ram_slots, 'vram_prot': a.vram_prot,
                     'ram_prot': a.ram_prot}}
    for who in ('eng', 'sim'):
        c = cnt[who]
        hv, hr = c['V'] / total, c['R'] / total
        out[who] = {'h_vram': hv, 'h_ram': hr, 'miss': 1 - hv - hr,
                    'miss_gb_per_token': (1 - hv - hr) * N_LAYERS * TOPK * EXPERT_BYTES / 1e9,
                    'design_3_2_tok_s': tok_s(hv, hr, EXPERT_BYTES, N_LAYERS, a.nvme_gbps * 1e9,
                                              a.pcie_gbps * 1e9, a.t_fixed),
                    'io_only_ceiling_tok_s': 1.0 / ((1 - hv - hr) * N_LAYERS * TOPK * EXPERT_BYTES /
                                                    (a.nvme_gbps * 1e9))}
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
