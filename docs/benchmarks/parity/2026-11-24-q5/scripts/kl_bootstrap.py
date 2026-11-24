#!/usr/bin/env python3
"""Paired block bootstrap of the KL gate: mean KL(mode) - mean KL(vulkan) over the set, per mode.
Blocks of 32 consecutive positions within each prompt (the drift is autocorrelated), 4000 resamples,
fixed seed. Also the per-position median and the share of positions where the mode is above Vulkan.
usage: kl_bootstrap.py kl-<file>.json ...   (needs numpy)"""
import json
import sys

import numpy as np

for path in sys.argv[1:]:
    r = json.load(open(path))
    E = {(e["label"], e["prompt"]): np.array(e["kl_test_ref"]) for e in r["entries"]}
    prompts = sorted({p for _, p in E})
    for mode in sorted({lab for lab, _ in E} - {"vulkan"}):
        if not all((mode, p) in E for p in prompts):
            continue
        blocks = []
        for p in prompts:
            d = E[(mode, p)] - E[("vulkan", p)]
            blocks += [d[i:i + 32] for i in range(0, len(d), 32)]
        n = sum(len(b) for b in blocks)
        obs = sum(b.sum() for b in blocks) / n
        rng = np.random.default_rng(12345)
        sums = np.array([b.sum() for b in blocks])
        lens = np.array([len(b) for b in blocks])
        idx = rng.integers(0, len(blocks), size=(4000, len(blocks)))
        boot = sums[idx].sum(axis=1) / lens[idx].sum(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        allm = np.concatenate([E[(mode, p)] for p in prompts])
        allv = np.concatenate([E[("vulkan", p)] for p in prompts])
        print(f"{path.split('/')[-1]} {mode}: mean diff {obs:+.5f} (95% CI {lo:+.5f} .. {hi:+.5f}); "
              f"median {np.median(allm):.5f} vs Vulkan {np.median(allv):.5f}; positions above Vulkan {np.mean(allm > allv):.2f}")
