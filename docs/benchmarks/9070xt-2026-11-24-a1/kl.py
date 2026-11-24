#!/usr/bin/env python3
"""A1: forced-token KL of an approximate mode against exact mode.

Both files are --dump-logits outputs (raw f32 [positions][vocab]) of the same forced token ids
(prompt + exact mode's greedy continuation fed as the prompt, -n 1). Position p's logits predict
token p + 1. Reports, over the continuation positions [first, n - 1) (first = prompt length - 1)
and over all positions: mean KL(exact || approx) in nats, its max, top-1 agreement, and the
largest |logit| difference. Needs numpy (the gguf-convert venv).

usage: kl.py <exact.f32> <approx.f32> <vocab> <prompt_len> [--json]
"""
import json
import sys

import numpy as np


def log_softmax(x):
    m = x.max(axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))


def main():
    a = sys.argv[1:]
    if len(a) < 4:
        print(__doc__)
        sys.exit(2)
    vocab, plen = int(a[2]), int(a[3])
    e = np.memmap(a[0], dtype=np.float32, mode="r")
    q = np.memmap(a[1], dtype=np.float32, mode="r")
    if e.size != q.size or e.size % vocab:
        sys.exit(f"size mismatch: {e.size} vs {q.size} floats (vocab {vocab})")
    n = e.size // vocab
    e = e.reshape(n, vocab)
    q = q.reshape(n, vocab)
    kl = np.empty(n)
    top1 = np.empty(n, dtype=bool)
    dmax = 0.0
    for p in range(n):
        le = log_softmax(e[p].astype(np.float64))
        lq = log_softmax(q[p].astype(np.float64))
        if not (np.isfinite(le).all() and np.isfinite(lq).all()):
            sys.exit(f"non-finite logits at position {p}")
        kl[p] = float(np.sum(np.exp(le) * (le - lq)))
        top1[p] = int(np.argmax(e[p])) == int(np.argmax(q[p]))
        dmax = max(dmax, float(np.max(np.abs(e[p] - q[p]))))
    first = max(0, plen - 1)
    cont = slice(first, n - 1)
    r = {
        "positions": n,
        "continuation_positions": n - 1 - first,
        "kl_mean_continuation": float(kl[cont].mean()) if n - 1 > first else None,
        "kl_max_continuation": float(kl[cont].max()) if n - 1 > first else None,
        "top1_agree_continuation": float(top1[cont].mean()) if n - 1 > first else None,
        "kl_mean_all": float(kl.mean()),
        "top1_agree_all": float(top1.mean()),
        "max_abs_logit_diff": dmax,
        "first_kl_above_1e-6": int(np.argmax(kl > 1e-6)) if (kl > 1e-6).any() else None,
    }
    print(json.dumps(r) if "--json" in a else "\n".join(f"{k}: {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
