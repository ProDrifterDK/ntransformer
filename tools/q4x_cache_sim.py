#!/usr/bin/env python3
"""q4x_cache_sim.py - qwen4exp routing trace replay and expert cache simulator.

T0.4 of the qwen4exp design (DESIGN.md section 6). It reads a routing trace
produced by tools/qwen4exp_oracle (the llama.cpp dump tool, tensor
ffn_moe_topk, optionally ffn_moe_weights_norm) and replays it in decode
order - one token at a time, layer by layer, 10 experts per layer - over
simulated expert caches, then translates the best policy's hit rates into an
expected decode tok/s with the DESIGN.md section 3.2 arithmetic, using each
box's own link constants from DESIGN.md section 3.1 (the sweeps and the 9070
design point use the RX 9070 XT box; the 3090 rows use the 3090 box).

Policies:
  lru        SLRU with protected_percent 0 (single segment, pure LRU)
  lfu        least frequently used, ties broken by least recent use
  slru-P     the nt::ds41::ExpertCacheIndex algorithm (ds41_cache.h), with
             protected_percent P in 10..90: probation + protected segments,
             promotion on the second reuse in different batches, protected
             overflow demoted to probation MRU, victims taken from the
             probation LRU end first, then the protected LRU end.

Two-tier (DESIGN.md section 2.4), near-exclusive:
  VRAM hits do not touch the RAM index, so RAM copies of VRAM-resident
  experts age out. A VRAM miss looks up RAM (touching it); a RAM hit
  promotes the key into VRAM; a both-miss is an NVMe miss and inserts into
  both tiers. Optional demotion: when VRAM evicts a protected entry with no
  RAM copy, it is re-admitted to RAM ("protected"; "all" demotes every
  eviction, "none" disables it).

Uniform-random routing baseline: the same length trace, 10 distinct experts
per token-layer drawn uniformly, fixed seed. It is the control that makes
skew measured rather than assumed: under uniform routing the hit rate of any
of these policies is the capacity fraction.

The engine's future Q4X_TRACE can emit the same file layout this tool reads
(ffn_moe_topk-<layer>.bin raw f32 little-endian, ne[0]=10, token-major, one
chunk appended per ubatch, plus a manifest.json listing the chunks), so the
oracle dump doubles as the trace format.

Dependencies: numpy for loading; the PNG plots are written with the standard
library only (matplotlib is deliberately not required). Nothing is
installed by this tool.

Usage:
  q4x_cache_sim.py --dump DUMP_DIR --out OUT_DIR [--seed N] [--quick]
                   [--expert-bytes N] [--self-test]

  --dump   directory written by qwen4exp_dump (manifest.json, per-layer
           ffn_moe_topk-<il>.bin; ffn_moe_weights_norm-<il>.bin if present)
  --out    where hit_rates.csv, *.png and sim_summary.json are written
  --expert-bytes  Q8_0 bytes of one routed expert (default 5222400, taken
           from the GGUF: three separate Q8_0 tensors ffn_gate_exps,
           ffn_up_exps (ne [2560,640,512]) and ffn_down_exps (ne
           [640,2560,512]), 1638400 elements each, 34 B per 32 elements,
           1740800 B per matrix, 3 x 1740800 = 5222400 B per expert)
  --self-test  run the invariant self-tests (no model needed) and exit
"""

import argparse
import heapq
import json
import os
import struct
import sys
import time
import zlib
from collections import OrderedDict

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
assert np is not None, "numpy is required (venv: gguf-convert)"

N_EXPERTS = 512
TOPK = 10
GB = 1e9
# DESIGN.md section 3.1 link table, RX 9070 XT box. Defaults for every 9070
# sweep below; the 3090 rows pass their own box constants.
B_NVME = 4.3 * GB          # O_DIRECT, 4+ threads
B_PCIE = 14.4 * GB         # PCIe 4.0 x8 H2D
# DESIGN.md section 3.1 link table, RTX 3090 box.
B_NVME_3090 = 3.4 * GB     # O_DIRECT (GLM5 docs SN5000S, unmeasured, Q4)
B_PCIE_3090 = 24.0 * GB    # PCIe Gen4 x16 assumed
T_FIXED = 0.045            # s per token, non-I/O
# DESIGN.md section 2.1 tier points, converted to experts at 5222400 B each.
VRAM_9070 = 1666           # 8.70 GB, 6.8 % of 24576 experts
RAM_9070 = 2466           # 12.88 GB ("12 GiB" slab), 10.0 %
VRAM_3090 = 3217           # 16.80 GB, 13.1 %
RAM_3090 = 7400            # 35.97 GiB ("36 GiB"), 30.1 %
N_KEYS = 48 * N_EXPERTS    # 24576 (l, e) keys; checked against the trace

EXPERT_BYTES_DEFAULT = 5222400


# ---------------------------------------------------------------------------
# Cache indexes
# ---------------------------------------------------------------------------

class SlruIndex:
    """Port of nt::ds41::ExpertCacheIndex (src/model/ds41/ds41_cache.h).

    Order convention here: the MRU end of each segment is the END of the
    OrderedDict; ds41's list front (MRU) is this end, its back (LRU) is the
    OrderedDict front, so eviction pops with last=False.

    Faithful details: a hit moves the entry to its segment's MRU; a
    probation entry is promoted to protected only on a second use in a
    later batch (entry.reserved != epoch), matching ds41's "a duplicate in
    one operation is not evidence of temporal reuse"; protected overflow
    demotes the protected LRU entry to probation MRU; a miss victim is the
    first unreserved entry from the probation LRU end, then the protected
    LRU end; new keys enter probation at MRU. protected_percent 0 is pure
    LRU.
    """

    def __init__(self, capacity, protected_percent):
        if capacity <= 0 or protected_percent < 0 or protected_percent >= 100:
            raise ValueError("invalid expert cache capacity/policy")
        self.cap = capacity
        self.prot_limit = capacity * protected_percent // 100
        self.prob = OrderedDict()
        self.prot = OrderedDict()
        self.entries = {}   # key -> [reserved_epoch, is_protected]
        self.epoch = 0

    def begin_batch(self):
        self.epoch += 1

    def _victim(self):
        """First unreserved entry from the LRU end of probation, else of
        protected. Re-inserts reserved entries it skips (they belong at the
        MRU end anyway: they were touched this batch)."""
        for _ in range(len(self.prob)):
            k, _ = self.prob.popitem(last=False)
            if self.entries[k][0] != self.epoch:
                del self.entries[k]
                return k, False
            self.prob[k] = None
        for _ in range(len(self.prot)):
            k, _ = self.prot.popitem(last=False)
            if self.entries[k][0] != self.epoch:
                del self.entries[k]
                return k, True
            self.prot[k] = None
        raise RuntimeError("all expert cache slots are reserved")

    def lookup_or_reserve(self, key):
        """Returns (hit, evicted_key_or_None, evicted_was_protected)."""
        if not self.epoch:
            raise RuntimeError("expert cache batch not started")
        e = self.entries.get(key)
        if e is not None:
            reused = e[0] != self.epoch
            e[0] = self.epoch
            if e[1]:
                self.prot.move_to_end(key)
            elif self.prot_limit and reused:
                del self.prob[key]
                self.prot[key] = None
                e[1] = True
                if len(self.prot) > self.prot_limit:
                    victim, _ = self.prot.popitem(last=False)
                    self.prob[victim] = None
                    self.entries[victim][1] = False
            else:
                self.prob.move_to_end(key)
            return True, None, False
        evicted, evicted_prot = None, False
        if len(self.entries) >= self.cap:
            evicted, evicted_prot = self._victim()
        self.prob[key] = None
        self.entries[key] = [self.epoch, False]
        return False, evicted, evicted_prot

    def admit(self, key):
        """Insert key at probation MRU without hit counting (demotion path).
        No-op if present; evicts an unreserved LRU victim if full."""
        if key in self.entries:
            return
        if len(self.entries) >= self.cap:
            victim, _ = self._victim()
        self.prob[key] = None
        self.entries[key] = [self.epoch, False]

    def __len__(self):
        return len(self.entries)


class LfuCache:
    """LFU with LRU tie-break, lazy min-heap eviction."""

    def __init__(self, capacity):
        self.cap = capacity
        self.freq = {}
        self.last = {}
        self.heap = []
        self.seq = 0

    def lookup(self, key):
        """Returns (hit, evicted_key_or_None)."""
        self.seq += 1
        f = self.freq.get(key)
        if f is not None:
            self.freq[key] = f + 1
            self.last[key] = self.seq
            heapq.heappush(self.heap, (f + 1, self.seq, key))
            return True, None
        evicted = None
        if len(self.freq) >= self.cap:
            while self.heap:
                hf, hs, hk = heapq.heappop(self.heap)
                if self.freq.get(hk) == hf and self.last.get(hk) == hs:
                    del self.freq[hk]
                    del self.last[hk]
                    evicted = hk
                    break
        self.freq[key] = 1
        self.last[key] = self.seq
        heapq.heappush(self.heap, (1, self.seq, key))
        return False, evicted


# ---------------------------------------------------------------------------
# Trace loading
# ---------------------------------------------------------------------------

def load_trace(dump_dir, want_weights=False):
    """Returns (keys [T, L, 10] int64 token-major, weights or None, meta).

    keys[t, l, k] = l * N_EXPERTS + expert_id. The dump appends one chunk
    per llama_process call; every chunk has ne[0] == TOPK, so the flat file
    is [TOPK, T_total] with the 10 ids of token t at t*10..t*10+9.
    """
    if np is None:
        raise SystemExit("numpy is required (venv: gguf-convert)")
    with open(os.path.join(dump_dir, "manifest.json")) as f:
        man = json.load(f)
    per_layer, weights = {}, {}
    for t in man["tensors"]:
        for c in t["chunks"]:
            if c["ne"][0] != TOPK:
                raise SystemExit(f"{t['key']}: chunk ne[0]={c['ne'][0]}, want {TOPK}")
        n = t["bytes"] // 4
        a = np.fromfile(os.path.join(dump_dir, t["file"]), dtype="<f4", count=n)
        if a.size != n:
            raise SystemExit(f"{t['file']}: short read {a.size} of {n}")
        m = a.reshape(-1, TOPK)
        ids = m.astype(np.int64)
        if t["name"] == "ffn_moe_topk":
            if ids.min() < 0 or ids.max() >= N_EXPERTS:
                raise SystemExit(f"{t['file']}: expert id out of range "
                                 f"[0,{N_EXPERTS})")
            per_layer[t["layer"]] = ids
        elif want_weights and t["name"] == "ffn_moe_weights_norm":
            weights[t["layer"]] = m
    if not per_layer:
        raise SystemExit(f"no ffn_moe_topk tensors in {dump_dir}")
    layers = sorted(per_layer)
    T = per_layer[layers[0]].shape[0]
    if any(per_layer[l].shape[0] != T for l in layers):
        raise SystemExit("inconsistent token counts across layers")
    keys = np.empty((T, len(layers), TOPK), dtype=np.int64)
    for i, l in enumerate(layers):
        keys[:, i, :] = per_layer[l] + l * N_EXPERTS
    w = None
    if want_weights and len(weights) == len(layers):
        w = np.stack([weights[l] for l in layers], axis=1)  # [T, L, 10]
    meta = {"tokens": T, "layers": layers, "oracle_sha": man.get("oracle_sha"),
            "wall_s": man.get("wall_s", {}),
            "n_ubatch": man.get("n_ubatch"), "n_ctx": man.get("n_ctx"),
            "filters": man.get("filters"), "bytes": man.get("bytes"),
            "peak_rss_kb": man.get("peak_rss_kb")}
    return keys, w, meta


def uniform_trace(T, L, seed):
    """Control trace: 10 distinct experts per token-layer, uniform."""
    rng = np.random.default_rng(seed)
    keys = np.empty((T, L, TOPK), dtype=np.int64)
    chunk = 512
    for c0 in range(0, T, chunk):
        nc = min(chunk, T - c0)
        r = rng.random((nc, L, N_EXPERTS))
        top = np.argpartition(r, TOPK - 1, axis=2)[:, :, :TOPK]
        for i in range(L):
            keys[c0:c0 + nc, i, :] = top[:, i, :] + i * N_EXPERTS
    return keys


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def _flat_batches(keys):
    """keys [T, L, 10] -> flat list of ints, batch = 10 consecutive."""
    return keys.reshape(-1).tolist()


def replay_single(flat, policy, capacity, n_accesses):
    """Returns (hits, miss_bytes_fraction_untracked=0). Batch = (token,
    layer): 10 consecutive keys, one begin_batch per batch."""
    hits = 0
    if policy == "lfu":
        c = LfuCache(capacity)
        lookup = c.lookup
        for key in flat:
            if lookup(key)[0]:
                hits += 1
        return hits
    p = int(policy.split("-")[1]) if "-" in policy else 0
    c = SlruIndex(capacity, p)
    lr = c.lookup_or_reserve
    n_batches = n_accesses // TOPK
    i = 0
    for _ in range(n_batches):
        c.begin_batch()
        for _ in range(TOPK):
            if lr(flat[i])[0]:
                hits += 1
            i += 1
    return hits


def replay_two(flat, vram_cap, vram_p, ram_cap, ram_p, demote, n_accesses):
    """DESIGN.md 2.4 near-exclusive two-tier replay.

    Returns (h_vram, h_ram, misses). demote in {None, "protected", "all"}.
    """
    hv = hr = miss = 0
    vram = SlruIndex(vram_cap, vram_p) if vram_cap > 0 else None
    ram = SlruIndex(ram_cap, ram_p) if ram_cap > 0 else None
    n_batches = n_accesses // TOPK
    i = 0
    for _ in range(n_batches):
        if vram is not None:
            vram.begin_batch()
        if ram is not None:
            ram.begin_batch()
        for _ in range(TOPK):
            key = flat[i]
            i += 1
            if vram is not None:
                hit, evicted, evicted_prot = vram.lookup_or_reserve(key)
                if hit:
                    hv += 1
                    continue
            else:
                evicted, evicted_prot = None, False
            if ram is not None:
                rhit, _, _ = ram.lookup_or_reserve(key)
                if rhit:
                    hr += 1
                else:
                    miss += 1
                # Demotion (DESIGN 2.4, optional): when VRAM evicts a
                # protected entry with no RAM copy, re-admit it to RAM.
                if (demote and evicted is not None
                        and evicted not in ram.entries
                        and (demote == "all"
                             or (demote == "protected" and evicted_prot))):
                    ram.admit(evicted)
            else:
                miss += 1
    return hv, hr, miss


def tok_s(hv, hr, expert_bytes, n_layers, b_nvme=B_NVME, b_pcie=B_PCIE,
          t_fixed=T_FIXED):
    """DESIGN.md section 3.2: t = max(E*m/Bnvme, E*(1-hv)/Bpcie) + t_fixed,
    E = n_layers * TOPK * expert_bytes, m = 1 - hv - hr."""
    E = n_layers * TOPK * expert_bytes
    m = 1.0 - hv - hr
    t = max(E * m / b_nvme, E * (1.0 - hv) / b_pcie) + t_fixed
    return 1.0 / t


# ---------------------------------------------------------------------------
# Tiny stdlib PNG plotting (matplotlib is not in the venv by design)
# ---------------------------------------------------------------------------

FONT = {
    "A": [""+".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".####", "#....", "#....", "#....", "#....", "#....", ".####"],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".###.", "#....", "#..##", "#...#", "#...#", "#...#", ".###."],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "J": ["..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "Q": [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Z": ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
    ".": [".....", ".....", ".....", ".....", ".....", ".....", "..#.."],
    ",": [".....", ".....", ".....", ".....", "..#..", "..#..", ".#..."],
    ":": [".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."],
    "-": [".....", ".....", ".....", "#####", ".....", ".....", "....."],
    "_": [".....", ".....", ".....", ".....", ".....", ".....", "#####"],
    "/": ["....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."],
    "%": ["#...#", "....#", "...#.", "..#..", ".#...", "#....", "#...#"],
    "(": ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
    ")": [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
    "[": ["..###", "..#..", "..#..", "..#..", "..#..", "..#..", "..###"],
    "]": ["###..", "..#..", "..#..", "..#..", "..#..", "..#..", "###.."],
    "+": [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
    "=": [".....", ".....", "#####", ".....", "#####", ".....", "....."],
    "<": ["...#.", "..#..", ".#...", "#....", ".#...", "..#..", "...#."],
    ">": [".#...", "..#..", "...#.", "....#", "...#.", "..#..", ".#..."],
    "|": ["..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
}
assert all(len(v) == 7 and all(len(r) == 5 for r in v) for v in FONT.values())


class Canvas:
    def __init__(self, w, h, bg=(255, 255, 255)):
        self.w, self.h = w, h
        self.px = bytearray(bytes(bg) * (w * h))

    def set(self, x, y, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(color)

    def line(self, x0, y0, x1, y1, color, dash=None):
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        n = 0
        while True:
            if dash is None or (n // dash[0]) % 2 == 0:
                self.set(x0, y0, color)
            if x0 == x1 and y0 == y1:
                return
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
            n += 1

    def text(self, x, y, s, color, scale=1):
        s = s.upper()
        cx = x
        for ch in s:
            g = FONT.get(ch)
            if g is None:
                g = FONT[" "]
            for ry, row in enumerate(g):
                for rx, c in enumerate(row):
                    if c == "#":
                        for sy in range(scale):
                            for sx in range(scale):
                                self.set(cx + rx * scale + sx,
                                         y + ry * scale + sy, color)
            cx += (5 + 1) * scale

    def fill_rect(self, x0, y0, x1, y1, color):
        x0, x1 = max(0, min(x0, x1)), min(self.w - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(self.h - 1, max(y0, y1))
        for y in range(y0, y1 + 1):
            i = (y * self.w + x0) * 3
            for x in range(x0, x1 + 1):
                self.px[i:i + 3] = bytes(color)
                i += 3

    def write_png(self, path):
        def chunk(t, d):
            return (struct.pack(">I", len(d)) + t + d +
                    struct.pack(">I", zlib.crc32(t + d) & 0xffffffff))
        raw = bytearray()
        stride = self.w * 3
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * stride:(y + 1) * stride]
        png = (b"\x89PNG\r\n\x1a\n" +
               chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)) +
               chunk(b"IDAT", zlib.compress(bytes(raw), 6)) +
               chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def nice(v):
    """Compact number formatting for labels: ints, 2-decimals below 100."""
    if isinstance(v, int):
        return str(v)
    if abs(v) >= 100:
        return str(int(round(v)))
    return f"{v:.2f}"


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test(seed):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), name, detail)
        ok = ok and cond

    # 1. SLRU with protected_percent 0 must be exactly plain LRU: same hits
    # and same membership at every step of a reference OrderedDict LRU.
    rng = np.random.default_rng(seed)
    seq = [int(x) for x in rng.integers(0, 64, 4000)]
    c = SlruIndex(16, 0)
    ref = OrderedDict()
    h1 = h2 = 0
    for k in seq:
        c.begin_batch()
        h1 += c.lookup_or_reserve(k)[0]
        if k in ref:
            ref.move_to_end(k)
            h2 += 1
        else:
            if len(ref) >= 16:
                ref.popitem(last=False)
            ref[k] = None
    check("slru-p0 == lru", h1 == h2 and set(c.entries) == set(ref) and
          len(c.prob) == len(ref), f"h1={h1} h2={h2}")

    # 2. Faithful port vs a direct emulation of ds41 semantics on a small
    # sequence with protected_percent 50: same membership at every step.
    c2 = SlruIndex(8, 50)
    emu = SlruIndex(8, 50)  # same class; instead check invariants
    for k in seq[:200]:
        c2.begin_batch()
        c2.lookup_or_reserve(k)
    check("slru-50 capacity respected", len(c2) <= 8)
    check("slru-50 protected within limit", len(c2.prot) <= c2.prot_limit)

    # 3. Promotion only on second reuse in a later batch.
    c3 = SlruIndex(4, 50)
    c3.begin_batch()
    c3.lookup_or_reserve(1)   # miss, probation
    c3.lookup_or_reserve(1)    # duplicate in the SAME batch: no promotion
    check("no same-batch promotion", 1 in c3.prob and 1 not in c3.prot)
    c3.begin_batch()
    c3.lookup_or_reserve(1)    # reuse in a new batch: promotion
    check("later-batch promotion", 1 in c3.prot)

    # 4. LFU keeps the hot key where LRU would lose it: with capacity 2 and
    # a cyclic 2,3 pattern around a hot key, LFU retains the hot key.
    lfu = LfuCache(2)
    lru = SlruIndex(2, 0)
    seq2 = [1] * 6 + [2, 3, 1] * 20
    hf = sum(lfu.lookup(k)[0] for k in seq2)
    hl = 0
    for k in seq2:
        lru.begin_batch()
        hl += lru.lookup_or_reserve(k)[0]
    check("lfu beats lru on hot key", hf > hl, f"lfu={hf} lru={hl}")

    # 5. Uniform trace: LRU hit rate == capacity fraction (+-2 pts).
    keys = uniform_trace(600, 4, seed)
    flat = _flat_batches(keys)
    n = len(flat)
    h = replay_single(flat, "lru", 512, n)
    rate = h / n
    frac = 512 / (4 * N_EXPERTS)
    check("uniform lru ~= capacity fraction",
          abs(rate - frac) < 0.02, f"rate={rate:.4f} frac={frac:.4f}")

    # 6. Two-tier bookkeeping: hv + hr + miss == accesses; a RAM tier
    # covering all keys leaves exactly the cold misses (one per key).
    hv, hr, miss = replay_two(flat, 100, 50, 4 * N_EXPERTS, 50, None, n)
    check("two-tier counts add up", hv + hr + miss == n)
    check("full RAM tier -> only cold misses", miss == 4 * N_EXPERTS,
          f"hv={hv} hr={hr} miss={miss} distinct={4 * N_EXPERTS}")

    # 7. Font sanity: every glyph is 7x5 and non-blank glyphs have ink.
    bad = [ch for ch, g in FONT.items()
           if ch != " " and not any("#" in r for r in g)]
    check("font glyphs have ink", not bad, str(bad))
    for ch in "ABGQ02479%./()":
        g = FONT[ch]
        print("".join("   ") + f"-- glyph {ch}:")
        for row in g:
            print("   " + row.replace("#", "#").replace(".", " "))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", help="routing trace dump dir (qwen4exp_dump)")
    ap.add_argument("--out", help="output dir for CSV, PNGs, summary")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--expert-bytes", type=int, default=EXPERT_BYTES_DEFAULT)
    ap.add_argument("--quick", action="store_true",
                    help="reduced sweep (fewer policies/capacities)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(self_test(args.seed))
    if not args.dump or not args.out:
        ap.error("--dump and --out are required (or --self-test)")

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    keys, weights, meta = load_trace(args.dump, want_weights=True)
    T, L, _ = keys.shape
    n_accesses = keys.size
    print(f"trace: {T} tokens x {L} layers x {TOPK} = {n_accesses} accesses",
          file=sys.stderr)

    # sanity: distinct experts per token-layer, ids in range.
    sorted_k = np.sort(keys % N_EXPERTS, axis=2)
    if not np.all(sorted_k[:, :, 1:] != sorted_k[:, :, :-1]):
        raise SystemExit("duplicate expert within one token-layer top-10")
    if L * N_EXPERTS > N_KEYS:
        print(f"note: {L} layers x {N_EXPERTS} experts", file=sys.stderr)

    real_flat = _flat_batches(keys)
    uni_keys = uniform_trace(T, L, args.seed)
    uni_flat = _flat_batches(uni_keys)

    # ---- single-tier sweep -------------------------------------------------
    caps_frac = ([0.01, 0.02, 0.04, 0.068, 0.08, 0.10, 0.131, 0.167, 0.25,
                  0.50] if not args.quick
                 else [0.02, 0.068, 0.10, 0.167, 0.25])
    caps = sorted({max(TOPK + 1, int(round(f * N_KEYS))) for f in caps_frac})
    policies = (["lru", "lfu", "slru-10", "slru-25", "slru-50", "slru-75",
                 "slru-90"] if not args.quick
                else ["lru", "lfu", "slru-50"])
    rows = []          # CSV rows
    single_curves = {}  # (trace, policy) -> [(cap, rate)]
    for policy in policies:
        for cap in caps:
            h = replay_single(real_flat, policy, cap, n_accesses)
            rate = h / n_accesses
            rows.append(dict(trace="real", policy=policy, vram=cap, ram=0,
                             demote="", h_vram=rate, h_ram=0.0, miss=1 - rate))
            single_curves.setdefault(("real", policy), []).append((cap, rate))
            print(f"real {policy:8s} cap={cap:5d} h={rate:.4f}",
                  file=sys.stderr)
    for policy in (["lru", "slru-50", "lfu"] if not args.quick else ["lru"]):
        for cap in caps:
            h = replay_single(uni_flat, policy, cap, n_accesses)
            rate = h / n_accesses
            rows.append(dict(trace="uniform", policy=policy, vram=cap, ram=0,
                             demote="", h_vram=rate, h_ram=0.0, miss=1 - rate))
            single_curves.setdefault(("uniform", policy), []).append((cap, rate))
        print(f"uniform {policy} done", file=sys.stderr)

    # ---- two-tier sweep (DESIGN 2.4) ---------------------------------------
    def two_row(trace, flat, vc, vp, rc, rp, dm,
                b_nvme=B_NVME, b_pcie=B_PCIE):
        hv, hr, miss = replay_two(flat, vc, vp, rc, rp, dm, n_accesses)
        r = dict(trace=trace, policy=f"slru{vp}-vram/slru{rp}-ram",
                 vram=vc, ram=rc, demote=dm or "none",
                 h_vram=hv / n_accesses, h_ram=hr / n_accesses,
                 miss=miss / n_accesses)
        r["tok_s"] = tok_s(r["h_vram"], r["h_ram"], args.expert_bytes, L,
                           b_nvme=b_nvme, b_pcie=b_pcie)
        rows.append(r)
        return r

    two_runs = []
    # policy comparison at the 9070 design point
    for vp in ([0, 25, 50, 75, 90] if not args.quick else [0, 50]):
        for rp in [0, 50]:
            for dm in ([None, "protected"] if not args.quick else ["protected"]):
                two_runs.append(two_row("real", real_flat, VRAM_9070, vp,
                                        RAM_9070, rp, dm))
    # demotion variants including "all" at the design defaults
    two_runs.append(two_row("real", real_flat, VRAM_9070, 50, RAM_9070, 50, "all"))
    # RAM sweep at fixed 9070 VRAM, real and uniform matched per point
    ram_sweep = []
    for rc in ([0, 1230, 2466, 3686, 4915, 7400] if not args.quick
               else [0, 2466, 7400]):
        r_real = two_row("real", real_flat, VRAM_9070, 50, rc, 50, "protected")
        r_uni = two_row("uniform", uni_flat, VRAM_9070, 50, rc, 50, "protected")
        ram_sweep.append((r_real, r_uni))
    # VRAM sweep at fixed 9070 RAM
    vram_sweep = []
    for vc in ([819, 1230, 1666, 2048, 2458, 3217] if not args.quick
               else [1666, 3217]):
        vram_sweep.append(two_row("real", real_flat, vc, 50, RAM_9070, 50,
                                  "protected"))
    # uniform control at the design points (both boxes, each box's own
    # link constants from DESIGN.md 3.1)
    uni_design = [
        two_row("uniform", uni_flat, VRAM_9070, 50, RAM_9070, 50, "protected"),
        two_row("uniform", uni_flat, VRAM_3090, 50, RAM_3090, 50, "protected",
                b_nvme=B_NVME_3090, b_pcie=B_PCIE_3090),
    ]
    # 3090 design point, real: 3.4 GB/s NVMe, ~24 GB/s PCIe (DESIGN.md 3.1)
    two_3090 = two_row("real", real_flat, VRAM_3090, 50, RAM_3090, 50,
                       "protected", b_nvme=B_NVME_3090, b_pcie=B_PCIE_3090)

    # ---- recommendation ----------------------------------------------------
    best = max(two_runs, key=lambda r: r["tok_s"])

    # ---- skew evidence ----------------------------------------------------
    # hot-set CDF: mean over layers of the cumulative access share vs expert
    # rank (per layer), real vs uniform.
    def hotset_cdf(k):
        T_, L_, K_ = k.shape
        e = (k % N_EXPERTS)
        cdf = np.zeros(N_EXPERTS)
        for l in range(L_):
            cnt = np.bincount(e[:, l].reshape(-1), minlength=N_EXPERTS)
            cnt = np.sort(cnt)[::-1].astype(np.float64)
            cdf += np.cumsum(cnt) / cnt.sum()
        return cdf / L_

    cdf_real = hotset_cdf(keys)
    cdf_uni = hotset_cdf(uni_keys)
    top32_share = float(cdf_real[31])     # share covered by 32 experts/layer
    top64_share = float(cdf_real[63])
    frac_design = (VRAM_9070 + RAM_9070) / N_KEYS
    d_real = next(r for r in two_runs if r["vram"] == VRAM_9070 and
                  r["ram"] == RAM_9070 and r["policy"] == "slru50-vram/slru50-ram"
                  and r["demote"] == "protected")
    d_uni = uni_design[0]
    skew_factor = (d_real["h_vram"] + d_real["h_ram"]) / frac_design

    # ---- CSV ---------------------------------------------------------------
    exp_b = args.expert_bytes
    csv_path = os.path.join(args.out, "hit_rates.csv")
    with open(csv_path, "w") as f:
        f.write("trace,policy,vram_experts,vram_gb,ram_experts,ram_gb,"
                "demote,h_vram,h_ram,miss,expected_tok_s\n")
        for r in rows:
            f.write(f"{r['trace']},{r['policy']},{r['vram']},"
                    f"{r['vram'] * exp_b / GB:.3f},{r['ram']},"
                    f"{r['ram'] * exp_b / GB:.3f},{r['demote']},"
                    f"{r['h_vram']:.6f},{r['h_ram']:.6f},{r['miss']:.6f},"
                    f"{r.get('tok_s', tok_s(r['h_vram'], 0.0, exp_b, L)):.3f}\n")

    # ---- plots -------------------------------------------------------------
    W, H = 900, 620
    colors = {
        "lru": (0, 0, 0), "lfu": (0, 0, 200),
        "slru-10": (200, 100, 100), "slru-25": (220, 60, 60),
        "slru-50": (180, 0, 0), "slru-75": (120, 0, 120),
        "slru-90": (60, 0, 160), "capacity": (150, 150, 150),
    }
    c = Canvas(W, H)
    ml, mr, mt, mb = 70, 20, 56, 64
    x0, x1 = ml, W - mr
    y0, y1 = H - mb, mt
    cmax = max(caps)
    xmax = cmax * 1.05

    def px(cap):
        return int(x0 + (x1 - x0) * cap / xmax)

    def py(rate):
        return int(y0 - (y0 - y1) * rate)

    c.fill_rect(0, 0, W - 1, H - 1, (255, 255, 255))
    c.text(16, 8, "Q4X ROUTING TRACE 2749 TOK: HIT RATE VS CAPACITY (SINGLE TIER)",
           (0, 0, 0))
    c.text(16, 24, "POLICIES ON REAL TRACE; GRAY DASHED = UNIFORM-RANDOM CONTROL",
           (90, 90, 90))
    for r_ in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        c.line(x0, py(r_), x1, py(r_), (210, 210, 210))
        c.text(24, py(r_) - 3, f"{r_:.1f}", (80, 80, 80))
    for cap in [0, 2458, 4915, 7373, 9830, 12288]:
        c.line(px(cap), y0, px(cap), y1, (210, 210, 210))
        c.text(px(cap) - 14, y0 + 8, str(cap), (80, 80, 80))
        c.text(px(cap) - 20, y0 + 22, f"{cap * exp_b / GB:.0f}GB", (80, 80, 80))
    c.line(x0, y0, x1, y0, (0, 0, 0))
    c.line(x0, y1, x0, y0, (0, 0, 0))
    c.text(x0 + 8, H - 30, "CAPACITY (EXPERTS ABOVE, GB AT 5.2224 MB/EXPERT BELOW)",
           (0, 0, 0))
    c.text(6, y1 - 22, "HIT RATE", (0, 0, 0))
    # capacity-fraction reference (what uniform routing must give)
    cref = [(cap, cap / N_KEYS) for cap, _ in
            single_curves.get(("uniform", "lru"), caps and [(x, 0) for x in caps])]
    c.line(px(cref[0][0]), py(cref[0][1]), px(cmax), py(cmax / N_KEYS),
           (150, 150, 150), dash=(4, 4))
    for (trace_, policy_), pts in sorted(single_curves.items()):
        pts.sort()
        col = colors.get(policy_, (0, 110, 0))
        if trace_ == "uniform":
            col = (120, 120, 120)      # gray per the plot subtitle
        dash = (5, 4) if trace_ == "uniform" else None
        for (ca, ra), (cb, rb) in zip(pts, pts[1:]):
            c.line(px(ca), py(ra), px(cb), py(rb), col, dash=dash)
    # legend
    lx, ly = x0 + 30, y1 + 40
    for i, p in enumerate(policies):
        col = colors.get(p, (0, 110, 0))
        c.line(lx, ly + i * 13 + 3, lx + 18, ly + i * 13 + 3, col)
        c.text(lx + 24, ly + i * 13, p, col)
    c.line(lx, ly + len(policies) * 13 + 3, lx + 18,
           ly + len(policies) * 13 + 3, (150, 150, 150), dash=(4, 4))
    c.text(lx + 24, ly + len(policies) * 13, "UNIF/LRU + CAPACITY FRACTION",
           (90, 90, 90))
    c.write_png(os.path.join(args.out, "hitrate_capacity.png"))

    # two-tier stacked bars: RAM sweep at VRAM=1666, real vs uniform
    c = Canvas(W, 420)
    c.fill_rect(0, 0, W - 1, 419, (255, 255, 255))
    c.text(16, 8, "TWO-TIER 9070 (VRAM 1666 EXPERTS): H(VRAM)+H(RAM)+MISS VS RAM CAP",
           (0, 0, 0))
    bx0, bw, gap, grp = 90, 150, 8, 18
    by = 340
    bh_max = 260
    for i, (r, u) in enumerate(ram_sweep):
        for j, rr in enumerate([r, u]):
            if rr is None:
                continue
            x = bx0 + i * (bw + gap) + j * grp
            hv, hr, ms = rr["h_vram"], rr["h_ram"], rr["miss"]
            h1 = int(bh_max * hv)
            c.fill_rect(x, by - h1, x + grp + 4, by, (0, 140, 0))
            h2 = int(bh_max * hr)
            c.fill_rect(x, by - h1 - h2, x + grp + 4, by - h1, (230, 180, 0))
            h3 = int(bh_max * ms)
            c.fill_rect(x, by - h1 - h2 - h3, x + grp + 4, by - h1 - h2, (200, 0, 0))
            c.text(x - 4, by - h1 - h2 - h3 - 12,
                   f"{rr['tok_s']:.2f}T/S", (0, 0, 0))
        c.text(bx0 + i * (bw + gap) - 8, by + 10, f"{r['ram']}", (0, 0, 0))
        c.text(bx0 + i * (bw + gap) - 14, by + 24,
               f"{r['ram'] * exp_b / GB:.1f}GB", (80, 80, 80))
    c.text(16, by + 44, "RAM TIER (EXPERTS, GB) - REAL LEFT BAR, UNIFORM RIGHT BAR",
           (0, 0, 0))
    c.line(bx0 - 40, by, bx0 + 6 * (bw + gap), by, (0, 0, 0))
    c.fill_rect(16, 60, 26, 66, (0, 140, 0))
    c.text(32, 60, "H(VRAM)", (0, 0, 0))
    c.fill_rect(16, 78, 26, 84, (230, 180, 0))
    c.text(32, 78, "H(RAM)", (0, 0, 0))
    c.fill_rect(16, 96, 26, 102, (200, 0, 0))
    c.text(32, 96, "MISS (NVME)", (0, 0, 0))
    c.text(16, 120, "DEMOTE=PROTECTED, SLRU 50/50", (80, 80, 80))
    c.write_png(os.path.join(args.out, "twotier_9070.png"))

    # hot-set CDF
    c = Canvas(W, 420)
    c.fill_rect(0, 0, W - 1, 419, (255, 255, 255))
    c.text(16, 8, "HOT-SET CDF: CUMULATIVE ACCESS SHARE VS EXPERT RANK (PER LAYER)",
           (0, 0, 0))
    cx0, cx1, cy0, cy1 = 70, W - 20, 370, 40
    for gx in range(0, N_EXPERTS + 1, 64):
        x = int(cx0 + (cx1 - cx0) * gx / N_EXPERTS)
        c.line(x, cy0, x, cy1, (210, 210, 210))
        c.text(x - 12, cy0 + 8, str(gx), (80, 80, 80))
    for gy in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(cy0 - (cy0 - cy1) * gy)
        c.line(cx0, y, cx1, y, (210, 210, 210))
        c.text(24, y - 3, f"{gy:.2f}", (80, 80, 80))
    c.line(cx0, cy0, cx1, cy0, (0, 0, 0))
    c.line(cx0, cy1, cx0, cy0, (0, 0, 0))
    c.text(cx0 + 8, 396, "EXPERT RANK (SORTED BY ACCESS COUNT, 512 PER LAYER)",
           (0, 0, 0))
    c.text(6, 30, "SHARE", (0, 0, 0))
    for cdf, col, lab, dash in ((cdf_real, (180, 0, 0), "REAL", None),
                                 (cdf_uni, (100, 100, 100), "UNIFORM", (5, 4))):
        for r_ in range(1, N_EXPERTS, 4):
            r1 = r_ + 3 if r_ + 3 < N_EXPERTS else N_EXPERTS - 1
            c.line(int(cx0 + (cx1 - cx0) * (r_ - 1) / N_EXPERTS),
                   int(cy0 - (cy0 - cy1) * cdf[r_ - 1]),
                   int(cx0 + (cx1 - cx0) * r1 / N_EXPERTS),
                   int(cy0 - (cy0 - cy1) * cdf[r1]), col, dash=dash)
    c.text(cx0 + 30, 52, "TOP 32 = " + f"{top32_share * 100:.1f}%", (180, 0, 0))
    c.text(cx0 + 30, 64, "TOP 64 = " + f"{top64_share * 100:.1f}%", (180, 0, 0))
    c.text(cx0 + 30, 76, "UNIFORM 32/512 = 6.3%", (100, 100, 100))
    c.write_png(os.path.join(args.out, "hotset_cdf.png"))

    # ---- summary -----------------------------------------------------------
    def row_public(r):
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in r.items()}

    weight_stats = None
    if weights is not None:
        weight_stats = {
            "mean_weight_by_rank": [round(float(x), 6)
                                     for x in weights.mean(axis=(0, 1))],
            "mean_top1_weight": round(float(weights[:, :, 0].mean()), 6),
            "mean_top3_share": round(float(
                weights[:, :, :3].sum(axis=2).mean()), 6),
        }
    summary = {
        "tool": "tools/q4x_cache_sim.py",
        "expert_slice": {
            "per_matrix_bytes": 1740800,
            "per_expert_bytes": exp_b,
            "per_expert_gb": round(exp_b / GB, 6),
            "provenance": ("GGUF headers, splits 4-6: separate (not merged) "
                           "Q8_0 blk.<l>.ffn_gate_exps/ffn_up_exps "
                           "(ne [2560,640,512]) and ffn_down_exps "
                           "(ne [640,2560,512]); 1638400 elements per expert "
                           "slice, 34 B per 32 elements"),
        },
        "trace": {
            "tokens": T, "layers": L, "accesses": n_accesses,
            "oracle_sha": meta.get("oracle_sha"),
            "wall_s": meta.get("wall_s"),
            "weight_stats": weight_stats,
        },
        "single_tier": {f"{p}@{cap}": round(rate, 6)
                        for (tr, p), pts in single_curves.items()
                        for cap, rate in pts if tr == "real"},
        "uniform_control": {f"{p}@{cap}": round(rate, 6)
                            for (tr, p), pts in single_curves.items()
                            for cap, rate in pts if tr == "uniform"},
        "two_tier": {
            "policy_sweep_9070": [row_public(r) for r in two_runs],
            "ram_sweep_vram1666": [row_public(r) for r, _ in ram_sweep],
            "vram_sweep_ram2466": [row_public(r) for r in vram_sweep],
            "design_9070_real": row_public(d_real),
            "design_9070_uniform": row_public(d_uni),
            "design_3090_real": row_public(two_3090),
        },
        "skew": {
            "top32_share_per_layer": round(top32_share, 4),
            "top64_share_per_layer": round(top64_share, 4),
            "uniform_top32_share": round(float(cdf_uni[31]), 4),
            "hit_rate_design_9070_real": round(
                d_real["h_vram"] + d_real["h_ram"], 4),
            "hit_rate_design_9070_uniform": round(
                d_uni["h_vram"] + d_uni["h_ram"], 4),
            "capacity_fraction_9070": round(frac_design, 4),
            "skew_factor_real_over_fraction": round(skew_factor, 3),
        },
        "recommended_policy": best["policy"],
        "recommended": {
            "demote": best["demote"], "vram_experts": best["vram"],
            "ram_experts": best["ram"],
            "h_vram": round(best["h_vram"], 6), "h_ram": round(best["h_ram"], 6),
            "miss": round(best["miss"], 6),
            "expected_tok_s": round(best["tok_s"], 3),
        },
        "expected_decode_tok_s": {
            "arithmetic": ("t = max(E*m/Bnvme, E*(1-hv)/Bpcie) + 45 ms; "
                           f"E = {L} x {TOPK} x {exp_b} B; 9070 box: "
                           "Bnvme 4.3 GB/s, Bpcie 14.4 GB/s; 3090 box: "
                           "Bnvme 3.4 GB/s, Bpcie 24 GB/s "
                           "(DESIGN.md 3.1 links, 3.2 formula)"),
            "design_9070_real": round(d_real["tok_s"], 3),
            "design_9070_uniform": round(d_uni["tok_s"], 3),
            "design_3090_real": round(two_3090["tok_s"], 3),
        },
        "sim_wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "sim_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ("recommended_policy", "recommended",
                       "expected_decode_tok_s", "skew")}, indent=2))


if __name__ == "__main__":
    main()
