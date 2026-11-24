#!/usr/bin/env python3
"""Compare two qwen4exp activation dumps (tolerance table: DESIGN-v2b section 7.2, the
corrected DESIGN.md 5.3 table; docs/QWEN4EXP.md "Parity tolerances").

    qwen4exp_compare.py REF_DIR TEST_DIR [--act-q8] [--free [--self-drift JSON]]
                        [--allow-missing] [--rechunk] [--json OUT]

REF_DIR is the reference (normally the llama.cpp oracle dump), TEST_DIR the candidate.
Both use the qwen4exp-dump-v1 layout written by tools/qwen4exp_oracle/dump.cpp:
manifest.json plus one raw little-endian f32 file per tensor key.

Per tensor it reports rel-L2 (||t-r|| / ||r||), cosine, max-abs and max|ref|, checks the
tolerance of the tensor's op class and names the first failing tensor in the reference's
graph order. Exit status: 0 all pass, 1 any failure, 2 usage/IO error.

`--act-q8` is the gate column (TEST ran with Q4X_ACT_Q8=1, the parity mode); the default
column is diagnostic. `--free` marks a free-running TEST (no Q4X_FORCE): only the router,
`l_last` and logits rows apply (per-op rows need forced inputs and are reported, not
checked); with --act-q8 a router mismatch is allowed only where p10 - p11 < 1e-3, and the
last layer's `l_last` and the logits must stay within 1.25x the oracle's own rel-L2 drift of
the same tensor (from --self-drift, a --json report of this tool on two oracle runs, e.g.
-ub 512 vs -ub 1; without it, the S1 values measured in T2.2: l_last-47 8.080e-2, logits
6.058e-2); earlier l_last layers are reported only. Non-finite values always fail.

Special cases:
- indexer_k holds every pool slot of the indexer cache (64 at n_ctx 4096) and indexer_score
  every pool column; only the filled pools (floor(n_end / kpool) after a chunk) and, per
  query row at position r, the visible pools (floor((r + 1) / kpool)) are compared. Tokens per
  chunk come from result_output, else from the indexer_score rows of the same dump.
- QSA selection: for every indexer_score row with more visible pools than the indexer's
  top_k / kpool (512, positions >= 2051), the top-512 pool sets of REF and TEST are compared
  (ties rank the lower pool first). A differing set is a near tie, and passes, only when
  every pool that switched sides has a REF score within 1e-5 x the row's max|ref| (the
  elementwise tolerance) of REF's 512th..513th score boundary; in the default column and
  with --free the selection is reported only.
- Equal infinities at the same index (masked scores) count as equal, not as non-finite.
- Router top-10 sets (ffn_moe_topk / ffn_moe_argsort): default column, a (token, layer)
  mismatch is allowed only where the reference's p10 - p11 < 1e-3 (p from ffn_moe_probs of
  REF, else of TEST), and at least 99 % of all (token, layer) sets must match; with --act-q8
  every set must match (forced inputs).

Standard library only (the system python has no numpy).
"""

import argparse
import json
import math
import os
import sys
from array import array

# Op class per tensor name; see the tolerance table in DESIGN.md 5.3. A class names the
# last op that produced the tensor, assuming its inputs come from the reference.
ELEMENTWISE = "elementwise"   # norms, gates, softmax, rope, conv, dequant rows, f32 attention
GEMV = "gemv"                 # output of (or directly downstream of) a Q8_0 GEMV
GDN = "gdn"                   # gated DeltaNet o, one step
ROUTER = "router"             # top-k expert ids
L_LAST = "l_last"
LOGITS = "logits"
INFO = "info"                 # not in the table: reported, never fails

NAME_CLASS = {
    "ple_embd": ELEMENTWISE, "hc_init": ELEMENTWISE, "hc_norm": ELEMENTWISE,
    "hc_inject": GEMV, "hc_mixed": GEMV, "result_norm": GEMV,   # hc mix contains the down/up GEMVs
    "linear_attn_qkv_mixed": GEMV, "z": GEMV,
    # raw projections, dumped only with the extra oracle filter (beta|alpha|Qcur_full|indexer_k_raw)
    "beta": GEMV, "alpha": GEMV, "Qcur_full": GEMV, "indexer_k_raw": GEMV,   # the last is a BF16 GEMV
    "beta_sigmoid": ELEMENTWISE, "gate": ELEMENTWISE, "conv_output_silu": ELEMENTWISE,
    "q_conv_predelta": ELEMENTWISE, "k_conv_predelta": ELEMENTWISE,
    "final_output": ELEMENTWISE, "linear_attn_out": GEMV,
    "Qcur": ELEMENTWISE, "Kcur": ELEMENTWISE, "Vcur": GEMV,
    "indexer_q": ELEMENTWISE, "indexer_k": ELEMENTWISE, "indexer_score": ELEMENTWISE,
    "attn_pregate": ELEMENTWISE, "attn_gated": ELEMENTWISE,
    "ple_gate": ELEMENTWISE, "ple_gated_value": GEMV, "ple_conv_out": ELEMENTWISE,
    "ffn_moe_probs": ELEMENTWISE,
    "ffn_moe_argsort": ROUTER, "ffn_moe_topk": ROUTER,
    "ffn_moe_weights_norm": ELEMENTWISE, "ffn_moe_out": GEMV,
    "ffn_shexp_gated": GEMV, "ffn_out": GEMV, "hc_combine": ELEMENTWISE,
    "l_last": L_LAST, "result_output": LOGITS,
}

N_LAYER = 48
N_EXPERT_USED = 10
KPOOL = 4                 # qwen4exp attention.compress_ratios (llama.cpp enforces one kpool)
ROUTER_TIE_GAP = 1e-3     # DESIGN 5.3: a top-10 mismatch is allowed only where p10 - p11 < 1e-3
ROUTER_MIN_MATCH = 0.99
QSA_TOP_POOLS = 512       # attention.indexer.top_k (2048) / KPOOL
FREE_DRIFT_FACTOR = 1.25  # DESIGN-v2b 7.2: free-running l_last / logits <= 1.25x the oracle's own drift
# The oracle's own drift (-ub 512 vs -ub 1, S1, T2.2) used when no --self-drift report is given.
S1_SELF_DRIFT = {"l_last-47": 8.080e-2, "result_output": 6.058e-2}

# Per-file parity profiles (docs/QWEN4EXP.md "Parity tolerances", ruling of 2026-11-23). The 7.2
# constants were measured on the Q8_0 file. On another file, parity passes when our deviations stay
# within llama.cpp CPU's own disagreement on that file, measured the way Phase 2 did it: S1, -ub 512
# vs -ub 1, through oracle-run.sh (this tool with --act-q8 --free --rechunk on the two dumps, and
# qwen4exp_parity.py's oracle_self / self_floor). Keyed by a substring of the GGUF file name in the
# reference dump's manifest ("model"); --profile picks one by name.
PROFILES = {
    "q8_0": {
        "file": "Qwen3.8-Flash-Next-Q8_0-*.gguf (unsloth, abliterated-v2)",
        "match": "-Q8_0-",
        "gemv_forced_rel_l2": 1e-4,              # single Q8 rounding flips, measured <= 6.3e-5
        "router_free": {"max_outside_escape": 0, "min_set_match": 0.0},
        "self_drift": S1_SELF_DRIFT,
        # S-set floor (fxw2, docs/benchmarks/parity/2026-11-24-fxw2/floors-q8.json): the largest oracle
        # (-ub 512) top-2 margin where the oracle disagrees with itself on S1-S5, -ub 1 or Vulkan:
        # S1 Vulkan, step 4 (0.6850844; -ub 1 alone: S3 step 15, 0.6100902). The oracle flips a
        # prompt position against itself (S3 position 5 at -ub 1, margin 0.12203), so prompt flips
        # are allowed within the floor, as on IQ2_XS.
        "sset_floor": 0.6850844,
        "sset_floor_inclusive": True,            # "within" the oracle's own disagreement
        "sset_prompt_flips": True,
        "measured": "T2.2 / P1 (docs/benchmarks/parity/2026-11-22); S-set floor fxw2 2026-11-24 from P1's dumps",
    },
    "iq2_xs": {
        "file": "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-*.gguf (ISTA)",
        "match": "IQ2_XS",
        # The oracle's largest GEMV-class rel-L2 against itself at layer 1, the first layer whose
        # inputs differ between its -ub 512 and -ub 1 runs (input l_last-0 rel-L2 3.588e-7):
        # ffn_shexp_gated-1 5.457e-3. A forced GEMV sees our ~1e-7 input rounding at most.
        "gemv_forced_rel_l2": 5.457e-3,
        # Free-running router: no more (token, layer) misses outside the 1e-3 escape than the
        # oracle's own 3 (gaps 1.199e-3 / 1.320e-3 / 1.602e-3), and a set match no lower than its 293/384.
        "router_free": {"max_outside_escape": 3, "min_set_match": 293 / 384},
        "self_drift": {"l_last-47": 5.134e-2, "result_output": 4.406e-2},
        # S-set floor (fxw2, docs/benchmarks/parity/2026-11-24-fxw2/floors-iq2.json): the largest oracle
        # (-ub 512) top-2 margin where the oracle disagrees with itself on S1-S5, -ub 1 or Vulkan:
        # S1 Vulkan, step 7 (0.2769775). -ub 1 alone: S1 prompt position 0 (0.14778, fx2's floor) and
        # step 6 (0.04572). Prompt flips by the oracle against itself: S1 pos 0 (0.14778, both),
        # S5 pos 0 (0.091, both), S3 pos 2 (0.04021, Vulkan).
        "sset_floor": 0.2769775,
        "sset_floor_inclusive": True,            # "within" the oracle's own disagreement
        "sset_prompt_flips": True,
        "measured": "S1: Q2's oracle dumps s1-iq2xs-oracle-cpu-g32x (-ub 512) and s1-iq2xs-oracle-cpu-ub1 (-ub 1), "
                    "oracle-run.sh --device none -t 6 (fx2 2026-11-23); S-set floor: fxw2 2026-11-24 over S1-S5, "
                    "-ub 1 and Vulkan (Q5's and fxw2's dumps)",
    },
}


def profile_for(ref_dir, name="auto"):
    """The parity profile by name, or by the reference dump's model file (default: q8_0)."""
    if name != "auto":
        return name, PROFILES[name]
    try:
        with open(os.path.join(ref_dir, "manifest.json")) as f:
            model = os.path.basename(json.load(f).get("model", ""))
    except (OSError, ValueError):
        model = ""
    for k, p in PROFILES.items():
        if p["match"] in model:
            return k, p
    return "q8_0", PROFILES["q8_0"]


def is_full_attn_layer(il):
    return il >= 0 and (il + 1) % 4 == 0


def op_class(entry):
    name, il, occ = entry["name"], entry["layer"], entry.get("occurrence", 0)
    if name == "attn_output":
        # GDN o in linear layers, the Wo projection in full attention layers
        return GEMV if is_full_attn_layer(il) else GDN
    if name == "Kcur" and occ == 0:
        return GEMV          # first "Kcur" is the raw Wk projection; the repeat is normed+roped
    return NAME_CLASS.get(name, INFO)


def tolerance(cls, il, act_q8, free=False, key="", self_drift=None, profile=None):
    """Returns a dict of bounds; keys present are checked (DESIGN-v2b 7.2, per-file profile)."""
    profile = profile or PROFILES["q8_0"]
    if free:
        # Free-running: per-op rows need forced inputs; only the router, l_last and logits
        # rows apply, and only in the parity mode.
        if not act_q8:
            return {}
        if cls == ROUTER:
            return {"mismatch_only_where_gap_lt": ROUTER_TIE_GAP}
        if cls == LOGITS or (cls == L_LAST and il == N_LAYER - 1):
            # the last layer's l_last and the logits; earlier l_last layers are reported only
            # (their oracle self-drift falls to f32 noise, 7e-8 at layer 1)
            drift = (self_drift if self_drift is not None else profile["self_drift"]).get(key)
            return {} if drift is None else {"rel_l2": FREE_DRIFT_FACTOR * drift}
        return {}
    if cls == ELEMENTWISE:
        return {"max_abs_rel_to_max_ref": 1e-5}
    if cls == GEMV:
        # parity mode: covers single Q8 activation rounding flips (measured <= 6.3e-5);
        # default: the oracle's own Q8_0 activation quantization reaches 3.04e-2 on S1
        return {"rel_l2": profile["gemv_forced_rel_l2"]} if act_q8 else {"rel_l2": 5e-2, "cos": 0.999}
    if cls == GDN:
        return {"rel_l2": 1e-5}
    if cls == ROUTER:
        return {"set_match_frac": 1.0} if act_q8 else {"mismatch_only_where_gap_lt": ROUTER_TIE_GAP}
    if cls == L_LAST:
        if act_q8:
            return {"rel_l2": 1e-3, "cos": 0.999}
        frac = min(max(il, 0), N_LAYER - 1) / (N_LAYER - 1)
        return {"rel_l2": 1e-2 + frac * (5e-2 - 1e-2), "cos": 0.999}
    if cls == LOGITS:
        return {"argmax_equal": True, "rel_l2": 5e-3 if act_q8 else 5e-2}
    return {}


def load_manifest(d):
    path = os.path.join(d, "manifest.json")
    with open(path) as f:
        m = json.load(f)
    return m, {t["key"]: t for t in m["tensors"]}


def load_f32(d, entry):
    a = array("f")
    path = os.path.join(d, entry["file"])
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4:
        raise ValueError(f"{path}: size {len(raw)} not a multiple of 4")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return raw, a


def chunk_shapes(entry):
    return [tuple(c["ne"]) for c in entry.get("chunks", [])] or [tuple(entry["shape"])]


def rows(a, entry):
    """Yield the ne0-long rows of all chunks."""
    off = 0
    for ne in chunk_shapes(entry):
        n_rows = ne[1] * ne[2] * ne[3]
        for _ in range(n_rows):
            yield a[off:off + ne[0]]
            off += ne[0]


def chunk_tokens(ents):
    """Tokens per dumped chunk, from result_output (one logits row per token), else from any
    indexer_score (one row of pool scores per token), for dumps filtered to a few layers."""
    e = ents.get("result_output")
    if e is None:
        e = next((v for k, v in sorted(ents.items()) if v["name"] == "indexer_score"), None)
    if e is None:
        return None
    return [ne[1] * ne[2] * ne[3] for ne in chunk_shapes(e)]


def score_tokens(entry):
    """indexer_score chunks are [n_pool, n_tok]: tokens per chunk from the tensor itself (the
    engine closes a chunk whenever the pool columns grow, so its chunks need not match others)."""
    return [ne[1] * ne[2] * ne[3] for ne in chunk_shapes(entry)]


def score_rows(a, entry):
    """indexer_score: (position, visible scores) per query row."""
    out, off, start = [], 0, 0
    for ne, nt in zip(chunk_shapes(entry), score_tokens(entry)):
        for i in range(ne[1] * ne[2] * ne[3]):
            pos = start + i
            vis = min((pos + 1) // KPOOL, ne[0])
            out.append((pos, a[off + i * ne[0]:off + i * ne[0] + vis]))
        off += ne[0] * ne[1] * ne[2] * ne[3]
        start += nt
    return out


def top_pools(scores, k):
    """The pool indices of the top k scores; ties rank the lower (older) pool first."""
    return sorted(range(len(scores)), key=lambda j: (-scores[j], j))[:k]


def qsa_check(ctx, re, r, te, t, res, fails):
    """Top-512 pool sets of every row past the dense threshold, REF vs TEST."""
    rr = score_rows(r, re)
    tr = score_rows(t, te)
    if len(rr) != len(tr):
        res["qsa"] = {"error": "rows not aligned"}
        fails.append("QSA rows not aligned")
        return
    rows = same = 0
    mism = []
    for (pos, a), (_, b) in zip(rr, tr):
        if len(a) <= QSA_TOP_POOLS:
            continue
        rows += 1
        ra = top_pools(a, QSA_TOP_POOLS + 1)
        sa, sb = set(ra[:QSA_TOP_POOLS]), set(top_pools(b, QSA_TOP_POOLS))
        if sa == sb:
            same += 1
            continue
        # REF's selection boundary: its 512th and 513th scores. A pool that switched sides is a
        # near tie when its REF score lies within the elementwise tolerance of that boundary.
        s512, s513 = a[ra[QSA_TOP_POOLS - 1]], a[ra[QSA_TOP_POOLS]]
        tol = 1e-5 * max(abs(x) for x in a)
        switched = (sa - sb) | (sb - sa)
        dist = max(max(s513 - a[j], a[j] - s512, 0.0) for j in switched)
        mism.append({"pos": pos, "gap_512_513": s512 - s513, "max_dist_from_boundary": dist, "tol": tol,
                     "ref_only": sorted(sa - sb), "test_only": sorted(sb - sa)})
    hard = [m for m in mism if m["max_dist_from_boundary"] > m["tol"]]
    res["qsa"] = {"rows": rows, "same": same, "first_pos": rr[0][0] if rr else None,
                  "mismatches": mism, "outside_near_tie": len(hard)}
    if ctx.act_q8 and not ctx.free and hard:
        fails.append(f"QSA top-{QSA_TOP_POOLS} pools differ outside the near-tie escape at positions "
                     f"{[m['pos'] for m in hard[:4]]}")


def filled_view(name, a, entry, toks):
    """indexer_k / indexer_score: the values that carry meaning, flattened; else a itself."""
    if name == "indexer_score":
        toks = score_tokens(entry)
    if name not in ("indexer_k", "indexer_score") or toks is None:
        return a
    shapes = chunk_shapes(entry)
    if len(shapes) != len(toks):
        return a
    out = array("f")
    off, n_end = 0, 0
    for ne, nt in zip(shapes, toks):
        start = n_end
        n_end += nt
        size = ne[0] * ne[1] * ne[2] * ne[3]
        if name == "indexer_k":              # [head_dim, 1, n_pool]: pools filled after the chunk
            filled = min(n_end // KPOOL, ne[2])
            out.extend(a[off:off + filled * ne[0] * ne[1]])
        else:                                # [n_pool, n_tok]: row r sees floor((r+1)/kpool) pools
            for i in range(ne[1] * ne[2] * ne[3]):
                vis = min((start + i + 1) // KPOOL, ne[0])
                out.extend(a[off + i * ne[0]:off + i * ne[0] + vis])
        off += size
    return out


def metrics(r, t):
    dd = rr = tt = rt = 0.0
    max_abs = max_ref = 0.0
    nan = False
    for x, y in zip(r, t):
        if x != x or y != y or math.isinf(x) or math.isinf(y):
            if not (math.isinf(x) and x == y):   # equal infinities (masked slots) agree
                nan = True
            continue
        d = y - x
        dd += d * d
        rr += x * x
        tt += y * y
        rt += x * y
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
        ax = abs(x)
        if ax > max_ref:
            max_ref = ax
    rel_l2 = math.sqrt(dd / rr) if rr > 0 else (0.0 if dd == 0 else math.inf)
    if rr > 0 and tt > 0:
        cos = rt / (math.sqrt(rr) * math.sqrt(tt))
    else:
        cos = 1.0 if dd == 0 else 0.0
    return {"rel_l2": rel_l2, "cos": cos, "max_abs": max_abs, "max_ref": max_ref, "nonfinite": nan}


class Ctx:
    def __init__(self, ref_dir, test_dir, rents, tents, act_q8, rechunk=False, free=False, self_drift=None,
                 profile=None):
        self.ref_dir, self.test_dir = ref_dir, test_dir
        self.rents, self.tents = rents, tents
        self.act_q8 = act_q8
        self.rechunk = rechunk
        self.free = free
        self.self_drift = self_drift
        self.profile = profile or PROFILES["q8_0"]
        self.ref_toks = chunk_tokens(rents)
        self.test_toks = chunk_tokens(tents)
        self.router_rows = 0
        self.router_same = 0
        self.router_bad = []      # (key, row, gap) of mismatches not covered by the escape
        self._probs = {}

    def probs(self, il):
        """Per-token router probabilities of layer il (REF preferred), or None."""
        if il in self._probs:
            return self._probs[il]
        key = f"ffn_moe_probs-{il}"
        src = None
        for d, ents in ((self.ref_dir, self.rents), (self.test_dir, self.tents)):
            if key in ents:
                _, a = load_f32(d, ents[key])
                src = (d == self.ref_dir, [list(x) for x in rows(a, ents[key])])
                break
        self._probs[il] = src
        return src


def router_check(ctx, re, r, te, t, res, fails):
    k = N_EXPERT_USED
    rr, tr = list(rows(r, re)), list(rows(t, te))
    probs = ctx.probs(re["layer"])
    same, mism = 0, []
    for i, (a, b) in enumerate(zip(rr, tr)):
        if set(a[:k]) == set(b[:k]):
            same += 1
            continue
        gap = None
        if probs is not None and i < len(probs[1]):
            p = sorted(probs[1][i], reverse=True)
            gap = p[k - 1] - p[k]
        mism.append({"row": i, "gap_p10_p11": gap, "ref_only": sorted(set(a[:k]) - set(b[:k])),
                     "test_only": sorted(set(b[:k]) - set(a[:k]))})
    frac = same / len(rr) if rr else 1.0
    res["set_match_frac"] = frac
    res["set_mismatches"] = mism
    res["probs_from"] = None if probs is None else ("ref" if probs[0] else "test")
    if re["name"] == "ffn_moe_topk":
        ctx.router_rows += len(rr)
        ctx.router_same += same
    if ctx.free and not ctx.act_q8:
        return                                   # diagnostic only
    if ctx.act_q8 and not ctx.free:
        if mism:
            fails.append(f"top-{k} set match {frac:.4f} < 1.0")
        return
    uncovered = [m for m in mism if m["gap_p10_p11"] is None or m["gap_p10_p11"] >= ROUTER_TIE_GAP]
    if uncovered:
        if re["name"] == "ffn_moe_topk":
            ctx.router_bad.extend((re["key"], m["row"], m["gap_p10_p11"]) for m in uncovered)
        gaps = ", ".join(f"row {m['row']} gap {'n/a' if m['gap_p10_p11'] is None else format(m['gap_p10_p11'], '.2e')}"
                         for m in uncovered[:4])
        res["outside_escape"] = gaps
        if ctx.free and ctx.profile["router_free"]["max_outside_escape"] > 0:
            return                               # counted over all (token, layer) in main()
        fails.append(f"top-{k} set differs outside the near-tie escape ({gaps})")


def compare_entry(ctx, re, te):
    act_q8 = ctx.act_q8
    cls = op_class(re)
    tol = tolerance(cls, re["layer"], act_q8, ctx.free, re["key"], ctx.self_drift, ctx.profile)
    res = {"key": re["key"], "name": re["name"], "layer": re["layer"], "class": cls, "tol": tol}
    filtered = re["name"] in ("indexer_k", "indexer_score")
    rechunked = chunk_shapes(re) != chunk_shapes(te)
    if rechunked and not filtered and not ctx.rechunk:
        res.update(ok=False, why=f"shape {chunk_shapes(te)} != ref {chunk_shapes(re)}")
        return res
    rraw, r = load_f32(ctx.ref_dir, re)
    traw, t = load_f32(ctx.test_dir, te)
    r_rows, t_rows = r, t
    if rechunked and re["name"] == "indexer_k" and ctx.rechunk:
        # one cache snapshot per chunk: compare the snapshots taken after the last chunk
        def last(a, e):
            ne = chunk_shapes(e)[-1]
            n = ne[0] * ne[1] * ne[2] * ne[3]
            return a[len(a) - n:], {"chunks": [{"ne": list(ne)}]}
        r, re_last = last(r, re)
        t, te_last = last(t, te)
        r = filled_view("indexer_k", r, re_last, [sum(ctx.ref_toks)] if ctx.ref_toks else None)
        t = filled_view("indexer_k", t, te_last, [sum(ctx.test_toks)] if ctx.test_toks else None)
        res["compared_values"] = len(r)
    elif filtered:                      # (qsa_check reads the unfiltered r_rows / t_rows)
        r = filled_view(re["name"], r, re, ctx.ref_toks)
        t = filled_view(te["name"], t, te, ctx.test_toks)
        res["compared_values"] = len(r)
    if len(r) != len(t):
        res.update(ok=False, why=f"length {len(t)} != ref {len(r)}")
        return res
    if rraw == traw:
        max_ref = max((abs(x) for x in r if x == x and not math.isinf(x)), default=0.0)
        m = {"rel_l2": 0.0, "cos": 1.0, "max_abs": 0.0, "max_ref": max_ref, "nonfinite": any(x != x for x in r)}
        m["identical"] = True
    else:
        m = metrics(r, t)
        m["identical"] = False
    res.update(m)

    fails = []
    if m["nonfinite"]:
        fails.append("non-finite values")
    if "max_abs_rel_to_max_ref" in tol:
        bound = tol["max_abs_rel_to_max_ref"] * m["max_ref"]
        if m["max_abs"] > bound:
            fails.append(f"max_abs {m['max_abs']:.3e} > {bound:.3e}")
    if "rel_l2" in tol and m["rel_l2"] > tol["rel_l2"]:
        fails.append(f"rel_l2 {m['rel_l2']:.3e} > {tol['rel_l2']:.1e}")
    if "cos" in tol and m["cos"] < tol["cos"]:
        fails.append(f"cos {m['cos']:.6f} < {tol['cos']}")
    if cls == ROUTER:
        router_check(ctx, re, r, te, t, res, fails)
    if cls == LOGITS:
        bad = []
        for i, (a, b) in enumerate(zip(rows(r, re), rows(t, te))):
            ia = max(range(len(a)), key=lambda j: (a[j], -j))
            ib = max(range(len(b)), key=lambda j: (b[j], -j))
            if ia != ib:
                bad.append((i, ia, ib))
        res["argmax_mismatch"] = bad
        if bad and not ctx.free:
            fails.append(f"argmax differs at rows {[x[0] for x in bad]}")
    if re["name"] == "indexer_score":
        qsa_check(ctx, re, r_rows, te, t_rows, res, fails)
    res["ok"] = not fails
    res["why"] = "; ".join(fails)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--act-q8", action="store_true", help="use the Q4X_ACT_Q8=1 tolerance column")
    ap.add_argument("--allow-missing", action="store_true", help="tensors absent from TEST do not fail")
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument("-q", "--quiet", action="store_true", help="print failures and the summary only")
    ap.add_argument("--rechunk", action="store_true",
                    help="allow different ubatch splits (e.g. an -ub 1 dump against an -ub 512 one): "
                         "token-major tensors are compared flat, indexer_k by its last snapshot")
    ap.add_argument("--free", action="store_true",
                    help="TEST is free-running (no Q4X_FORCE): only router, l_last and logits rows apply")
    ap.add_argument("--self-drift", metavar="JSON",
                    help="with --free: a --json report of two oracle runs; l_last/logits bound = 1.25x its rel_l2")
    ap.add_argument("--profile", default="auto", choices=["auto"] + sorted(PROFILES),
                    help="per-file parity profile (default: from the REF manifest's model file)")
    args = ap.parse_args()
    prof_name, prof = profile_for(args.ref, args.profile)

    try:
        rm, rents = load_manifest(args.ref)
        tm, tents = load_manifest(args.test)
        self_drift = None
        if args.self_drift:
            with open(args.self_drift) as f:
                self_drift = {r["key"]: r["rel_l2"] for r in json.load(f)["results"] if "rel_l2" in r}
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    ctx = Ctx(args.ref, args.test, rents, tents, args.act_q8, args.rechunk, args.free, self_drift, prof)
    results, missing = [], []
    for re in rm["tensors"]:   # the manifest lists tensors in graph order of first appearance
        te = tents.get(re["key"])
        if te is None:
            missing.append(re["key"])
            continue
        try:
            results.append(compare_entry(ctx, re, te))
        except (OSError, ValueError) as e:
            results.append({"key": re["key"], "name": re["name"], "layer": re["layer"], "class": op_class(re),
                            "ok": False, "why": f"io: {e}"})
    extra = sorted(set(tents) - set(rents))

    # aggregate router rule (default column): >= 99 % of all (token, layer) top-10 sets equal
    router = None
    if ctx.router_rows:
        frac = ctx.router_same / ctx.router_rows
        router = {"rows": ctx.router_rows, "same": ctx.router_same, "frac": frac,
                  "outside_escape": len(ctx.router_bad)}
        if not args.act_q8 and not args.free and frac < ROUTER_MIN_MATCH:
            results.append({"key": "router(all layers)", "name": "router", "layer": -1, "class": ROUTER,
                            "ok": False, "why": f"top-10 set match {frac:.4f} < {ROUTER_MIN_MATCH} over all "
                                                f"(token, layer)"})
        rf = prof["router_free"]
        if args.act_q8 and args.free and rf["max_outside_escape"] > 0:
            # per-file rule: within the oracle's own disagreement on the file, over all (token, layer)
            why = []
            if len(ctx.router_bad) > rf["max_outside_escape"]:
                why.append(f"{len(ctx.router_bad)} misses outside the escape > {rf['max_outside_escape']}")
            if frac < rf["min_set_match"]:
                why.append(f"set match {frac:.4f} < {rf['min_set_match']:.4f}")
            if why:
                results.append({"key": "router(all layers)", "name": "router", "layer": -1, "class": ROUTER,
                                "ok": False, "why": f"profile {prof_name}: " + "; ".join(why)})

    first_fail = next((r for r in results if not r["ok"]), None)
    n_fail = sum(1 for r in results if not r["ok"])
    print(f"{'tensor':32s} {'class':11s} {'rel_l2':>10s} {'cos':>12s} {'max_abs':>10s} {'max|ref|':>10s}  status")
    for r in results:
        if args.quiet and r["ok"]:
            continue
        if "rel_l2" in r:
            print(f"{r['key']:32s} {r['class']:11s} {r['rel_l2']:10.3e} {r['cos']:12.9f} {r['max_abs']:10.3e} "
                  f"{r['max_ref']:10.3e}  {'ok' if r['ok'] else 'FAIL ' + r['why']}")
        else:
            print(f"{r['key']:32s} {r['class']:11s} {'':>10s} {'':>12s} {'':>10s} {'':>10s}  FAIL {r['why']}")
    for k in missing:
        print(f"{k:32s} missing in TEST")
    print()
    print(f"profile {prof_name} ({prof['file']}): forced GEMV rel-L2 <= {prof['gemv_forced_rel_l2']:.3e} "
          f"(parity column), free router <= {prof['router_free']['max_outside_escape']} misses outside the escape "
          f"and set match >= {prof['router_free']['min_set_match']:.4f}, self drift "
          f"{'--self-drift' if self_drift is not None else prof['self_drift']}")
    print(f"compared {len(results)} tensors, {n_fail} failing, {len(missing)} missing in TEST, "
          f"{len(extra)} only in TEST")
    if router:
        print(f"router top-10 sets: {router['same']}/{router['rows']} (token, layer) equal ({router['frac']:.4f}); "
              f"{router['outside_escape']} mismatches outside the p10-p11 < {ROUTER_TIE_GAP} escape")
    qsa = [r for r in results if r.get("qsa", {}).get("rows")]
    if qsa:
        rows = sum(r["qsa"]["rows"] for r in qsa)
        same = sum(r["qsa"]["same"] for r in qsa)
        hard = sum(r["qsa"]["outside_near_tie"] for r in qsa)
        print(f"QSA top-{QSA_TOP_POOLS} pool sets: {same}/{rows} (position, layer) equal over {len(qsa)} layers; "
              f"{hard} differences outside the near-tie escape")
    if first_fail:
        print(f"first failing tensor: {first_fail['key']} ({first_fail['class']}): {first_fail['why']}")
    else:
        print("first failing tensor: none")

    status = 0
    if n_fail or (missing and not args.allow_missing):
        status = 1
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ref": args.ref, "test": args.test, "act_q8": args.act_q8, "free": args.free,
                       "self_drift": args.self_drift, "profile": prof_name, "profile_values": prof,
                       "status": status,
                       "first_failing_tensor": first_fail["key"] if first_fail else None,
                       "router": router, "missing_in_test": missing, "only_in_test": extra,
                       "results": results}, f, indent=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
