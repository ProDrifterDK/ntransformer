#!/usr/bin/env python3
"""Compare two qwen4exp activation dumps (DESIGN.md section 5.3).

    qwen4exp_compare.py REF_DIR TEST_DIR [--act-q8] [--allow-missing] [--json OUT]

REF_DIR is the reference (normally the llama.cpp oracle dump), TEST_DIR the candidate.
Both use the qwen4exp-dump-v1 layout written by tools/qwen4exp_oracle/dump.cpp:
manifest.json plus one raw little-endian f32 file per tensor key.

Per tensor it reports rel-L2 (||t-r|| / ||r||), cosine, max-abs and max|ref|, checks the
tolerance of the tensor's op class (section 5.3 table) and names the first failing tensor
in the reference's graph order. Exit status: 0 all pass, 1 any failure, 2 usage/IO error.

Special cases:
- indexer_k holds every pool slot of the indexer cache (64 at n_ctx 4096) and indexer_score
  every pool column; only the filled pools (floor(n_end / kpool) after a chunk) and, per
  query row at position r, the visible pools (floor((r + 1) / kpool)) are compared.
- Equal infinities at the same index (masked scores) count as equal, not as non-finite.
- Router top-10 sets (ffn_moe_topk / ffn_moe_argsort): default column, a (token, layer)
  mismatch is allowed only where the reference's p10 - p11 < 1e-3 (p from ffn_moe_probs of
  REF, else of TEST), and at least 99 % of all (token, layer) sets must match; with --act-q8
  every set must match.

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


def tolerance(cls, il, act_q8):
    """Returns a dict of bounds; keys present are checked."""
    if cls == ELEMENTWISE:
        return {"max_abs_rel_to_max_ref": 1e-5}
    if cls == GEMV:
        return {"rel_l2": 1e-5} if act_q8 else {"rel_l2": 1e-2, "cos": 0.9999}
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
    """Tokens per dumped chunk, from result_output (one logits row per token)."""
    e = ents.get("result_output")
    if e is None:
        return None
    return [ne[1] * ne[2] * ne[3] for ne in chunk_shapes(e)]


def filled_view(name, a, entry, toks):
    """indexer_k / indexer_score: the values that carry meaning, flattened; else a itself."""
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
    def __init__(self, ref_dir, test_dir, rents, tents, act_q8, rechunk=False):
        self.ref_dir, self.test_dir = ref_dir, test_dir
        self.rents, self.tents = rents, tents
        self.act_q8 = act_q8
        self.rechunk = rechunk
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
    if ctx.act_q8:
        if mism:
            fails.append(f"top-{k} set match {frac:.4f} < 1.0")
        return
    uncovered = [m for m in mism if m["gap_p10_p11"] is None or m["gap_p10_p11"] >= ROUTER_TIE_GAP]
    if uncovered:
        if re["name"] == "ffn_moe_topk":
            ctx.router_bad.extend((re["key"], m["row"], m["gap_p10_p11"]) for m in uncovered)
        gaps = ", ".join(f"row {m['row']} gap {'n/a' if m['gap_p10_p11'] is None else format(m['gap_p10_p11'], '.2e')}"
                         for m in uncovered[:4])
        fails.append(f"top-{k} set differs outside the near-tie escape ({gaps})")


def compare_entry(ctx, re, te):
    act_q8 = ctx.act_q8
    cls = op_class(re)
    tol = tolerance(cls, re["layer"], act_q8)
    res = {"key": re["key"], "name": re["name"], "layer": re["layer"], "class": cls, "tol": tol}
    filtered = re["name"] in ("indexer_k", "indexer_score")
    rechunked = chunk_shapes(re) != chunk_shapes(te)
    if rechunked and not filtered and not ctx.rechunk:
        res.update(ok=False, why=f"shape {chunk_shapes(te)} != ref {chunk_shapes(re)}")
        return res
    rraw, r = load_f32(ctx.ref_dir, re)
    traw, t = load_f32(ctx.test_dir, te)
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
    elif filtered:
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
        if bad:
            fails.append(f"argmax differs at rows {[x[0] for x in bad]}")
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
    args = ap.parse_args()

    try:
        rm, rents = load_manifest(args.ref)
        tm, tents = load_manifest(args.test)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    ctx = Ctx(args.ref, args.test, rents, tents, args.act_q8, args.rechunk)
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
        if not args.act_q8 and frac < ROUTER_MIN_MATCH:
            results.append({"key": "router(all layers)", "name": "router", "layer": -1, "class": ROUTER,
                            "ok": False, "why": f"top-10 set match {frac:.4f} < {ROUTER_MIN_MATCH} over all "
                                                f"(token, layer)"})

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
    print(f"compared {len(results)} tensors, {n_fail} failing, {len(missing)} missing in TEST, "
          f"{len(extra)} only in TEST")
    if router:
        print(f"router top-10 sets: {router['same']}/{router['rows']} (token, layer) equal ({router['frac']:.4f}); "
              f"{router['outside_escape']} mismatches outside the p10-p11 < {ROUTER_TIE_GAP} escape")
    if first_fail:
        print(f"first failing tensor: {first_fail['key']} ({first_fail['class']}): {first_fail['why']}")
    else:
        print("first failing tensor: none")

    status = 0
    if n_fail or (missing and not args.allow_missing):
        status = 1
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"ref": args.ref, "test": args.test, "act_q8": args.act_q8, "status": status,
                       "first_failing_tensor": first_fail["key"] if first_fail else None,
                       "router": router, "missing_in_test": missing, "only_in_test": extra,
                       "results": results}, f, indent=1)
    return status


if __name__ == "__main__":
    sys.exit(main())
