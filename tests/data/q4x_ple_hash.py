#!/usr/bin/env python3
"""Independent Python implementation of the qwen4exp PLE n-gram hash.

Written from llama.cpp src/models/qwen4exp.cpp llm_graph_input_qwen4exp_ple::set_input
(pinned e6d624b9a) and DESIGN 1.3 (d); it shares no code with src/model/qwen4exp/q4x_ple.cpp.
Python integers are unbounded, so the u64 wrap is spelled out as `& MASK64`.

Modes:
  gen     write tests/data/q4x_ple_hash_vectors.inc (the vectors test_q4x_hc_ple checks)
  oracle  hash the oracle prompt, read the selected Q8_0 rows from the GGUF PLE table and
          compare them bit for bit with the oracle dump's ple_embd tensor
"""
import argparse
import json
import os
import random
import struct
import sys

MASK64 = (1 << 64) - 1
INT32_MAX = (1 << 31) - 1

# qwen4exp Q8_0 file constants (docs/benchmarks/qwen4exp-q8_0-inventory.txt, lines 58-71)
REAL = {
    "ngram": 3,
    "hpn": 8,
    "eos": 248044,
    "mult": [23703573157769, 20109073645365, 8052911324071],
    "offset": [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
               160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
               300001275],
    "vocab": [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
              20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171],
}

# Synthetic set whose products wrap u64 for almost every input, with row ranges up to int32 max.
OVERFLOW = {
    "ngram": 3,
    "hpn": 4,
    "eos": 7,
    "mult": [0xFFFFFFFFFFFFFFC5, 0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93],
    "vocab": [2147483647 - 1000, 1000003, 65537, 3, 2147483629 - 7, 999983, 2, 1],
    "offset": [1000, 0, 5, 77, 7, 2146483000, 11, 2147483646],
}

# Other n-gram orders (llama.cpp allows 2..8).
NGRAM2 = {"ngram": 2, "hpn": 3, "eos": 1, "mult": [0x8000000000000001, 0xFFFFFFFFFFFFFFFF],
          "vocab": [97, 4294967 + 0, 1 << 30], "offset": [0, 97, 5000000]}
NGRAM4 = {"ngram": 4, "hpn": 2, "eos": 248044,
          "mult": [23703573157769, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5],
          "vocab": [20000003, 20000023, 20000033, 20000047, 20000059, 20000063],
          "offset": [0, 20000003, 40000026, 60000059, 80000106, 100000165]}

PARAM_SETS = [("real", REAL), ("overflow", OVERFLOW), ("ngram2", NGRAM2), ("ngram4", NGRAM4)]


def n_heads(p):
    return (p["ngram"] - 1) * p["hpn"]


def check_params(p):
    assert 2 <= p["ngram"] <= 8
    assert len(p["mult"]) == p["ngram"]
    assert len(p["vocab"]) == n_heads(p) == len(p["offset"])
    for v, o in zip(p["vocab"], p["offset"]):
        assert v > 0 and o + v <= INT32_MAX


class Wraps:
    count = 0


def hash_token(p, tok, history):
    """history: predecessors, history[-1] is t-1; None or negative = missing."""
    n = p["ngram"]
    eos = p["eos"]
    ctx = [tok]
    cut = False
    for s in range(1, n):
        if cut:
            u = None
        else:
            u = history[-s] if s <= len(history) else None
        if u is None or u < 0 or u == eos:
            cut = True
        ctx.append(eos if cut else u)
    rows = []
    for order in range(2, n + 1):
        mixed = 0
        for j in range(order):
            prod = ctx[j] * p["mult"][j]
            if prod > MASK64:
                Wraps.count += 1
            mixed ^= prod & MASK64
        for g in range(p["hpn"]):
            h = (order - 2) * p["hpn"] + g
            r = mixed % p["vocab"][h] + p["offset"][h]
            assert 0 <= r <= INT32_MAX
            rows.append(r)
    return rows


def hash_run(p, prev, tokens):
    hist = list(prev)
    out = []
    for t in tokens:
        out.extend(hash_token(p, t, hist))
        hist.append(t)
    return out


def build_cases():
    rng = random.Random(0x51E4)
    eos = REAL["eos"]
    cases = []
    # name, param set index, prev (oldest first, len ngram-1, -1 = missing), tokens
    cases.append(("seq_start_oracle_prompt", 0, [-1, -1],
                  [760, 3841, 13477, 37550, 33075, 888, 279, 15217]))
    cases.append(("eos_in_window", 0, [-1, -1], [10, eos, 20, 30, eos, eos, 40, 50, 60]))
    cases.append(("eos_first_token", 0, [-1, -1], [eos, 5, 6, 7]))
    cases.append(("continuation", 0, [111, 222], [333, 444, 555]))
    cases.append(("prev_eos_oldest", 0, [eos, 5], [6, 7]))
    cases.append(("prev_eos_newest", 0, [5, eos], [6, 7]))
    cases.append(("prev_missing_oldest", 0, [-1, 5], [6, 7]))
    cases.append(("max_token_ids", 0, [248319, 248318], [248317, 0, 248319, 1]))
    stream = [eos if rng.random() < 0.1 else rng.randrange(0, 248320) for _ in range(96)]
    cases.append(("random_stream", 0, [-1, -1], stream))
    cases.append(("overflow_start", 1, [-1, -1], [INT32_MAX, 248319, 7, 123456789, 7, 7, 1, 0]))
    ostream = [7 if rng.random() < 0.15 else rng.randrange(0, INT32_MAX + 1) for _ in range(64)]
    cases.append(("overflow_stream", 1, [INT32_MAX - 1, 99991], ostream))
    cases.append(("ngram2", 2, [-1], [5, 1, 9, INT32_MAX, 1, 1, 3]))
    cases.append(("ngram4", 3, [-1, 17, eos], [1, 2, 3, eos, 4, 5, 6, 248319]))
    cases.append(("ngram4_cont", 3, [3, 4, 5], [6, 7, eos, 8, 9]))
    return cases


def fmt_list(vals, per_line=8, indent="    "):
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append(indent + ", ".join(vals[i:i + per_line]) + ",")
    return "\n".join(lines)


def gen(out_path):
    for _, p in PARAM_SETS:
        check_params(p)
    cases = build_cases()
    tokens, rows, case_lines = [], [], []
    Wraps.count = 0
    for name, si, prev, toks in cases:
        p = PARAM_SETS[si][1]
        assert len(prev) == p["ngram"] - 1
        r = hash_run(p, prev, toks)
        prev_pad = prev + [0] * (8 - len(prev))
        case_lines.append('    {"%s", %d, {%s}, %d, %d, %d},' % (
            name, si, ", ".join(str(x) for x in prev_pad), len(toks), len(tokens), len(rows)))
        tokens.extend(toks)
        rows.extend(r)
    assert Wraps.count > 100, "the vectors must exercise the u64 wrap"

    set_lines = []
    for name, p in PARAM_SETS:
        mult = p["mult"] + [0] * (8 - len(p["mult"]))
        voc = p["vocab"] + [0] * (64 - len(p["vocab"]))
        off = p["offset"] + [0] * (64 - len(p["offset"]))
        set_lines.append("    // %s\n    {%d, %d, %d,\n     {%s},\n     {%s},\n     {%s}}," % (
            name, p["ngram"], p["hpn"], p["eos"],
            ", ".join("%dULL" % m for m in mult),
            ", ".join("%dULL" % v for v in voc[:n_heads(p)]) + (", 0" if n_heads(p) < 64 else ""),
            ", ".join("%dULL" % o for o in off[:n_heads(p)]) + (", 0" if n_heads(p) < 64 else "")))

    with open(out_path, "w") as f:
        f.write("// Generated by tests/data/q4x_ple_hash.py gen; do not edit by hand.\n")
        f.write("// Independent Python implementation of the qwen4exp PLE n-gram hash.\n")
        f.write("// u64 products that wrapped while generating: %d\n\n" % Wraps.count)
        f.write("static const HashParamVec kHashParamSets[] = {\n%s\n};\n\n" % "\n".join(set_lines))
        f.write("static const HashCaseVec kHashCases[] = {\n%s\n};\n\n" % "\n".join(case_lines))
        f.write("static const int32_t kHashTokens[] = {\n%s\n};\n\n" %
                fmt_list([str(t) for t in tokens], 10))
        f.write("static const int32_t kHashRows[] = {\n%s\n};\n" %
                fmt_list([str(r) for r in rows], 8))
    print("wrote %s: %d cases, %d tokens, %d rows, %d wrapped products" %
          (out_path, len(cases), len(tokens), len(rows), Wraps.count))


def f16(b):
    return struct.unpack("<e", b)[0]


def deq_q8_0_row(raw, head_dim):
    out = []
    for blk in range(head_dim // 32):
        b = raw[blk * 34:(blk + 1) * 34]
        d = f16(b[:2])
        qs = struct.unpack("<32b", b[2:34])
        # ggml dequantize_row_q8_0: y = x.qs * d in f32; float32 round trip below
        out.extend(struct.unpack("<f", struct.pack("<f", q * d))[0] for q in qs)
    return out


def oracle(dump_dir, gguf, table_offset):
    p = REAL
    with open(os.path.join(dump_dir, "tokens.json")) as f:
        prompt = json.load(f)["prompt_ids"]
    with open(os.path.join(dump_dir, "manifest.json")) as f:
        man = json.load(f)
    ent = [t for t in man["tensors"] if t["name"] == "ple_embd"][0]
    ne0, nt = ent["shape"][0], ent["shape"][1]
    head_dim = 160
    nh = n_heads(p)
    assert ne0 == nh * head_dim and nt == len(prompt)
    with open(os.path.join(dump_dir, ent["file"]), "rb") as f:
        ref = struct.unpack("<%df" % (ne0 * nt), f.read(ne0 * nt * 4))
    rows = hash_run(p, [-1, -1], prompt)
    row_bytes = head_dim // 32 * 34
    bad = 0
    fd = os.open(gguf, os.O_RDONLY)
    try:
        for t in range(nt):
            for h in range(nh):
                r = rows[t * nh + h]
                raw = os.pread(fd, row_bytes, table_offset + r * row_bytes)
                vals = deq_q8_0_row(raw, head_dim)
                base = t * ne0 + h * head_dim
                exp = ref[base:base + head_dim]
                same = all(struct.pack("<f", a) == struct.pack("<f", b) for a, b in zip(vals, exp))
                if not same:
                    bad += 1
                    print("MISMATCH token %d head %d row %d" % (t, h, r))
    finally:
        os.close(fd)
    print("oracle ple_embd: %d tokens x %d heads, %d rows mismatched; rows[0][:4]=%s" %
          (nt, nh, bad, rows[:4]))
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "q4x_ple_hash_vectors.inc"))
    o = sub.add_parser("oracle")
    o.add_argument("--dump", required=True)
    o.add_argument("--gguf", required=True, help="the split holding per_layer_token_embd")
    o.add_argument("--table-offset", type=int, default=192,
                   help="absolute file offset of per_layer_token_embd (inventory: 192)")
    a = ap.parse_args()
    if a.mode == "gen":
        gen(a.out)
        return 0
    return oracle(a.dump, a.gguf, a.table_offset)


if __name__ == "__main__":
    sys.exit(main())
