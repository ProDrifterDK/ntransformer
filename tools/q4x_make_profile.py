#!/usr/bin/env python3
"""q4x_make_profile.py - STRP expert profiles for qwen4exp (task Q9): make, compare, self-test.

The engine reads a profile with Q4X_PROFILE and writes the one it learned on exit to Q4X_PROFILE_OUT
(default ~/.cache/ntransformer/profiles/<first shard>.strp; src/moe/expert_profile.h). This tool
builds a profile from routing traces and compares profiles against each other and against traces.

Format and ranking rule are Strata v0.2.19's (terminal/tools/make_profile.py, MIT, Copyright (c)
the Strata authors): "STRP", uint32 version 1, n_layers, n_experts, slots, n_ranked, n_ranked x
(uint16 layer, uint16 expert) best first, then the n_layers x n_experts int32 rank table (-1 = not
ranked). Rank order of `make`: the base's order, then the traces' pairs most frequent first (ties by
(layer, expert)), then every pair still missing, interleaved across the layers. --reorder puts the
traces first (the base, then the fill, follow); --no-base drops the base. A base that already ranks
every pair (Strata's shipped profile does) cannot be moved by a trace without --reorder.

Traces: the engine's Q4X_TRACE (tab-separated `pos layer ids(top-k order) weights sources`, '#'
lines skipped) or Strata's --dump-routing binary (int32 layer, int32 k, k int32 ids, k f32 weights).

    q4x_make_profile.py make [TRACE ...] [--base P | --no-base] [--reorder] --out P [--layers 48 --experts 512]
    q4x_make_profile.py compare A B [--top N ...] [--trace T ...] [--json out.json]
    q4x_make_profile.py --self-test [--strata-profile P]

`compare` reports, for each N, how many of A's top N pairs are in B's top N, and with --trace the
share of the traces' routed accesses that fall in each profile's top N (a static-placement hit rate:
what a tier holding exactly the top N would serve). Run Python tools on untrusted inputs with -I.
"""
import argparse
import json
import os
import struct
import sys
import tempfile
from collections import defaultdict

MAGIC, VERSION = b"STRP", 1
N_LAYERS, N_EXPERTS = 48, 512


def read_profile(path, n_layers=N_LAYERS, n_experts=N_EXPERTS):
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 24 or blob[:4] != MAGIC:
        raise ValueError(f"{path}: not an STRP profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if ver != VERSION:
        raise ValueError(f"{path}: version {ver}, not {VERSION}")
    if (nl, ne) != (n_layers, n_experts):
        raise ValueError(f"{path}: {nl}x{ne}, not {n_layers}x{n_experts}")
    if n > slots:
        raise ValueError(f"{path}: {n} ranked pairs > {slots} slots")
    if len(blob) < 24 + 4 * n:
        raise ValueError(f"{path}: the ranked list is truncated")
    out = []
    for i in range(n):
        layer, e = struct.unpack_from("<HH", blob, 24 + 4 * i)
        if layer >= n_layers or e >= n_experts:
            raise ValueError(f"{path}: pair {i} ({layer}, {e}) out of range")
        out.append((layer, e))
    return out


def profile_bytes(ranked, n_layers=N_LAYERS, n_experts=N_EXPERTS):
    table = [-1] * (n_layers * n_experts)
    for slot, (layer, e) in enumerate(ranked):
        if not (0 <= layer < n_layers and 0 <= e < n_experts):
            raise ValueError(f"pair ({layer}, {e}) out of range")
        table[layer * n_experts + e] = slot
    head = MAGIC + struct.pack("<5I", VERSION, n_layers, n_experts, len(ranked), len(ranked))
    pairs = b"".join(struct.pack("<HH", layer, e) for layer, e in ranked)
    return head + pairs + struct.pack("<%di" % len(table), *table)


def write_profile(path, ranked, n_layers=N_LAYERS, n_experts=N_EXPERTS):
    """Atomic like the engine's writer: <path>.tmp, fsync, rename."""
    data = profile_bytes(ranked, n_layers, n_experts)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def read_trace(path, n_layers=N_LAYERS, n_experts=N_EXPERTS):
    """Routed-access counts {(layer, expert): n} from an engine TSV or a Strata binary trace."""
    with open(path, "rb") as f:
        blob = f.read()
    freq = defaultdict(int)
    head = blob[:1]
    if head == b"#" or (head.isdigit() and b"\t" in blob[:64]):
        for ln, line in enumerate(blob.decode().splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 3:
                raise ValueError(f"{path}:{ln}: expected pos, layer, ids")
            layer = int(p[1])
            ids = [int(x) for x in p[2].split(",")]
            if not 0 <= layer < n_layers or any(not 0 <= e < n_experts for e in ids):
                raise ValueError(f"{path}:{ln}: layer or expert id out of range")
            for e in ids:
                freq[(layer, e)] += 1
        return freq
    off = 0
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        if k <= 0 or off + 8 * k > len(blob):
            raise ValueError(f"{path}: truncated binary trace record at byte {off - 8}")
        for e in struct.unpack_from("<%di" % k, blob, off):
            if not (0 <= layer < n_layers and 0 <= e < n_experts):
                raise ValueError(f"{path}: layer or expert id out of range at byte {off}")
            freq[(layer, e)] += 1
        off += 8 * k
    if off != len(blob):
        raise ValueError(f"{path}: {len(blob) - off} trailing bytes")
    return freq


def rank_profile(base_pairs, trace_freq, n_layers=N_LAYERS, n_experts=N_EXPERTS, no_base=False, reorder=False):
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_experts) for layer in range(n_layers)), "fill")
    return ranked, counts


def compare(a, b, tops, traces):
    out = {"pairs": [len(a), len(b)], "top": []}
    freq = defaultdict(int)
    for t in traces:
        for p, c in t.items():
            freq[p] += c
    total = sum(freq.values())
    for n in tops:
        sa, sb = set(a[:n]), set(b[:n])
        row = {"n": n, "overlap": len(sa & sb), "overlap_pct": round(100.0 * len(sa & sb) / max(1, min(n, len(a), len(b))), 2)}
        if total:
            row["trace_hit_a"] = round(sum(c for p, c in freq.items() if p in sa) / total, 4)
            row["trace_hit_b"] = round(sum(c for p, c in freq.items() if p in sb) / total, 4)
        out["top"].append(row)
    out["trace_accesses"] = total
    return out


def self_test(strata_profile):
    """Failure modes first; each check names the mode it guards."""
    fails, passes = [], 0

    def check(ok, what):
        nonlocal passes
        if ok:
            passes += 1
        else:
            fails.append(what)
            print("FAIL", what)

    L, E = 3, 4
    with tempfile.TemporaryDirectory() as d:
        # F1 format: a profile written and read back is the same list, and its bytes are the
        # documented layout (header, pairs, rank table with -1 for unranked pairs).
        r = [(2, 1), (0, 3), (1, 0)]
        p = os.path.join(d, "a.strp")
        write_profile(p, r, L, E)
        check(read_profile(p, L, E) == r, "F1 round trip")
        blob = open(p, "rb").read()
        check(len(blob) == 24 + 4 * 3 + 4 * L * E and struct.unpack_from("<i", blob, 24 + 12 + 4 * (2 * E + 1))[0] == 0,
              "F1 rank table: (2, 1) has rank 0")
        check(struct.unpack_from("<i", blob, 24 + 12)[0] == -1, "F1 rank table: unranked (0, 0) is -1")
        check(not os.path.exists(p + ".tmp"), "F1 atomic write leaves no temporary")
        # F1 Strata compatibility: its shipped profile rewritten byte for byte.
        if strata_profile and os.path.exists(strata_profile):
            sp = read_profile(strata_profile)
            check(profile_bytes(sp) == open(strata_profile, "rb").read(), "F1 Strata's profile rewritten identically")
        else:
            print("SKIP F1 Strata's profile (give --strata-profile)")
        # F2 traces: engine TSV counts every id of every (pos, layer) line, skips '#'; Strata binary
        # counts ids, not weights; malformed or out-of-range inputs are refused.
        t = os.path.join(d, "t.tsv")
        with open(t, "w") as f:
            f.write("# header\n0\t1\t2,3\t0.5,0.5\tVR\n1\t1\t3,0\t0.6,0.4\tVN\n")
        fr = read_trace(t, L, E)
        check(dict(fr) == {(1, 2): 1, (1, 3): 2, (1, 0): 1}, "F2 TSV counts")
        tb = os.path.join(d, "t.bin")
        with open(tb, "wb") as f:
            f.write(struct.pack("<ii", 2, 2) + struct.pack("<2i", 1, 1) + struct.pack("<2f", 3.0, 3.0))
        check(dict(read_trace(tb, L, E)) == {(2, 1): 2}, "F2 binary counts ids, not weights")
        for bad, why in ((b"0\t9\t1\t1\tV\n", "layer out of range"), (b"0\t1\t1,7\t1,1\tVV\n", "expert out of range")):
            with open(t, "wb") as f:
                f.write(bad)
            try:
                read_trace(t, L, E)
                check(False, "F2 refuses " + why)
            except ValueError:
                check(True, "F2 refuses " + why)
        with open(tb, "wb") as f:
            f.write(struct.pack("<ii", 0, 3) + struct.pack("<2i", 1, 1))
        try:
            read_trace(tb, L, E)
            check(False, "F2 refuses a truncated binary record")
        except ValueError:
            check(True, "F2 refuses a truncated binary record")
        # F3 ranking: most frequent first, ties by (layer, expert); base order kept and only
        # appended to; --reorder puts traces first; every pair exactly once.
        freq = {(1, 3): 5, (0, 2): 5, (2, 0): 9}
        base = [(1, 1), (0, 2)]
        rk, c = rank_profile(base, freq, L, E)
        check(rk[:4] == [(1, 1), (0, 2), (2, 0), (1, 3)], "F3 base first, then traces by count, ties by pair")
        check(len(rk) == L * E and len(set(rk)) == L * E, "F3 every pair exactly once")
        check(rk[4:7] == [(0, 0), (1, 0), (0, 1)], "F3 fill interleaved across layers")
        rk2, _ = rank_profile(base, freq, L, E, reorder=True)
        check(rk2[:5] == [(2, 0), (0, 2), (1, 3), (1, 1), (0, 0)], "F3 --reorder: traces, then base, then fill")
        rk3, c3 = rank_profile(base, freq, L, E, no_base=True)
        check(rk3[:3] == [(2, 0), (0, 2), (1, 3)] and c3["base"] == 0, "F3 --no-base")
        full = [(layer, e) for layer in range(L) for e in range(E)]
        check(rank_profile(full, freq, L, E)[0] == full, "F3 a complete base cannot be moved without --reorder")
        # F4 malformed profiles refused.
        for mut, why in ((lambda b: b"XTRP" + b[4:], "magic"), (lambda b: b[:4] + struct.pack("<I", 2) + b[8:], "version"),
                         (lambda b: b[:24 + 5], "truncated pairs"),
                         (lambda b: b[:4] + struct.pack("<5I", 1, L, E, 2, 3) + b[24:], "more pairs than slots")):
            q = os.path.join(d, "bad.strp")
            with open(q, "wb") as f:
                f.write(mut(blob))
            try:
                read_profile(q, L, E)
                check(False, "F4 refuses " + why)
            except ValueError:
                check(True, "F4 refuses " + why)
        try:
            read_profile(p, L + 1, E)
            check(False, "F4 refuses other dimensions")
        except ValueError:
            check(True, "F4 refuses other dimensions")
        # F5 compare: identical -> full overlap and equal trace hits; disjoint tops -> 0.
        cm = compare(full, full, [4], [freq])
        check(cm["top"][0]["overlap"] == 4 and cm["top"][0]["trace_hit_a"] == cm["top"][0]["trace_hit_b"], "F5 identical")
        cm = compare(full, full[::-1], [4], [{(0, 0): 3, (2, 3): 1}])
        check(cm["top"][0]["overlap"] == 0 and cm["top"][0]["trace_hit_a"] == 0.75 and cm["top"][0]["trace_hit_b"] == 0.25,
              "F5 disjoint tops and trace hits")
    print(f"self-test: {passes} PASS, {len(fails)} FAIL")
    return 1 if fails else 0


def main():
    if "--self-test" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--self-test", action="store_true")
        ap.add_argument("--strata-profile", default="")
        a = ap.parse_args()
        return self_test(a.strata_profile)
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build a profile from routing traces")
    m.add_argument("traces", nargs="*")
    m.add_argument("--base", default="", help="ranking kept first (default: none)")
    m.add_argument("--no-base", action="store_true")
    m.add_argument("--reorder", action="store_true", help="traces before the base")
    m.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="top-N overlap of two profiles, and trace coverage")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--top", type=int, nargs="+", default=[1000, 6918, 14366])
    c.add_argument("--trace", nargs="*", default=[])
    c.add_argument("--json", default="")
    for s in (m, c):
        s.add_argument("--layers", type=int, default=N_LAYERS)
        s.add_argument("--experts", type=int, default=N_EXPERTS)
    a = ap.parse_args()
    nl, ne = a.layers, a.experts
    if a.cmd == "make":
        freq = defaultdict(int)
        for t in a.traces:
            for p, n in read_trace(t, nl, ne).items():
                freq[p] += n
        base = read_profile(a.base, nl, ne) if a.base and not a.no_base else []
        ranked, counts = rank_profile(base, freq, nl, ne, no_base=a.no_base or not a.base, reorder=a.reorder)
        write_profile(a.out, ranked, nl, ne)
        assert read_profile(a.out, nl, ne) == ranked, "the profile did not survive the round trip"
        print(f"wrote {a.out}: {len(ranked)} ranked pairs ({counts['base']} from the base, {counts['trace']} from the "
              f"traces, {counts['fill']} filled in)")
        return 0
    res = compare(read_profile(a.a, nl, ne), read_profile(a.b, nl, ne), a.top, [read_trace(t, nl, ne) for t in a.trace])
    res["a"], res["b"], res["traces"] = a.a, a.b, a.trace
    text = json.dumps(res, indent=1)
    if a.json:
        with open(a.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
