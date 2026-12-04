#!/usr/bin/env python3
"""q4x_repack: repack the Unsloth Qwen4-35B-A3B GGUF into the engine's inventory.

Reads the published llama.cpp-layout shards and writes
  engine.gguf  the trunk with every fused weight split into the Separate pair the
               engine's inventory accepts, byte for byte;
  mtp.gguf     (--mtp) the MTP block renamed/fused onto the qwen4exp-mtp contract;
  manifest.json per tensor: source, destination, bytes, sha256 of the slice.

Nothing is dequantized or requantized. A boundary that does not land on a
quantisation block aborts the run.

Example:
  python3 tools/q4x_repack/repack.py --inspect \
      -i ~/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
  ionice -c3 nice -n 15 python3 tools/q4x_repack/repack.py \
      -i ~/.hermes/models/qwen4-35b-a3b/main/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
      -o ~/.hermes/models/qwen4-35b-a3b/engine \
      --mtp ~/.hermes/models/qwen4-35b-a3b/mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf --ram-mb 1500
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ggml_types          # noqa: E402
import gguf_reader         # noqa: E402
import inventory           # noqa: E402
import recipe              # noqa: E402
import writer              # noqa: E402
from gguf_reader import GGUFError  # noqa: E402
from writer import PlanError       # noqa: E402

TOOL = "q4x_repack"
VERSION = "1.0.0"


def human(b):
    if b >= 1e9:
        return "%.3f GB" % (b / 1e9)
    if b >= 1e6:
        return "%.3f MB" % (b / 1e6)
    return "%.1f KB" % (b / 1e3)


def fail(msg, code=2):
    sys.stderr.write("q4x_repack: %s\n" % msg)
    raise SystemExit(code)


# --------------------------------------------------------------------- inspect

def cmd_inspect(path, out=sys.stdout, per_tensor=False):
    g = gguf_reader.GGUFFile.open(path)
    try:
        try:
            cfg = inventory.load_config(g)
        except inventory.ConfigError as e:
            out.write("== inspect %s ==\n" % path)
            out.write("config: REFUSED: %s\n" % e)
            return 2
        inv = inventory.build_inventory(g, cfg)
        ok, verdict, errors, unexpected = inventory.print_inventory(g, cfg, inv, out, per_tensor)
        out.write("  shards: %d, tensors: %d, tensor bytes: %d (%s)\n"
                  % (len(g.shards), len(g.tensors), g.total_tensor_bytes(),
                     human(g.total_tensor_bytes())))
        return 0 if ok else 2
    finally:
        g.close()


# ----------------------------------------------------------------------- write

def _source_kv_blobs(src, drop_prefixes):
    blobs = []
    for key, (shard_idx, start, end) in src.kv_raw.items():
        if any(key.startswith(p) for p in drop_prefixes):
            continue
        blobs.append((key, src.shards[shard_idx].read(start, end - start)))
    return blobs


def write_engine(src, plan, out_path, chunk, log):
    w = writer.Writer(out_path, alignment=src.alignment)
    for key, blob in _source_kv_blobs(src, ("split.",)):
        w.add_kv(key, blob)
    for t in plan:
        w.add_tensor(t["name"], t["ne"], t["type_id"], t["piece"], t["op"], t.get("note", ""))
    total = sum(ggml_types.nbytes(t["type_id"], t["ne"]) for t in w.tensors)
    log("writing %s: %d tensors, %s" % (out_path, len(w.tensors), human(total)))
    res = w.write(chunk)
    log("wrote %s: file %s, header %d B, data at %d, tensor bytes %s"
        % (out_path, human(res["file_size"]), res["header_end"], res["data_offset"],
           human(res["tensor_bytes"])))
    return res


def write_mtp(src_path, block_il, plan, out_path, chunk, blockers, log):
    w = writer.Writer(out_path, alignment=32)
    w.add_kv("general.architecture", writer.enc_kv_str("general.architecture", "qwen4exp-mtp"))
    w.add_kv("q4x.repack.tool", writer.enc_kv_str("q4x.repack.tool", "%s %s" % (TOOL, VERSION)))
    w.add_kv("q4x.repack.source", writer.enc_kv_str("q4x.repack.source", src_path))
    w.add_kv("q4x.repack.origin", writer.enc_kv_str(
        "q4x.repack.origin", "Unsloth release MTP block %d, types carried over unchanged" % block_il))
    w.add_kv("q4x.repack.contract", writer.enc_kv_str(
        "q4x.repack.contract", "src/model/qwen4exp/q4x_mtp.cu contract()"))
    w.add_kv("q4x.repack.type_blockers", writer.enc_kv_u32("q4x.repack.type_blockers", len(blockers)))
    if blockers:
        w.add_kv("q4x.repack.note", writer.enc_kv_str(
            "q4x.repack.note",
            "tensor types are the release's; %d differ from the engine contract (see manifest)"
            % len(blockers)))
    for t in plan:
        w.add_tensor(t["name"], t["ne"], t["type_id"], t["piece"], t["op"], t.get("note", ""))
    total = sum(ggml_types.nbytes(t["type_id"], t["ne"]) for t in w.tensors)
    log("writing %s: %d tensors, %s" % (out_path, len(w.tensors), human(total)))
    res = w.write(chunk)
    log("wrote %s: file %s, tensor bytes %s"
        % (out_path, human(res["file_size"]), human(res["tensor_bytes"])))
    return res


# ---------------------------------------------------------------------- verify

class Owners(object):
    """Which input file a Piece run came from (two inputs can share tensor names)."""

    def __init__(self, sources):
        self.by_shard = {}
        self.files = []
        for g in sources:
            if any(g is f for f in self.files):
                continue
            self.files.append(g)
            for sh in g.shards:
                self.by_shard[id(sh)] = g

    def of_run(self, run):
        return self.by_shard[id(run[0])]

    def key(self, run, src_name):
        return (self.of_run(run).shards[0].path, src_name)


def _coverage(ti, pieces, owners, file_path):
    """Every byte of the source tensor must appear exactly once across its outputs."""
    spans = []
    for piece in pieces:
        for run in piece.runs:
            shard, off, length, src_name = run[0], run[1], run[2], run[3]
            if src_name != ti.name:
                continue
            if owners.of_run(run).shards[0].path != file_path:
                continue
            spans.append((off, length))
    spans.sort()
    expect = ti.abs_offset
    for (off, length) in spans:
        if off != expect:
            raise PlanError("%s: %d output runs do not tile the source (gap/overlap at %d, "
                            "expected %d)" % (ti.name, len(spans), off, expect))
        expect = off + length
    if expect != ti.abs_offset + ti.nbytes:
        raise PlanError("%s: output runs cover %d B, source has %d B"
                        % (ti.name, expect - ti.abs_offset, ti.nbytes))
    return len(spans)


def check_plan_coverage(owners, plans, required_keys):
    """Every required source tensor is tiled exactly once; report unused inputs."""
    used = {}
    for t in plans:
        for src_name in set(r[3] for r in t["piece"].runs):
            run = next(r for r in t["piece"].runs if r[3] == src_name)
            used.setdefault(owners.key(run, src_name), []).append(t["piece"])
    report = {"tensors_checked": 0, "runs": 0, "unused": []}
    for g in owners.files:
        path = g.shards[0].path
        for ti in g.tensors:
            pieces = used.get((path, ti.name))
            if not pieces:
                if (path, ti.name) in required_keys:
                    raise PlanError("source tensor %s (%s) was not copied into any output"
                                    % (ti.name, path))
                report["unused"].append({"path": path, "tensor": ti.name, "bytes": ti.nbytes})
                continue
            report["runs"] += _coverage(ti, pieces, owners, path)
            report["tensors_checked"] += 1
    return report


def verify_outputs(ctx, chunk, log):
    """Re-read the outputs: header, byte-for-byte placement, sha256 per source."""
    owners = ctx["owners"]
    engine_path, engine_plan, engine_res = ctx["engine"]
    outs = [(engine_path, engine_plan, engine_res)]
    if ctx["mtp"]:
        outs.append(ctx["mtp"])
    report = {"roundtrip": [], "bytes_compared": 0, "mismatches": 0}

    # 1) reopen and check the header we just wrote
    for (path, plan, res) in outs:
        g = gguf_reader.GGUFFile.open(path)
        try:
            if len(g.tensors) != len(plan):
                raise PlanError("%s: %d tensors on disk, %d planned"
                                % (path, len(g.tensors), len(plan)))
            total = 0
            for t, ti in zip(plan, g.tensors):
                if ti.name != t["name"] or list(ti.ne) != list(t["ne"]) or ti.type_id != t["type_id"]:
                    raise PlanError("%s: tensor mismatch %s vs %s" % (path, ti.name, t["name"]))
                total += ti.nbytes
                t["out_offset"] = ti.abs_offset
            if total != res["tensor_bytes"]:
                raise PlanError("%s: tensor bytes %d != %d written"
                                % (path, total, res["tensor_bytes"]))
            log("verified header of %s: %d tensors, %s" % (path, len(g.tensors), human(total)))
        finally:
            g.close()

    # 2) per output tensor: bytes on disk == the source runs we planned
    for (path, plan, res) in outs:
        by_name = {r["name"]: r for r in res["tensors"]}
        for t in plan:
            if t["op"] == "copy":
                continue
            n = writer.compare_piece_to_output(path, t["out_offset"], t["piece"], chunk)
            report["bytes_compared"] += n
            by_name[t["name"]]["verified_bytes"] = n
            by_name[t["name"]]["out_offset"] = t["out_offset"]

    # 3) per transformed source: tiling, sha256, and the concat equality where the
    #    destinations are the source read straight through.
    groups = {}
    for (path, plan, res) in outs:
        for t in plan:
            if t["op"] == "copy":
                continue
            for src_name in set(r[3] for r in t["piece"].runs):
                run = next(r for r in t["piece"].runs if r[3] == src_name)
                key = owners.key(run, src_name)
                entry = groups.setdefault(key, {"g": owners.of_run(run), "outputs": []})
                if t["name"] not in [x[1]["name"] for x in entry["outputs"]]:
                    entry["outputs"].append((path, t))

    for (gpath, src_name) in sorted(groups):
        entry = groups[(gpath, src_name)]
        g = entry["g"]
        ti = g.by_name[src_name]
        shard = g.shards[ti.shard]
        lst = entry["outputs"]
        pieces = [t["piece"] for (_p, t) in lst]
        runs = _coverage(ti, pieces, owners, gpath)
        src_sha = writer.stream_sha256(ti, shard, chunk)
        mine = lambda run: run[3] == src_name and owners.of_run(run).shards[0].path == gpath
        exclusive = all(mine(r) for piece in pieces for r in piece.runs)

        def first_offset(item):
            return min(r[1] for r in item[1]["piece"].runs if mine(r))

        # concat the destinations in source-offset order, not plan order: the plan
        # follows the contract's tensor order, which is not the file's
        ordered = sorted(lst, key=first_offset) if exclusive else lst
        starts = [r[1] for (_p, t) in ordered for r in t["piece"].runs if mine(r)]
        in_source_order = all(a < b for a, b in zip(starts, starts[1:]))
        concat = hashlib.sha256()
        if exclusive:
            for (path, t) in ordered:
                fd = os.open(path, os.O_RDONLY)
                try:
                    sent = 0
                    while sent < t["piece"].nbytes():
                        b = os.pread(fd, min(chunk, t["piece"].nbytes() - sent),
                                     t["out_offset"] + sent)
                        concat.update(b)
                        sent += len(b)
                finally:
                    os.close(fd)
        rec = {"source": src_name, "source_path": gpath, "source_bytes": ti.nbytes,
               "source_sha256": src_sha,
               "destinations": [t["name"] for (_p, t) in lst],
               "destinations_in_source_order": [t["name"] for (_p, t) in ordered]
               if exclusive else None,
               "runs": runs, "tiles_source_exactly_once": True,
               "exclusive_source": exclusive,
               "concat_sha256_source_order": concat.hexdigest() if exclusive else None,
               "concat_matches_source": (concat.hexdigest() == src_sha) if exclusive else None,
               "destinations_contiguous_in_source_order": in_source_order}
        report["roundtrip"].append(rec)
        if exclusive and in_source_order and not rec["concat_matches_source"]:
            report["mismatches"] += 1
            log("  sha256 %s: source %s, concat %s MISMATCH"
                % (src_name, src_sha[:16], rec["concat_sha256_source_order"][:16]))
        else:
            log("  sha256 %s: %s, %d dest(s), %d run(s), %s"
                % (src_name, src_sha[:16], len(lst), runs,
                   "concat==source" if rec["concat_matches_source"] else
                   ("fused into " + rec["destinations"][0] if not exclusive
                    else "column-interleaved split (tiling proven)")))
    return report


# ------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Repack the Qwen4-35B-A3B GGUF for ntransformer")
    ap.add_argument("-i", "--input", required=True, help="any shard of the release GGUF")
    ap.add_argument("-o", "--out", help="output directory (engine.gguf, mtp.gguf, manifest.json)")
    ap.add_argument("--mtp", nargs="?", const="", default=None,
                    help="also write mtp.gguf; optional path to a standalone MTP GGUF "
                         "(default: the MTP block of --input)")
    ap.add_argument("--inspect", action="store_true", help="print the inventory, write nothing")
    ap.add_argument("--per-tensor", action="store_true", help="with --inspect: list every tensor")
    ap.add_argument("--ram-mb", type=int, default=1500, help="streaming buffer budget (default 1500)")
    ap.add_argument("--no-verify", action="store_true", help="skip the output re-read")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.inspect:
        return cmd_inspect(args.input, per_tensor=args.per_tensor)
    if not args.out:
        fail("--out is required unless --inspect")

    log = (lambda m: None) if args.quiet else (
        lambda m: sys.stderr.write("[%7.1fs] %s\n" % (time.time() - t0, m)))
    chunk = max(4 << 20, min(64 << 20, (args.ram_mb << 20) // 8))
    log("chunk %s (--ram-mb %d)" % (human(chunk), args.ram_mb))

    src = gguf_reader.GGUFFile.open(args.input)
    mtp_src = None
    try:
        log("source: %d shard(s), %d tensors, %s"
            % (len(src.shards), len(src.tensors), human(src.total_tensor_bytes())))
        cfg = inventory.load_config(src)
        inv = inventory.build_inventory(src, cfg)
        verdict, bad = inventory.variant_report(inv)
        log("source inventory: %d tensors, %d layers, variants %s"
            % (len(inv.tensors), cfg["n_layers"], verdict))
        if inv.errors:
            fail("source inventory is not loadable by the engine: " + "; ".join(inv.errors[:5]))
        mixed = {k: v for k, v in inv.variants.items() if v == "mixed"}
        if mixed:
            fail("source mixes layouts across layers (%s); refusing to guess" % mixed)
        for pair in ("attn_qkv", "experts_gate_up"):
            if inv.variants.get(pair) == "merged":
                fail("source has a merged %s; this tool splits qkv_gate, ssm_beta_alpha and "
                     "hc_*_down_inject only (a %s split is not wired)" % (pair, pair))

        move_mtp = args.mtp is not None
        mtp_block = None
        if move_mtp:
            if args.mtp:
                mtp_src = gguf_reader.GGUFFile.open(args.mtp)
                mtp_block = recipe.find_mtp_block(mtp_src, cfg)
                log("mtp source: %s, block %d, %s"
                    % (args.mtp, mtp_block, human(mtp_src.total_tensor_bytes())))
            else:
                mtp_src = src
                mtp_block = recipe.find_mtp_block(src, cfg)
                log("mtp source: block %d of %s" % (mtp_block, args.input))

        plan, notes = recipe.plan_trunk(src, cfg, mtp_block if move_mtp else None)
        for n in notes:
            log("trunk: " + n)
        mtp_plan = mtp_report = mtp_blockers = None
        if move_mtp:
            mtp_plan, mtp_report, mtp_blockers, mtp_notes = recipe.plan_mtp(mtp_src, cfg, mtp_block)
            for n in mtp_notes:
                log("mtp: " + n)
            if mtp_blockers:
                log("mtp: %d type blockers against the engine contract" % len(mtp_blockers))

        # ---- plan integrity: every source byte accounted for exactly once
        sources = [src] if mtp_src is None or mtp_src is src else [src, mtp_src]
        owners = Owners(sources)
        outs = list(plan) + list(mtp_plan or [])
        src_path = src.shards[0].path
        required = set()
        for ti in src.tensors:
            il, suffix = inventory.split_block_name(ti.name)
            replaced = move_mtp and mtp_src is not src and (il == mtp_block or "nextn." in suffix)
            if not replaced:
                required.add((src_path, ti.name))
        coverage = check_plan_coverage(owners, outs, required)
        log("plan: %d trunk + %d mtp tensors; %d source tensors tiled in %d runs; "
            "%d unused inputs"
            % (len(plan), len(mtp_plan or []), coverage["tensors_checked"], coverage["runs"],
               len(coverage["unused"])))

        os.makedirs(args.out, exist_ok=True)
        engine_path = os.path.join(args.out, "engine.gguf")
        engine_res = write_engine(src, plan, engine_path, chunk, log)
        mtp_path = mtp_res = None
        if move_mtp:
            mtp_path = os.path.join(args.out, "mtp.gguf")
            mtp_res = write_mtp(args.mtp or args.input, mtp_block, mtp_plan, mtp_path,
                                chunk, mtp_blockers, log)

        ctx = {"owners": owners,
               "engine": (engine_path, plan, engine_res),
               "mtp": (mtp_path, mtp_plan, mtp_res) if mtp_path else None}
        verify = None
        if not args.no_verify:
            log("verifying outputs (re-read + byte compare)")
            verify = verify_outputs(ctx, chunk, log)
            if verify["mismatches"]:
                fail("round-trip verification found %d mismatches" % verify["mismatches"])
            g = gguf_reader.GGUFFile.open(engine_path)
            try:
                cfg_e = inventory.load_config(g)
                inv_engine = inventory.build_inventory(g, cfg_e)
            finally:
                g.close()
            verdict_e, bad_e = inventory.variant_report(inv_engine)
            log("engine.gguf inventory: %d tensors, variant %s, %d errors, %d unexpected"
                % (len(inv_engine.tensors), verdict_e, len(inv_engine.errors),
                   len(inv_engine.unexpected)))
            if verdict_e != "separate" or inv_engine.errors:
                fail("engine.gguf does not inspect as all-Separate: %s %s"
                     % (verdict_e, inv_engine.errors[:3]))
            if mtp_path:
                g = gguf_reader.GGUFFile.open(mtp_path)
                try:
                    names = sorted(g.names())
                    want = sorted(w[0] for w in recipe.contract(cfg))
                    if names != want:
                        fail("mtp.gguf does not carry the contract tensor set: %s"
                             % sorted(set(want) ^ set(names)))
                    log("mtp.gguf: %d tensors, contract names match" % len(names))
                finally:
                    g.close()

        manifest = {
            "tool": TOOL,
            "version": VERSION,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inputs": [{"path": s.path, "bytes": s.file_size} for s in src.shards],
            "mtp_input": None if not move_mtp else {
                "path": args.mtp or args.input,
                "block": mtp_block,
                "standalone": bool(args.mtp),
                "tensor_bytes": mtp_src.total_tensor_bytes(),
            },
            "alignment": src.alignment,
            "source_tensor_bytes": src.total_tensor_bytes(),
            "engine": {"path": engine_path, "file_bytes": engine_res["file_size"],
                       "tensor_bytes": engine_res["tensor_bytes"],
                       "tensors": engine_res["tensors"]},
            "mtp": None if not move_mtp else {
                "path": mtp_path, "file_bytes": mtp_res["file_size"],
                "tensor_bytes": mtp_res["tensor_bytes"],
                "contract": mtp_report, "type_blockers": mtp_blockers,
                "tensors": mtp_res["tensors"],
            },
            "accounting": {
                "source_tensors_tiled": coverage["tensors_checked"],
                "runs": coverage["runs"],
                "unused_inputs": coverage["unused"],
                "engine_plus_mtp_bytes": engine_res["tensor_bytes"] +
                ((mtp_res["tensor_bytes"]) if mtp_res else 0),
            },
            "verification": verify,
            "blockers": list(mtp_blockers or []),
        }
        man_path = os.path.join(args.out, "manifest.json")
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=1, sort_keys=False)
            f.write("\n")
        log("manifest: %s" % man_path)

        elapsed = time.time() - t0
        print("done in %.1fs: engine.gguf %s, mtp.gguf %s, %d type blockers"
              % (elapsed, human(engine_res["file_size"]),
                 human(mtp_res["file_size"]) if mtp_res else "-", len(mtp_blockers or [])))
        return 0
    finally:
        src.close()
        if mtp_src is not None and mtp_src is not src:
            mtp_src.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (PlanError, GGUFError, inventory.ConfigError, ggml_types.GGMLTypeError) as e:
        sys.stderr.write("q4x_repack: REFUSED: %s\n" % e)
        sys.exit(2)
