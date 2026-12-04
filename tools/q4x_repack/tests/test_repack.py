#!/usr/bin/env python3
"""Tests for tools/q4x_repack. Run: python3 tools/q4x_repack/tests/test_repack.py -v

The fixtures (tests/synth.py) carry a second, independent GGUF encoder, so the
reader and writer under test are not grading themselves.
"""

import json
import os
import sys
import shutil
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "q4x_repack")
sys.path.insert(0, PKG)
sys.path.insert(0, HERE)

import ggml_types          # noqa: E402
import gguf_reader         # noqa: E402
import inventory           # noqa: E402
import writer              # noqa: E402
import cli                 # noqa: E402
import synth               # noqa: E402


def rows(vals, width, r0, r1):
    return vals[r0 * width:r1 * width]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="q4x_repack_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cli(self, argv):
        import contextlib
        import io
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                return cli.main(argv), buf.getvalue()
        except SystemExit as e:
            return e.code, None

    def dequant(self, g, name):
        ti = g.tensor(name)
        raw = g.shards[ti.shard].read(ti.abs_offset, ti.nbytes)
        return ggml_types.dequant(ti.type_id, raw, ti.n_elements)


class TestTrunkSplits(Base):
    def build(self):
        g = synth.Geometry()
        src = os.path.join(self.tmp, "src.gguf")
        g.write(src, layer_types={2: "Q4_K"})
        out = os.path.join(self.tmp, "engine_out")
        code, _ = self.run_cli(["-i", src, "-o", out, "--quiet"])
        self.assertEqual(code, 0, "repack failed")
        return g, src, out

    def test_inspect_source_is_merged(self):
        g = synth.Geometry()
        src = os.path.join(self.tmp, "src.gguf")
        g.write(src)
        import io
        buf = io.StringIO()
        code = cli.cmd_inspect(src, out=buf)
        text = buf.getvalue()
        self.assertEqual(code, 0, text)
        self.assertIn("gdn_qkv_gate=merged", text)
        self.assertIn("hc_down_inject=merged", text)
        self.assertIn("attn_qkv=separate", text)
        self.assertIn("verdict: mixed", text)

    def test_output_inspects_all_separate(self):
        g, src, out = self.build()
        import io
        buf = io.StringIO()
        code = cli.cmd_inspect(os.path.join(out, "engine.gguf"), out=buf)
        text = buf.getvalue()
        self.assertEqual(code, 0, text)
        self.assertIn("verdict: separate", text)
        for v in ("gdn_qkv_gate=separate", "gdn_beta_alpha=separate", "attn_qkv=separate",
                  "experts_gate_up=separate", "hc_down_inject=separate"):
            self.assertIn(v, text)

    def test_split_rows_dequantize_exactly_q8_0(self):
        g, src, out = self.build()
        s = gguf_reader.GGUFFile.open(src)
        o = gguf_reader.GGUFFile.open(os.path.join(out, "engine.gguf"))
        try:
            H = g.H
            sq = self.dequant(s, "blk.0.attn_qkv_gate.weight")
            q = self.dequant(o, "blk.0.attn_qkv.weight")
            gate = self.dequant(o, "blk.0.attn_gate.weight")
            self.assertEqual(len(q), H * g.qkv_rows)
            self.assertEqual(len(gate), H * g.gate_rows)
            # every row identical to the source row at the same index
            self.assertEqual(q, sq[:H * g.qkv_rows])
            self.assertEqual(gate, sq[H * g.qkv_rows:])
            # and a row that moved is not the row it replaced
            self.assertNotEqual(gate[:H], q[:H])
            sb = self.dequant(o, "blk.0.ssm_beta.weight")
            sa = self.dequant(o, "blk.0.ssm_alpha.weight")
            sba = self.dequant(s, "blk.0.ssm_beta_alpha.weight")
            self.assertEqual(sb + sa, sba)
            self.assertEqual(sb, rows(sba, H, 0, g.dt))
            self.assertEqual(sa, rows(sba, H, g.dt, 2 * g.dt))
        finally:
            s.close()
            o.close()

    def test_split_rows_dequantize_exactly_q4_k(self):
        g, src, out = self.build()
        s = gguf_reader.GGUFFile.open(src)
        o = gguf_reader.GGUFFile.open(os.path.join(out, "engine.gguf"))
        try:
            H = g.H
            self.assertEqual(s.tensor("blk.2.attn_qkv_gate.weight").type_id,
                             ggml_types.type_id("Q4_K"))
            sq = self.dequant(s, "blk.2.attn_qkv_gate.weight")
            q = self.dequant(o, "blk.2.attn_qkv.weight")
            gate = self.dequant(o, "blk.2.attn_gate.weight")
            self.assertEqual(q + gate, sq)
            self.assertEqual(gate, rows(sq, H, g.qkv_rows, g.qkv_rows + g.gate_rows))
            sb = self.dequant(o, "blk.2.ssm_beta.weight")
            sa = self.dequant(o, "blk.2.ssm_alpha.weight")
            self.assertEqual(sb + sa, self.dequant(s, "blk.2.ssm_beta_alpha.weight"))
        finally:
            s.close()
            o.close()

    def test_hyper_connection_down_inject_split(self):
        g, src, out = self.build()
        s = gguf_reader.GGUFFile.open(src)
        o = gguf_reader.GGUFFile.open(os.path.join(out, "engine.gguf"))
        try:
            HD, lr, hc = g.HD, g.hc_lr, g.hc
            full = self.dequant(s, "blk.1.hc_attn_down_inject.weight")
            down = self.dequant(o, "blk.1.hc_attn_down.weight")
            inj = self.dequant(o, "blk.1.hc_attn_inject.weight")
            self.assertEqual(down + inj, full)
            self.assertEqual(down, rows(full, HD, 0, lr))
            self.assertEqual(inj, rows(full, HD, lr, lr + hc))
        finally:
            s.close()
            o.close()

    def test_manifest_and_accounting(self):
        g, src, out = self.build()
        man = json.load(open(os.path.join(out, "manifest.json")))
        self.assertEqual(man["accounting"]["engine_plus_mtp_bytes"], man["source_tensor_bytes"])
        self.assertEqual(man["accounting"]["source_tensors_tiled"], 100)
        self.assertEqual(man["accounting"]["unused_inputs"], [])
        names = {t["name"] for t in man["engine"]["tensors"]}
        self.assertIn("blk.0.attn_qkv.weight", names)
        self.assertIn("blk.0.attn_gate.weight", names)
        self.assertNotIn("blk.0.attn_qkv_gate.weight", names)
        rt = {e["source"]: e for e in man["verification"]["roundtrip"]}
        e = rt["blk.0.attn_qkv_gate.weight"]
        self.assertTrue(e["tiles_source_exactly_once"])
        self.assertTrue(e["destinations_contiguous_in_source_order"])
        self.assertTrue(e["concat_matches_source"],
                        "sha256(source) must equal sha256(concatenation of destinations)")
        self.assertEqual(man["verification"]["mismatches"], 0)
        for t in man["engine"]["tensors"]:
            self.assertEqual(len(t["sha256"]), 64)
            self.assertEqual(t["bytes"], ggml_types.nbytes(t["type_id"], t["ne"]))


class TestMtp(Base):
    def build(self):
        g = synth.Geometry()
        src = os.path.join(self.tmp, "src.gguf")
        g.write(src, layer_types={2: "Q4_K"})
        out = os.path.join(self.tmp, "with_mtp")
        code, _ = self.run_cli(["-i", src, "-o", out, "--mtp", "--quiet"])
        self.assertEqual(code, 0, "repack with --mtp failed")
        return g, src, out

    def test_contract_names_and_shapes(self):
        g, src, out = self.build()
        man = json.load(open(os.path.join(out, "manifest.json")))
        plan = {t["name"]: t for t in man["mtp"]["contract"]}
        want = {n: ne for (n, _t, ne) in __import__("recipe").contract(
            inventory.load_config(gguf_reader.GGUFFile.open(src)))}
        self.assertEqual(sorted(plan), sorted(want))
        h = gguf_reader.GGUFFile.open(os.path.join(out, "mtp.gguf"))
        try:
            self.assertEqual(h.kv_str("general.architecture"), "qwen4exp-mtp")
            self.assertEqual(sorted(h.names()), sorted(want))
            for name, ne in want.items():
                self.assertEqual(list(h.tensor(name).ne), list(ne), name)
        finally:
            h.close()

    def test_expert_gate_up_fusion(self):
        g, src, out = self.build()
        s = gguf_reader.GGUFFile.open(src)
        h = gguf_reader.GGUFFile.open(os.path.join(out, "mtp.gguf"))
        try:
            H, FF, E = g.H, g.ff, g.E
            gate = self.dequant(s, "blk.%d.ffn_gate_exps.weight" % g.trunk)
            up = self.dequant(s, "blk.%d.ffn_up_exps.weight" % g.trunk)
            fused = self.dequant(h, "mtp.layers.0.mlp.experts.gate_up_proj")
            self.assertEqual(len(fused), H * 2 * FF * E)
            eb = H * 2 * FF
            gb = H * FF
            for e in range(E):
                got = fused[e * eb:(e + 1) * eb]
                self.assertEqual(got[:gb], gate[e * gb:(e + 1) * gb], "expert %d gate rows" % e)
                self.assertEqual(got[gb:], up[e * gb:(e + 1) * gb], "expert %d up rows" % e)
        finally:
            s.close()
            h.close()

    def test_eh_proj_and_indexer_fusion(self):
        g, src, out = self.build()
        s = gguf_reader.GGUFFile.open(src)
        h = gguf_reader.GGUFFile.open(os.path.join(out, "mtp.gguf"))
        try:
            H = g.H
            eh = self.dequant(s, "blk.%d.nextn.eh_proj.weight" % g.trunk)
            fe = self.dequant(h, "mtp.fc_embedding.weight")
            fh = self.dequant(h, "mtp.fc_hidden.weight")
            self.assertEqual(fe, [v for r in range(H) for v in eh[r * 2 * H:r * 2 * H + H]])
            self.assertEqual(fh, [v for r in range(H) for v in eh[r * 2 * H + H:(r + 1) * 2 * H]])
            iq = self.dequant(s, "blk.%d.indexer.q_proj.weight" % g.trunk)
            ik = self.dequant(s, "blk.%d.indexer.k_proj.weight" % g.trunk)
            fused = self.dequant(h, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight")
            self.assertEqual(len(fused), H * (g.idx_head * g.idx_dim + g.idx_dim))
            self.assertEqual(fused[:H * 2 * g.idx_dim], iq)
            self.assertEqual(fused[H * 2 * g.idx_dim:], ik)
        finally:
            s.close()
            h.close()

    def test_type_blockers_reported(self):
        g, src, out = self.build()
        man = json.load(open(os.path.join(out, "manifest.json")))
        blockers = {b["tensor"]: b for b in man["blockers"]}
        b = blockers["mtp.layers.0.mlp.experts.gate_up_proj"]
        self.assertEqual(b["source_type"], "Q4_K")
        self.assertEqual(b["contract_type"], "Q2_0")
        self.assertEqual(blockers["mtp.fc_embedding.weight"]["source_type"], "Q5_K")
        self.assertEqual(blockers["mtp.fc_embedding.weight"]["contract_type"], "BF16")
        # F32 where the contract says F32 is not a blocker
        self.assertNotIn("mtp.pre_fc_norm_embedding.weight", blockers)

    def test_engine_file_drops_mtp_block(self):
        g, src, out = self.build()
        e = gguf_reader.GGUFFile.open(os.path.join(out, "engine.gguf"))
        try:
            for name in e.names():
                self.assertFalse(name.startswith("blk.%d." % g.trunk), name)
        finally:
            e.close()

    def test_bytes_accounting_with_mtp(self):
        g, src, out = self.build()
        man = json.load(open(os.path.join(out, "manifest.json")))
        total = man["engine"]["tensor_bytes"] + man["mtp"]["tensor_bytes"]
        self.assertEqual(total, man["source_tensor_bytes"])
        self.assertEqual(man["accounting"]["engine_plus_mtp_bytes"], total)

    def test_standalone_mtp_source(self):
        g = synth.Geometry()
        src = os.path.join(self.tmp, "src.gguf")
        head = os.path.join(self.tmp, "head.gguf")
        g.write(src, layer_types={2: "Q4_K"})
        g.write(head, layer_types={2: "Q4_K"})
        out = os.path.join(self.tmp, "split_inputs")
        code, _ = self.run_cli(["-i", src, "-o", out, "--mtp", head, "--quiet"])
        self.assertEqual(code, 0)
        man = json.load(open(os.path.join(out, "manifest.json")))
        self.assertTrue(man["mtp_input"]["standalone"])
        self.assertEqual(man["mtp_input"]["block"], g.trunk)
        # the head file's own trunk tensors are not consumed, and the model's MTP
        # block is replaced by the head file: both are reported, neither is a bug
        unused = {(u["path"], u["tensor"]) for u in man["accounting"]["unused_inputs"]}
        self.assertIn((head, "token_embd.weight"), unused)
        self.assertIn((src, "blk.%d.nextn.eh_proj.weight" % g.trunk), unused)
        self.assertNotIn((head, "blk.%d.nextn.eh_proj.weight" % g.trunk), unused)
        self.assertNotIn((head, "blk.%d.ffn_gate_exps.weight" % g.trunk), unused)
        # and the trunk still comes from the model file, MTP from the head file
        e = gguf_reader.GGUFFile.open(os.path.join(out, "engine.gguf"))
        try:
            names = set(e.names())
            self.assertIn("blk.0.attn_qkv.weight", names)
            self.assertNotIn("blk.%d.attn_q.weight" % g.trunk, names)
        finally:
            e.close()
        h = gguf_reader.GGUFFile.open(os.path.join(out, "mtp.gguf"))
        try:
            self.assertEqual(h.kv_str("q4x.repack.source"), head)
        finally:
            h.close()


class TestDequant(Base):
    """The reference dequantizers, against the block layout the fixture writes.

    The layout follows ggml/src/ggml-quants.c: for K-quants the scale codes are
    the 12-byte get_scale_min_k4 packing, ql advances by 32 bytes per 64
    elements, and Q5_K's qh stays at 32 bytes while the high-bit mask shifts by
    two bits per 64-element group.
    """

    def test_q8_0(self):
        data = synth.q8_0_block(3)
        got = ggml_types.dequant(ggml_types.type_id("Q8_0"), data, 32)
        want = [((3 * 37 + j * 11 + 3) % 255) - 127 for j in range(32)]
        self.assertEqual(got, want)

    def test_q4_k(self):
        data = synth.q4_k_block(5)
        got = ggml_types.dequant(ggml_types.type_id("Q4_K"), data, 256)
        qs = data[16:144]
        want = []
        for c in range(4):
            for l in range(32):
                want.append(qs[c * 32 + l] & 0xF)
            for l in range(32):
                want.append(qs[c * 32 + l] >> 4)
        self.assertEqual(got, want)

    def test_q5_k(self):
        data = synth.q5_k_block(7)
        got = ggml_types.dequant(ggml_types.type_id("Q5_K"), data, 256)
        qh = data[16:48]
        qs = data[48:176]
        want = []
        for c in range(4):
            for l in range(32):
                want.append((qs[c * 32 + l] & 0xF) + (16 if qh[l] & (1 << (2 * c)) else 0))
            for l in range(32):
                want.append((qs[c * 32 + l] >> 4) + (16 if qh[l] & (2 << (2 * c)) else 0))
        self.assertEqual(got, want)


class TestRejection(Base):
    def test_misaligned_boundary_is_refused(self):
        # 1 k head, 1 v head of width 1: qkv_rows = 3 rows of 64 elements = 192
        # elements, not a multiple of the 256-element Q4_K block.
        g = synth.Geometry(hidden=64, hc_mult=2, hc_lr=2, state=1, group=1, dt_rank=1,
                           n_head=1, n_head_kv=1, head_dim=1, idx_head=1, idx_dim=1,
                           idx_top_k=2, ff=1, fs=1, experts=1, used=1, vocab=8,
                           trunk=2, mtp=False)
        src = os.path.join(self.tmp, "bad.gguf")
        g.write(src, layer_types={0: "Q4_K", 1: "Q8_0"})
        out = os.path.join(self.tmp, "bad_out")
        try:
            cli.main(["-i", src, "-o", out, "--quiet"])
            self.fail("repack accepted a boundary that is not on a quantisation block")
        except SystemExit as e:
            self.assertEqual(e.code, 2)
        except writer.PlanError as e:
            self.assertIn("not a multiple", str(e))
        self.assertFalse(os.path.exists(os.path.join(out, "engine.gguf")))

    def test_boundary_helper(self):
        ti = gguf_reader.TensorInfo("t", (128, 384), ggml_types.type_id("Q4_K"), 0, 0,
                                    ggml_types.nbytes(ggml_types.type_id("Q4_K"), (128, 384)))

        class FakeShard(object):
            pass

        with self.assertRaises(writer.BoundaryError):
            writer.axis_piece(ti, FakeShard(), 1, 101, 384)
        p = writer.axis_piece(ti, FakeShard(), 1, 0, 64)
        self.assertEqual(p.nbytes(), 128 * 64 // 256 * 144)


class TestReader(Base):
    def test_header_roundtrip(self):
        g = synth.Geometry()
        src = os.path.join(self.tmp, "src.gguf")
        g.write(src)
        f = gguf_reader.GGUFFile.open(src)
        try:
            self.assertEqual(f.kv_str("general.architecture"), "qwen4exp")
            self.assertEqual(f.kv_int("qwen4exp.block_count"), g.n_all)
            self.assertEqual(f.kv_counts["tokenizer.ggml.tokens"], g.vocab)
            cfg = inventory.load_config(f)
            self.assertEqual(cfg["n_layers"], g.trunk)
            self.assertEqual(cfg["n_nextn"], 1)
            self.assertEqual(cfg["gdn_conv_dim"], g.conv_dim)
            inv = inventory.build_inventory(f, cfg)
            self.assertFalse(inv.errors, inv.errors)
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
