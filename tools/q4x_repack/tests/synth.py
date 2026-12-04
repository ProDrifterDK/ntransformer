"""Synthetic GGUF v3 fixtures for the q4x_repack tests.

The encoder here is written from the spec (unsigned 64-bit lengths, ne in ggml
order, 32-byte data alignment) and shares no code with q4x_repack/writer.py, so
the reader is tested against a second implementation rather than itself.

Quantised blocks are built with d=1, dmin=0 and scale codes of 1/0, so a
reference dequantizer turns them into the raw integer codes: a split that moves
rows is immediately visible as wrong values.
"""

import os
import struct

# ---------------------------------------------------------------- block makers


def q8_0_block(seed):
    qs = bytes(((seed * 37 + j * 11 + 3) % 255) - 127 & 0xFF for j in range(32))
    return struct.pack("<e", 1.0) + qs


def _scales_all_one():
    # get_scale_min_k4: j<4 -> d=q[j]&63, m=q[j+4]&63; j>=4 -> low/high nibbles
    return bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])


def q4_k_block(seed):
    qs = bytes((((seed * 13 + i * 5) & 0xF) | (((seed * 7 + i * 3) & 0xF) << 4)) & 0xFF
               for i in range(128))
    return struct.pack("<ee", 1.0, 0.0) + _scales_all_one() + qs


def q5_k_block(seed):
    qh = bytes((((seed * 5 + i * 9) & 0x1F) | (((seed * 11 + i) & 0x1F) << 3)) & 0xFF
               for i in range(32))
    qs = bytes((((seed * 3 + i * 7) & 0xF) | (((seed * 9 + i) & 0xF) << 4)) & 0xFF
               for i in range(128))
    return struct.pack("<ee", 1.0, 0.0) + _scales_all_one() + qh + qs


def f32(values):
    return struct.pack("<%df" % len(values), *values)


BLOCK = {
    "Q8_0": (32, 34, q8_0_block),
    "Q4_K": (256, 144, q4_k_block),
    "Q5_K": (256, 176, q5_k_block),
    "F32": (1, 4, None),
}


def tensor_data(type_name, ne, seed=0):
    n = 1
    for d in ne:
        n *= d
    if type_name == "F32":
        return f32([((seed + i) % 17) * 0.25 for i in range(n)])
    blk, size, fn = BLOCK[type_name]
    assert n % blk == 0, (type_name, ne, n)
    out = bytearray()
    for b in range(n // blk):
        out += fn(seed + b)
    assert len(out) == n // blk * size
    return bytes(out)


# ------------------------------------------------------------------ GGUF writer

T_UINT32, T_INT32, T_FLOAT32, T_STRING, T_ARRAY, T_UINT64 = 4, 5, 6, 8, 9, 10
_ELEM = {T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_UINT64: "<Q"}


def s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v):
    return s(k) + struct.pack("<I", T_UINT32) + struct.pack("<I", v)


def kv_i32(k, v):
    return s(k) + struct.pack("<I", T_INT32) + struct.pack("<i", v)


def kv_f32(k, v):
    return s(k) + struct.pack("<I", T_FLOAT32) + struct.pack("<f", v)


def kv_str(k, v):
    return s(k) + struct.pack("<I", T_STRING) + s(v)


def kv_arr_i32(k, vals):
    out = s(k) + struct.pack("<I", T_ARRAY) + struct.pack("<I", T_INT32) + struct.pack("<Q", len(vals))
    for v in vals:
        out += struct.pack("<i", v)
    return out


def kv_arr_str(k, vals):
    out = s(k) + struct.pack("<I", T_ARRAY) + struct.pack("<I", T_STRING) + struct.pack("<Q", len(vals))
    for v in vals:
        out += s(v)
    return out


def write_gguf(path, kvs, tensors, alignment=32):
    """tensors: list of (name, ne, type_id, data_bytes)."""
    off = 0
    infos = []
    for (name, ne, type_id, data) in tensors:
        off = (off + alignment - 1) & ~(alignment - 1)
        infos.append((name, ne, type_id, off, data))
        off += len(data)
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(infos)) + struct.pack("<Q", len(kvs))
    header += b"".join(kvs)
    for (name, ne, type_id, toff, _d) in infos:
        header += s(name) + struct.pack("<I", len(ne))
        for d in ne:
            header += struct.pack("<Q", d)
        header += struct.pack("<I", type_id) + struct.pack("<Q", toff)
    data_offset = (len(header) + alignment - 1) & ~(alignment - 1)
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\0" * (data_offset - len(header)))
        pos = 0
        for (name, ne, type_id, toff, data) in infos:
            if toff > pos:
                f.write(b"\0" * (toff - pos))
                pos = toff
            assert toff == pos
            f.write(data)
            pos += len(data)
    return path


# -------------------------------------------------------------------- geometry

TYPE_IDS = {"F32": 0, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13}


class Geometry(object):
    """A tiny qwen4exp shape that satisfies load_config/inventory and the MTP contract."""

    def __init__(self, hidden=256, hc_mult=2, hc_lr=8, state=8, group=4, dt_rank=8,
                 n_head=4, n_head_kv=2, head_dim=8, idx_head=2, idx_dim=4, idx_top_k=8,
                 ff=64, fs=32, experts=4, used=2, vocab=32, trunk=3, mtp=True):
        self.H = hidden
        self.hc = hc_mult
        self.hc_lr = hc_lr
        self.HD = hc_mult * hidden
        self.state = state
        self.group = group
        self.dt = dt_rank
        self.key_dim = state * group
        self.value_dim = state * dt_rank
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.D = head_dim
        self.NQ = n_head * head_dim
        self.NKV = n_head_kv * head_dim
        self.idx_head = idx_head
        self.idx_dim = idx_dim
        self.idx_top_k = idx_top_k
        self.ff = ff
        self.fs = fs
        self.E = experts
        self.used = used
        self.vocab = vocab
        self.trunk = trunk
        self.mtp = mtp
        self.n_all = trunk + (1 if mtp else 0)
        self.recr = [1 if (i % 2 == 0) else 0 for i in range(trunk)] + ([0] if mtp else [])
        # the even trunk layers are gated DeltaNet, the odd ones full attention
        self.qkv_rows = 2 * self.key_dim + self.value_dim
        self.gate_rows = self.value_dim

    def kvs(self):
        a = "qwen4exp."
        kv = [
            kv_str("general.architecture", "qwen4exp"),
            kv_u32("general.alignment", 32),
            kv_u32(a + "block_count", self.n_all),
            kv_u32(a + "nextn_predict_layers", 1 if self.mtp else 0),
            kv_u32(a + "embedding_length", self.H),
            kv_u32(a + "context_length", 4096),
            kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32(a + "attention.head_count", self.n_head),
            kv_u32(a + "attention.head_count_kv", self.n_head_kv),
            kv_u32(a + "attention.key_length", self.D),
            kv_u32(a + "attention.value_length", self.D),
            kv_arr_i32(a + "attention.recurrent_layers", self.recr),
            kv_u32(a + "full_attention_interval", 2),
            kv_u32(a + "rope.dimension_count", 8),
            kv_f32(a + "rope.freq_base", 10000.0),
            kv_arr_i32(a + "rope.dimension_sections", [8, 0, 0, 0]),
            kv_u32(a + "ssm.conv_kernel", 4),
            kv_u32(a + "ssm.inner_size", self.value_dim),
            kv_u32(a + "ssm.state_size", self.state),
            kv_u32(a + "ssm.time_step_rank", self.dt),
            kv_u32(a + "ssm.group_count", self.group),
            kv_u32(a + "hyper_connection.count", self.hc),
            kv_u32(a + "hyper_connection.low_rank", self.hc_lr),
            kv_u32(a + "attention.indexer.head_count", self.idx_head),
            kv_u32(a + "attention.indexer.key_length", self.idx_dim),
            kv_u32(a + "attention.indexer.top_k", self.idx_top_k),
            kv_arr_i32(a + "attention.compress_ratios",
                       [2 if r == 0 else 0 for r in self.recr]),
            kv_u32(a + "expert_count", self.E),
            kv_u32(a + "expert_used_count", self.used),
            kv_u32(a + "expert_feed_forward_length", self.ff),
            kv_u32(a + "expert_shared_feed_forward_length", self.fs),
            kv_arr_str("tokenizer.ggml.tokens", ["t%d" % i for i in range(self.vocab)]),
        ]
        return kv

    # -- tensor inventory -----------------------------------------------------
    def tensors(self, layer_types=None):
        """layer_types: optional dict il -> per-tensor type override name."""
        H, HD, ff, fs, E, D = self.H, self.HD, self.ff, self.fs, self.E, self.D
        T = []
        lt = layer_types or {}

        def add(name, ne, typ, seed):
            # keep the fixture valid for small geometries: fall back to a type
            # whose block divides the element count (a real GGUF cannot carry a
            # Q4_K tensor of 64 elements either)
            n = 1
            for d in ne:
                n *= d
            if n % BLOCK[typ][0]:
                typ = "Q8_0" if n % 32 == 0 else "F32"
            T.append((name, tuple(ne), TYPE_IDS[typ], tensor_data(typ, ne, seed)))

        add("token_embd.weight", (H, self.vocab), "Q8_0", 1)
        add("output_hc_norm.weight", (HD,), "F32", 2)
        add("output_hc_down.weight", (HD, self.hc_lr), "Q8_0", 3)
        add("output_hc_up.weight", (self.hc_lr, HD), "Q8_0", 4)

        for il in range(self.trunk):
            k = 100 * (il + 1)
            add("blk.%d.hc_attn_norm.weight" % il, (H, self.hc), "F32", k + 1)
            add("blk.%d.hc_attn_up.weight" % il, (self.hc_lr, HD), "Q8_0", k + 2)
            add("blk.%d.hc_attn_down_inject.weight" % il, (HD, self.hc_lr + self.hc), "Q8_0", k + 3)
            add("blk.%d.hc_ffn_norm.weight" % il, (H, self.hc), "F32", k + 4)
            add("blk.%d.hc_ffn_up.weight" % il, (self.hc_lr, HD), "Q8_0", k + 5)
            add("blk.%d.hc_ffn_down_inject.weight" % il, (HD, self.hc_lr + self.hc), "Q8_0", k + 6)
            add("blk.%d.ffn_gate_inp.weight" % il, (H, E), "F32", k + 7)
            add("blk.%d.ffn_gate_inp_shexp.weight" % il, (H,), "F32", k + 8)
            add("blk.%d.ffn_gate_shexp.weight" % il, (H, fs), "Q8_0", k + 9)
            add("blk.%d.ffn_up_shexp.weight" % il, (H, fs), "Q8_0", k + 10)
            add("blk.%d.ffn_down_shexp.weight" % il, (fs, H), "Q8_0", k + 11)
            add("blk.%d.ffn_gate_exps.weight" % il, (H, ff, E), "Q4_K", k + 12)
            add("blk.%d.ffn_up_exps.weight" % il, (H, ff, E), "Q4_K", k + 13)
            add("blk.%d.ffn_down_exps.weight" % il, (ff, H, E), "Q4_K", k + 14)
            if self.recr[il]:
                add("blk.%d.ssm_conv1d.weight" % il, (4, self.conv_dim), "F32", k + 20)
                add("blk.%d.ssm_dt.bias" % il, (self.dt,), "F32", k + 21)
                add("blk.%d.ssm_a" % il, (self.dt,), "F32", k + 22)
                add("blk.%d.ssm_norm.weight" % il, (self.state,), "F32", k + 23)
                add("blk.%d.ssm_out.weight" % il, (self.value_dim, H), "Q8_0", k + 24)
                add("blk.%d.attn_qkv_gate.weight" % il, (H, self.qkv_rows + self.gate_rows),
                    lt.get(il, "Q8_0"), k + 25)
                add("blk.%d.ssm_beta_alpha.weight" % il, (H, 2 * self.dt),
                    lt.get(il, "Q8_0"), k + 26)
            else:
                add("blk.%d.attn_q.weight" % il, (H, 2 * self.NQ), "Q8_0", k + 30)
                add("blk.%d.attn_k.weight" % il, (H, self.NKV), "Q8_0", k + 31)
                add("blk.%d.attn_v.weight" % il, (H, self.NKV), "Q8_0", k + 32)
                add("blk.%d.attn_output.weight" % il, (self.NQ, H), "Q8_0", k + 33)
                add("blk.%d.attn_q_norm.weight" % il, (D,), "F32", k + 34)
                add("blk.%d.attn_k_norm.weight" % il, (D,), "F32", k + 35)
                add("blk.%d.indexer.q_proj.weight" % il, (H, self.idx_head * self.idx_dim),
                    "Q8_0", k + 36)
                add("blk.%d.indexer.k_proj.weight" % il, (H, self.idx_dim), "Q8_0", k + 37)
                add("blk.%d.indexer.q_norm.weight" % il, (self.idx_dim,), "F32", k + 38)
                add("blk.%d.indexer.k_norm.weight" % il, (self.idx_dim,), "F32", k + 39)

        if self.mtp:
            il = self.trunk
            k = 5000
            add("blk.%d.nextn.eh_proj.weight" % il, (2 * H, H), "Q5_K", k + 1)
            add("blk.%d.nextn.enorm.weight" % il, (H,), "F32", k + 2)
            add("blk.%d.nextn.hnorm.weight" % il, (HD,), "F32", k + 3)
            add("blk.%d.nextn.hc_head_norm.weight" % il, (HD,), "F32", k + 4)
            add("blk.%d.nextn.hc_head_down.weight" % il, (HD, self.hc_lr), "Q5_K", k + 5)
            add("blk.%d.nextn.hc_head_up.weight" % il, (self.hc_lr, HD), "Q5_K", k + 6)
            for side in ("attn", "ffn"):
                add("blk.%d.hc_%s_down_inject.weight" % (il, side),
                    (HD, self.hc_lr + self.hc), "Q5_K", k + 10)
                add("blk.%d.hc_%s_norm.weight" % (il, side), (HD,), "F32", k + 11)
                add("blk.%d.hc_%s_up.weight" % (il, side), (self.hc_lr, HD), "Q5_K", k + 12)
            add("blk.%d.ffn_gate_inp.weight" % il, (H, E), "F32", k + 20)
            add("blk.%d.ffn_gate_inp_shexp.weight" % il, (H, 1), "F32", k + 21)
            add("blk.%d.ffn_gate_shexp.weight" % il, (H, fs), "Q5_K", k + 22)
            add("blk.%d.ffn_up_shexp.weight" % il, (H, fs), "Q5_K", k + 23)
            add("blk.%d.ffn_down_shexp.weight" % il, (fs, H), "Q5_K", k + 24)
            add("blk.%d.ffn_gate_exps.weight" % il, (H, ff, E), "Q4_K", k + 25)
            add("blk.%d.ffn_up_exps.weight" % il, (H, ff, E), "Q4_K", k + 26)
            add("blk.%d.ffn_down_exps.weight" % il, (ff, H, E), "Q4_K", k + 27)
            add("blk.%d.attn_q.weight" % il, (H, 2 * self.NQ), "Q5_K", k + 30)
            add("blk.%d.attn_k.weight" % il, (H, self.NKV), "Q5_K", k + 31)
            add("blk.%d.attn_v.weight" % il, (H, self.NKV), "Q5_K", k + 32)
            add("blk.%d.attn_output.weight" % il, (self.NQ, H), "Q5_K", k + 33)
            add("blk.%d.attn_q_norm.weight" % il, (D,), "F32", k + 34)
            add("blk.%d.attn_k_norm.weight" % il, (D,), "F32", k + 35)
            add("blk.%d.indexer.q_proj.weight" % il, (H, self.idx_head * self.idx_dim), "Q5_K", k + 36)
            add("blk.%d.indexer.k_proj.weight" % il, (H, self.idx_dim), "Q5_K", k + 37)
            add("blk.%d.indexer.q_norm.weight" % il, (self.idx_dim,), "F32", k + 38)
            add("blk.%d.indexer.k_norm.weight" % il, (self.idx_dim,), "F32", k + 39)
        return T

    def write(self, path, layer_types=None):
        return write_gguf(path, self.kvs(), self.tensors(layer_types))
