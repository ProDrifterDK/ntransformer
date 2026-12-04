#!/usr/bin/env python3
"""End-to-end test of `ntransformer --validate-gguf` on synthetic qwen4exp GGUFs.

Builds a small GGUF in the *engine* layout (Separate projections, separate hc down+inject, no MTP
block) that satisfies Config + check_config_dims + the forward's tensor contract, runs the real
binary on it, and then breaks exactly one thing at a time:

  clean      -> exit 0, JSON status ok, no issue lists
  missing    -> exit 1, the dropped tensor is the only `missing` entry
  shape      -> exit 1, the widened tensor is the only `shape_mismatch` entry
  type       -> exit 1, the retyped tensor is the only `type_mismatch` entry
  unexpected -> exit 1, the extra tensor is the only `unexpected` entry
  merged     -> exit 1, missing ssm_beta/ssm_alpha with the merged-layout note + unexpected
                ssm_beta_alpha

The run also writes <build>/validate_e2e/artifact.json, a repeatable record of the cases.
No GPU is touched: the validator never initialises a device. Exit 77 skips when the binary is
missing (a build without the engine).

Usage: test_validate_gguf_e2e.py <path to ntransformer> <build dir>
"""

import json
import os
import struct
import subprocess
import sys

T_UINT32, T_INT32, T_FLOAT32, T_STRING, T_ARRAY = 4, 5, 6, 8, 9
TYPE_IDS = {"F32": 0, "Q4_0": 2, "Q8_0": 8}

BLOCK = {"F32": (1, 4), "Q8_0": (32, 34), "Q4_0": (32, 18)}


# --------------------------------------------------------------------- GGUF writer

def _s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _scalar(key, kind, payload):
    return _s(key) + struct.pack("<I", kind) + payload


def kv_u32(key, v):
    return _scalar(key, T_UINT32, struct.pack("<I", v))


def kv_i32(key, v):
    return _scalar(key, T_INT32, struct.pack("<i", v))


def kv_f32(key, v):
    return _scalar(key, T_FLOAT32, struct.pack("<f", v))


def kv_str(key, v):
    return _scalar(key, T_STRING, _s(v))


def kv_arr_i32(key, vals):
    out = _s(key) + struct.pack("<I", T_ARRAY) + struct.pack("<I", T_INT32) + struct.pack("<Q", len(vals))
    for v in vals:
        out += struct.pack("<i", v)
    return out


def kv_arr_str(key, vals):
    out = _s(key) + struct.pack("<I", T_ARRAY) + struct.pack("<I", T_STRING) + struct.pack("<Q", len(vals))
    for v in vals:
        out += _s(v)
    return out


def tensor_bytes(type_name, ne, seed):
    n = 1
    for d in ne:
        n *= d
    blk, size = BLOCK[type_name]
    assert n % blk == 0, (type_name, ne, n)
    if type_name == "F32":
        return struct.pack("<%df" % n, *[((seed + i) % 17) * 0.25 for i in range(n)])
    nb = n // blk
    # deterministic non-zero payload; the validator never reads it
    body = bytes(((seed * 31 + i * 7 + 1) & 0xFF) for i in range(nb * (size - 2)))
    return b"".join(struct.pack("<e", 1.0) + body[i * (size - 2):(i + 1) * (size - 2)] for i in range(nb))


def write_gguf(path, kvs, tensors, alignment=32):
    off = 0
    infos = []
    for (name, ne, type_name, data) in tensors:
        off = (off + alignment - 1) & ~(alignment - 1)
        infos.append((name, ne, TYPE_IDS[type_name], off, data))
        off += len(data)
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(infos)) + struct.pack("<Q", len(kvs))
    header += b"".join(kvs)
    for (name, ne, type_id, toff, _d) in infos:
        header += _s(name) + struct.pack("<I", len(ne))
        for d in ne:
            header += struct.pack("<Q", d)
        header += struct.pack("<I", type_id) + struct.pack("<Q", toff)
    data_offset = (len(header) + alignment - 1) & ~(alignment - 1)
    with open(path, "wb") as f:
        f.write(header)
        f.write(b"\0" * (data_offset - len(header)))
        pos = 0
        for (_name, _ne, _t, toff, data) in infos:
            if toff > pos:
                f.write(b"\0" * (toff - pos))
                pos = toff
            f.write(data)
            pos += len(data)


# --------------------------------------------------------------------- geometry

class Model:
    """A tiny model that passes check_config_dims and the forward's contract."""

    H, HC, HD, LR = 64, 2, 128, 32
    STATE, GROUP, DT = 128, 1, 1
    KEY_DIM = STATE * GROUP
    VALUE_DIM = STATE * DT
    CONV = 2 * KEY_DIM + VALUE_DIM
    N_HEAD, N_KV, D = 1, 1, 256
    NQ, NKV = N_HEAD * D, N_KV * D
    IDX_HEAD, IDX_DIM, IDX_TOP_K, KPOOL = 1, 32, 4, 2
    FF, FS, E, USED, VOCAB = 64, 64, 2, 1, 32
    TRUNK = 2
    RECR = [1, 0]
    PLES = [0]
    PLE_HEADS, PLE_DIM, PLE_CONV = 1, 32, 2
    PLE_ROWS = 8

    def kvs(self):
        a = "qwen4exp."
        return [
            kv_str("general.architecture", "qwen4exp"),
            kv_u32("general.alignment", 32),
            kv_u32(a + "block_count", self.TRUNK),
            kv_u32(a + "nextn_predict_layers", 0),
            kv_u32(a + "embedding_length", self.H),
            kv_u32(a + "context_length", 4096),
            kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6),
            kv_u32(a + "attention.head_count", self.N_HEAD),
            kv_u32(a + "attention.head_count_kv", self.N_KV),
            kv_u32(a + "attention.key_length", self.D),
            kv_u32(a + "attention.value_length", self.D),
            kv_arr_i32(a + "attention.recurrent_layers", self.RECR),
            kv_u32(a + "full_attention_interval", 2),
            kv_u32(a + "rope.dimension_count", 8),
            kv_f32(a + "rope.freq_base", 10000.0),
            kv_arr_i32(a + "rope.dimension_sections", [8, 0, 0, 0]),
            kv_u32(a + "ssm.conv_kernel", 4),
            kv_u32(a + "ssm.inner_size", self.VALUE_DIM),
            kv_u32(a + "ssm.state_size", self.STATE),
            kv_u32(a + "ssm.time_step_rank", self.DT),
            kv_u32(a + "ssm.group_count", self.GROUP),
            kv_u32(a + "hyper_connection.count", self.HC),
            kv_u32(a + "hyper_connection.low_rank", self.LR),
            kv_u32(a + "attention.indexer.head_count", self.IDX_HEAD),
            kv_u32(a + "attention.indexer.key_length", self.IDX_DIM),
            kv_u32(a + "attention.indexer.top_k", self.IDX_TOP_K),
            kv_arr_i32(a + "attention.compress_ratios", [0 if r else self.KPOOL for r in self.RECR]),
            kv_u32(a + "expert_count", self.E),
            kv_u32(a + "expert_used_count", self.USED),
            kv_u32(a + "expert_feed_forward_length", self.FF),
            kv_u32(a + "expert_shared_feed_forward_length", self.FS),
            kv_u32(a + "embedding_length_per_layer_input", self.PLE_DIM),
            kv_arr_i32(a + "ple.layers", self.PLES),
            kv_u32(a + "ple.ngram_size", 2),
            kv_u32(a + "ple.heads_per_ngram", self.PLE_HEADS),
            kv_u32(a + "ple.conv_kernel", self.PLE_CONV),
            kv_u32(a + "ple.eos_token_id", 0),
            kv_arr_i32(a + "ple.layer_multipliers", [1, 1]),
            kv_arr_i32(a + "ple.head_offsets", [0]),
            kv_arr_i32(a + "ple.head_vocab_sizes", [self.PLE_ROWS]),
            kv_arr_str("tokenizer.ggml.tokens", ["t%d" % i for i in range(self.VOCAB)]),
        ]

    def tensors(self):
        H, HD, LR, HC = self.H, self.HD, self.LR, self.HC
        T = []
        seed = [0]

        def add(name, ne, typ):
            seed[0] += 1
            T.append((name, tuple(ne), typ, tensor_bytes(typ, ne, seed[0])))

        add("token_embd.weight", (H, self.VOCAB), "Q8_0")
        add("output.weight", (H, self.VOCAB), "Q8_0")
        add("output_hc_norm.weight", (HD,), "F32")
        add("output_hc_down.weight", (HD, LR), "Q8_0")
        add("output_hc_up.weight", (LR, HD), "Q8_0")
        add("per_layer_token_embd.weight", (self.PLE_DIM, self.PLE_ROWS), "Q8_0")

        for il in range(self.TRUNK):
            p = "blk.%d." % il
            for side in ("attn", "ffn"):
                add(p + "hc_%s_norm.weight" % side, (HD,), "F32")
                add(p + "hc_%s_down.weight" % side, (HD, LR), "Q8_0")
                add(p + "hc_%s_inject.weight" % side, (HD, HC), "F32")
                add(p + "hc_%s_up.weight" % side, (LR, HD), "Q8_0")
            add(p + "ffn_gate_inp.weight", (H, self.E), "F32")
            add(p + "ffn_gate_inp_shexp.weight", (H,), "F32")
            add(p + "ffn_gate_shexp.weight", (H, self.FS), "Q8_0")
            add(p + "ffn_up_shexp.weight", (H, self.FS), "Q8_0")
            add(p + "ffn_down_shexp.weight", (self.FS, H), "Q8_0")
            add(p + "ffn_gate_exps.weight", (H, self.FF, self.E), "Q8_0")
            add(p + "ffn_up_exps.weight", (H, self.FF, self.E), "Q8_0")
            add(p + "ffn_down_exps.weight", (self.FF, H, self.E), "Q8_0")
            if self.RECR[il]:
                add(p + "attn_qkv.weight", (H, self.CONV), "Q8_0")
                add(p + "attn_gate.weight", (H, self.VALUE_DIM), "Q8_0")
                add(p + "ssm_beta.weight", (H, self.DT), "F32")
                add(p + "ssm_alpha.weight", (H, self.DT), "F32")
                add(p + "ssm_out.weight", (self.VALUE_DIM, H), "Q8_0")
                add(p + "ssm_conv1d.weight", (4, self.CONV), "F32")
                add(p + "ssm_dt.bias", (self.DT,), "F32")
                add(p + "ssm_a", (self.DT,), "F32")
                add(p + "ssm_norm.weight", (self.STATE,), "F32")
            else:
                add(p + "attn_q.weight", (H, 2 * self.NQ), "Q8_0")
                add(p + "attn_k.weight", (H, self.NKV), "Q8_0")
                add(p + "attn_v.weight", (H, self.NKV), "Q8_0")
                add(p + "attn_output.weight", (self.NQ, H), "Q8_0")
                add(p + "attn_q_norm.weight", (self.D,), "F32")
                add(p + "attn_k_norm.weight", (self.D,), "F32")
                add(p + "indexer.k_proj.weight", (H, self.IDX_DIM), "F32")
                add(p + "indexer.q_proj.weight", (H, self.IDX_HEAD * self.IDX_DIM), "F32")
                add(p + "indexer.k_norm.weight", (self.IDX_DIM,), "F32")
                add(p + "indexer.q_norm.weight", (self.IDX_DIM,), "F32")
            if il in self.PLES:
                ed = self.PLE_HEADS * self.PLE_DIM
                add(p + "ple_key.weight", (ed, HD), "Q8_0")
                add(p + "ple_value.weight", (ed, H), "Q8_0")
                add(p + "ple_norm_key.weight", (HD,), "F32")
                add(p + "ple_norm_query.weight", (HD,), "F32")
                add(p + "ple_norm_conv.weight", (HD,), "F32")
                add(p + "ple_conv1d.weight", (self.PLE_CONV, HD), "F32")
        return T


# --------------------------------------------------------------------- harness

def run(binary, model_path, json_path):
    cmd = [binary, "--validate-gguf", "-m", model_path, "--json-out", json_path]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    with open(json_path) as f:
        return p.returncode, p.stdout, json.load(f)


def main():
    if len(sys.argv) < 3:
        print("usage: test_validate_gguf_e2e.py <ntransformer> <build dir>")
        return 2
    binary, build = sys.argv[1], sys.argv[2]
    if not os.path.exists(binary):
        print("SKIP: %s does not exist" % binary)
        return 77

    outdir = os.path.join(build, "validate_e2e")
    os.makedirs(outdir, exist_ok=True)
    m = Model()
    base = m.tensors()
    failures = []
    artifact = {"binary": binary, "cases": {}}

    def case(name, tensors, expect_rc, checks):
        path = os.path.join(outdir, name + ".gguf")
        jpath = os.path.join(outdir, name + ".json")
        write_gguf(path, m.kvs(), tensors)
        rc, out, doc = run(binary, path, jpath)
        entry = {"rc": rc, "json": jpath, "gguf": path}
        ok = rc == expect_rc
        problems = [] if ok else ["exit %d, expected %d" % (rc, expect_rc)]
        for label, fn in checks.items():
            try:
                if not fn(doc):
                    problems.append(label)
            except Exception as e:   # noqa: BLE001 - a broken document is a failed case
                problems.append("%s raised %r" % (label, e))
        entry["ok"] = not problems
        entry["problems"] = problems
        entry["status"] = doc.get("status")
        entry["counts"] = doc.get("counts")
        artifact["cases"][name] = entry
        if problems:
            failures.append((name, problems, out))
            print("FAIL %-10s %s\n----\n%s----" % (name, problems, out))
        else:
            print("ok   %-10s rc=%d status=%s counts=%s" % (name, rc, doc.get("status"), doc.get("counts")))

    no = lambda key: (lambda d: len(d.get(key, [])) == 0)  # noqa: E731
    one_named = lambda key, nm: (      # noqa: E731
        lambda d: len(d.get(key, [])) == 1 and d[key][0]["name"] == nm)

    case("clean", base, 0, {
        "status ok": lambda d: d["status"] == "ok" and d["verdict"] == "clean",
        "no missing": no("missing"),
        "no unexpected": no("unexpected"),
        "no shape": no("shape_mismatch"),
        "no type": no("type_mismatch"),
        "no other": no("other"),
        "file count": lambda d: d["tensors"]["in_file"] == len(base),
        "contract count": lambda d: d["tensors"]["in_contract"] == len(base) - 1,  # PLE table is special
        "hparams": lambda d: d["hparams"]["hidden"] == Model.H and d["hparams"]["n_layers"] == Model.TRUNK,
        "geometry": lambda d: d["geometry"]["gdn"]["conv_dim"] == Model.CONV
                              and d["geometry"]["layers"]["recurrent"] == [0]
                              and d["geometry"]["layers"]["full"] == [1],
        "mtp null": lambda d: d["mtp"] is None,
    })

    case("missing", [t for t in base if t[0] != "blk.1.attn_output.weight"], 1, {
        "status failed": lambda d: d["status"] == "failed",
        "one missing": one_named("missing", "blk.1.attn_output.weight"),
        "no shape": no("shape_mismatch"),
        "no type": no("type_mismatch"),
    })

    widened = []
    for t in base:
        if t[0] == "blk.1.attn_q.weight":
            ne = (Model.H, 2 * Model.NQ + 64)
            widened.append((t[0], ne, t[2], tensor_bytes(t[2], ne, 7)))
        else:
            widened.append(t)
    case("shape", widened, 1, {
        "one shape": one_named("shape_mismatch", "blk.1.attn_q.weight"),
        "no missing": no("missing"),
    })

    retyped = []
    for t in base:
        if t[0] == "blk.1.attn_k.weight":
            retyped.append((t[0], t[1], "Q4_0", tensor_bytes("Q4_0", t[1], 9)))
        else:
            retyped.append(t)
    case("type", retyped, 1, {
        "one type": one_named("type_mismatch", "blk.1.attn_k.weight"),
        "no shape": no("shape_mismatch"),
    })

    extra = list(base) + [("blk.1.bogus.weight", (Model.H,), "F32", tensor_bytes("F32", (Model.H,), 11))]
    case("unexpected", extra, 1, {
        "one unexpected": one_named("unexpected", "blk.1.bogus.weight"),
        "no missing": no("missing"),
        # extra tensors are a discrepancy for the validator but not a load failure for the forward
        "verdict tolerated_extra": lambda d: d["verdict"] == "tolerated_extra" and d["load_accepts_headers"],
    })

    merged = [t for t in base if t[0] not in ("blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight")]
    merged.append(("blk.0.ssm_beta_alpha.weight", (Model.H, 2 * Model.DT), "F32",
                   tensor_bytes("F32", (Model.H, 2 * Model.DT), 13)))
    case("merged", merged, 1, {
        "missing beta": lambda d: {i["name"] for i in d["missing"]} ==
                                  {"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"},
        "merged note": lambda d: any("ssm_beta_alpha" in (i.get("detail") or "") for i in d["missing"]),
        "unexpected alpha": one_named("unexpected", "blk.0.ssm_beta_alpha.weight"),
    })

    # a file that does not exist must be an I/O error, not a verdict
    rc = subprocess.run([binary, "--validate-gguf", "-m", os.path.join(outdir, "nope.gguf")],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    artifact["missing_file_rc"] = rc
    if rc != 2:
        failures.append(("missing_file", ["exit %d, expected 2" % rc], ""))
        print("FAIL missing_file  exit %d, expected 2" % rc)
    else:
        print("ok   missing_file rc=2")

    artifact["ok"] = not failures
    with open(os.path.join(outdir, "artifact.json"), "w") as f:
        json.dump(artifact, f, indent=2, sort_keys=True)
    print("artifact: %s" % os.path.join(outdir, "artifact.json"))
    if failures:
        print("%d case(s) FAILED" % len(failures))
        return 1
    print("all cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
