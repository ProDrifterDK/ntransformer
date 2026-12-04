"""Reimplementation of the engine's qwen4exp inventory, in Python.

This is a port of src/model/qwen4exp/q4x_config.cpp (load_config) and
src/model/qwen4exp/q4x_model.cpp (build_inventory). The point is that --inspect
must answer with the same Separate/Merged/Mixed variant logic the engine uses,
without importing any C++: a repacked file is accepted only if this port says
every variant is Separate.

Shapes are ggml `ne` order (ne[0] innermost), exactly as the engine stores them
(`ti.shape`).
"""

import ggml_types

ARCH = "qwen4exp"


class ConfigError(RuntimeError):
    pass


KNOWN_LAYER_BASES = {
    "hc_attn_norm", "hc_attn_up", "hc_attn_down", "hc_attn_inject", "hc_attn_down_inject",
    "hc_ffn_norm", "hc_ffn_up", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject",
    "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "attn_q_norm", "attn_k_norm",
    "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm",
    "attn_qkv_gate", "attn_gate", "ssm_conv1d", "ssm_dt", "ssm_a", "ssm_beta_alpha",
    "ssm_beta", "ssm_alpha", "ssm_norm", "ssm_out",
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d",
    "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_down_exps",
    "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    "nextn.eh_proj", "nextn.enorm", "nextn.hnorm", "nextn.hc_head_norm", "nextn.hc_head_down",
    "nextn.hc_head_up",
}

KNOWN_GLOBAL_BASES = {
    "token_embd", "output", "per_layer_token_embd", "output_hc_norm", "output_hc_down",
    "output_hc_up",
}


def split_block_name(name):
    """'blk.<il>.<suffix>' -> (il, suffix); (-1, name) for globals."""
    if not name.startswith("blk."):
        return -1, name
    dot = name.find(".", 4)
    if dot < 0 or dot == 4:
        return -1, name
    idx = name[4:dot]
    if not idx.isdigit():
        return -1, name
    return int(idx), name[dot + 1:]


def base_of(suffix):
    dot = suffix.rfind(".")
    return suffix if dot < 0 else suffix[:dot]


def _require_int(kv, key, err, positive=False):
    v = kv.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        err.append("missing required key " + key)
        return None
    v = int(v)
    if positive and v <= 0:
        err.append(key + " must be greater than zero, got %d" % v)
        return None
    return v


def _require_float(kv, key, err):
    v = kv.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        err.append("missing required key " + key)
        return None
    return float(v)


def load_config(gguf):
    """Port of load_config(): returns a dict or raises ConfigError with every problem found."""
    kv = gguf.kv
    err = []
    if gguf.kv_str("general.architecture") != ARCH:
        raise ConfigError("not a qwen4exp model (general.architecture = %r)"
                          % (gguf.kv_str("general.architecture"),))
    c = {}
    c["n_layer_all"] = _require_int(kv, ARCH + ".block_count", err, positive=True)
    nextn = kv.get(ARCH + ".nextn_predict_layers", 0)
    c["n_nextn"] = int(nextn) if isinstance(nextn, (int, float)) and not isinstance(nextn, bool) else 0
    c["hidden"] = _require_int(kv, ARCH + ".embedding_length", err, positive=True)
    c["n_ctx_train"] = gguf.kv_int(ARCH + ".context_length", 0)
    c["norm_eps"] = _require_float(kv, ARCH + ".attention.layer_norm_rms_epsilon", err)
    c["vocab_size"] = gguf.kv_counts.get("tokenizer.ggml.tokens", 0)
    c["n_head"] = _require_int(kv, ARCH + ".attention.head_count", err, positive=True)
    c["n_head_kv"] = _require_int(kv, ARCH + ".attention.head_count_kv", err, positive=True)
    c["head_dim_k"] = _require_int(kv, ARCH + ".attention.key_length", err, positive=True)
    c["head_dim_v"] = _require_int(kv, ARCH + ".attention.value_length", err, positive=True)
    if c["n_head"] and c["n_head_kv"] and c["n_head"] % c["n_head_kv"]:
        err.append("attention.head_count is not a multiple of head_count_kv")

    n_all = c["n_layer_all"] or 0
    n_nextn = c["n_nextn"] if c["n_nextn"] >= 0 and c["n_nextn"] <= n_all else 0
    c["n_nextn"] = n_nextn
    c["n_layers"] = n_all - n_nextn

    is_recr = [0] * n_all
    rl = kv.get(ARCH + ".attention.recurrent_layers")
    if rl is not None:
        if not isinstance(rl, list) or len(rl) != n_all:
            err.append("attention.recurrent_layers must be an array of block_count entries")
        else:
            is_recr = [1 if v else 0 for v in rl]
            c["full_attn_interval"] = gguf.kv_int(ARCH + ".full_attention_interval", 0)
    else:
        interval = gguf.kv_int(ARCH + ".full_attention_interval", 4)
        if not interval or interval <= 0:
            err.append("full_attention_interval must be greater than zero")
            interval = 4
        c["full_attn_interval"] = interval
        for i in range(n_all):
            is_recr[i] = 1 if (i < c["n_layers"] and (i + 1) % interval != 0) else 0
    c["is_recr"] = is_recr

    c["rope_dim"] = _require_int(kv, ARCH + ".rope.dimension_count", err, positive=True)
    c["rope_theta"] = _require_float(kv, ARCH + ".rope.freq_base", err)
    sec = kv.get(ARCH + ".rope.dimension_sections")
    if not isinstance(sec, list) or len(sec) < 4:
        err.append("missing required key %s.rope.dimension_sections (4 entries)" % ARCH)
        c["rope_sections"] = [0, 0, 0, 0]
    else:
        c["rope_sections"] = [int(x) for x in sec[:4]]

    c["ssm_d_conv"] = _require_int(kv, ARCH + ".ssm.conv_kernel", err, positive=True)
    c["ssm_d_inner"] = _require_int(kv, ARCH + ".ssm.inner_size", err, positive=True)
    c["ssm_d_state"] = _require_int(kv, ARCH + ".ssm.state_size", err, positive=True)
    c["ssm_dt_rank"] = _require_int(kv, ARCH + ".ssm.time_step_rank", err, positive=True)
    c["ssm_n_group"] = _require_int(kv, ARCH + ".ssm.group_count", err, positive=True)
    if all(c[k] for k in ("ssm_d_state", "ssm_n_group", "ssm_dt_rank", "ssm_d_inner")):
        c["gdn_key_dim"] = c["ssm_d_state"] * c["ssm_n_group"]
        c["gdn_value_dim"] = c["ssm_d_state"] * c["ssm_dt_rank"]
        c["gdn_conv_dim"] = 2 * c["gdn_key_dim"] + c["gdn_value_dim"]
        if c["gdn_value_dim"] != c["ssm_d_inner"]:
            err.append("ssm.inner_size != ssm.state_size * ssm.time_step_rank")
        if c["ssm_dt_rank"] % c["ssm_n_group"]:
            err.append("ssm.time_step_rank is not a multiple of ssm.group_count")
    else:
        c["gdn_key_dim"] = c["gdn_value_dim"] = c["gdn_conv_dim"] = None

    c["hc_mult"] = _require_int(kv, ARCH + ".hyper_connection.count", err)
    c["hc_low_rank"] = _require_int(kv, ARCH + ".hyper_connection.low_rank", err, positive=True)
    if c["hc_mult"] is not None and c["hc_mult"] <= 1:
        err.append("hyper_connection.count must be greater than one")

    c["indexer_n_head"] = _require_int(kv, ARCH + ".attention.indexer.head_count", err, positive=True)
    c["indexer_head_dim"] = _require_int(kv, ARCH + ".attention.indexer.key_length", err, positive=True)
    c["indexer_top_k"] = _require_int(kv, ARCH + ".attention.indexer.top_k", err, positive=True)
    cr = kv.get(ARCH + ".attention.compress_ratios")
    if isinstance(cr, (int, float)) and not isinstance(cr, bool):
        cr = [int(cr)] * n_all
    if not isinstance(cr, list) or len(cr) != n_all:
        err.append("missing or wrong-length %s.attention.compress_ratios" % ARCH)
        c["compress_ratios"] = [0] * n_all
    else:
        c["compress_ratios"] = [int(x) for x in cr]
    kpool = 0
    for r in c["compress_ratios"]:
        if r == 0:
            continue
        if kpool and r != kpool:
            err.append("QSA layers must share one compress ratio")
            break
        kpool = r
    c["indexer_kpool"] = kpool
    if kpool == 1 or (kpool > 0 and c["indexer_top_k"] and c["indexer_top_k"] % kpool):
        err.append("QSA needs a compress ratio above 1 that divides the indexer top_k")

    c["ple_layers"] = []
    pl = kv.get(ARCH + ".ple.layers")
    if isinstance(pl, list) and pl:
        if len(pl) != 1:
            err.append("ple.layers lists %d layers, only one is supported" % len(pl))
        for il in pl:
            if il < 0 or il >= n_all:
                err.append("PLE layer out of range")
            else:
                c["ple_layers"].append(int(il))
        c["ple_ngram_size"] = _require_int(kv, ARCH + ".ple.ngram_size", err, positive=True)
        c["ple_heads_per_ngram"] = _require_int(kv, ARCH + ".ple.heads_per_ngram", err, positive=True)
        c["ple_conv_kernel"] = _require_int(kv, ARCH + ".ple.conv_kernel", err, positive=True)
        c["ple_eos_token_id"] = _require_int(kv, ARCH + ".ple.eos_token_id", err)
        c["ple_head_dim"] = _require_int(kv, ARCH + ".embedding_length_per_layer_input", err, positive=True)
        ng = c["ple_ngram_size"] or 0
        hp = c["ple_heads_per_ngram"] or 0
        c["ple_n_heads"] = (ng - 1) * hp
        c["ple_rows_needed"] = 0
        offs = kv.get(ARCH + ".ple.head_offsets")
        vocs = kv.get(ARCH + ".ple.head_vocab_sizes")
        if not isinstance(offs, list) or not isinstance(vocs, list):
            err.append("missing PLE head_offsets/head_vocab_sizes")
        elif len(offs) < c["ple_n_heads"] or len(vocs) < c["ple_n_heads"]:
            err.append("PLE head_offsets/head_vocab_sizes shorter than ple_n_heads")
        else:
            for h in range(c["ple_n_heads"]):
                c["ple_rows_needed"] = max(c["ple_rows_needed"], int(offs[h]) + int(vocs[h]))
    else:
        c["ple_n_heads"] = 0
        c["ple_rows_needed"] = 0

    c["n_expert"] = _require_int(kv, ARCH + ".expert_count", err, positive=True)
    used = kv.get(ARCH + ".expert_used_count")
    if isinstance(used, (int, float)) and not isinstance(used, bool):
        used = [int(used)] * n_all
    if not isinstance(used, list) or not used:
        err.append("missing required key %s.expert_used_count" % ARCH)
        c["n_expert_used"] = 0
    else:
        c["n_expert_used"] = int(used[0])
        if any(int(u) != c["n_expert_used"] for u in used):
            err.append("per-layer expert_used_count is not supported")
        if not (0 < c["n_expert_used"] <= (c["n_expert"] or 0)):
            err.append("expert_used_count out of range")
    c["n_ff_exp"] = _require_int(kv, ARCH + ".expert_feed_forward_length", err, positive=True)
    c["n_ff_shexp"] = _require_int(kv, ARCH + ".expert_shared_feed_forward_length", err, positive=True)
    c["has_expert_weights_scale"] = (ARCH + ".expert_weights_scale") in kv
    c["expert_weights_scale"] = gguf.kv_float(ARCH + ".expert_weights_scale", 0.0)

    if err:
        raise ConfigError("; ".join(err))
    return c


class Inventory(object):
    def __init__(self):
        self.tensors = []          # list of (ti, il, suffix, cls)
        self.layers = []
        self.globals = {}
        self.variants = {}
        self.class_bytes = {}
        self.total_bytes = 0
        self.unexpected = []
        self.errors = []
        self.has_mtp = False
        self.mtp_tensors = []
        self.ple_rows = 0
        self.ple_row_bytes = 0


def _shape_is(ti, want):
    return ti is not None and list(ti.ne) == list(want)


CLASSES = ("routed_experts", "shared_expert", "ple_table", "token_embd", "output_head",
           "dense_other", "mtp")


def classify(name, il, suffix, cfg):
    """Port of q4x_model.cpp classify()."""
    if "nextn." in name:
        return "mtp"
    if il >= cfg["n_layers"]:
        return "mtp"
    if il < 0:
        if name.startswith("per_layer_token_embd."):
            return "ple_table"
        if name.startswith("token_embd."):
            return "token_embd"
        if name.startswith("output."):
            return "output_head"
        return "dense_other"
    b = base_of(suffix)
    if b in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps"):
        return "routed_experts"
    if b in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp"):
        return "shared_expert"
    return "dense_other"


def build_inventory(gguf, cfg):
    inv = Inventory()
    n_all = cfg["n_layer_all"]
    inv.layers = [{"recr": bool(cfg["is_recr"][i]), "by_suffix": {}} for i in range(n_all)]
    H = cfg["hidden"]

    for ti in gguf.tensors:
        il, suffix = split_block_name(ti.name)
        cls = classify(ti.name, il, suffix, cfg)
        inv.tensors.append((ti, il, suffix, cls))
        inv.class_bytes[cls] = inv.class_bytes.get(cls, 0) + ti.nbytes
        inv.total_bytes += ti.nbytes
        if il >= 0 and il < n_all:
            inv.layers[il]["by_suffix"][suffix] = ti
        elif il >= n_all:
            inv.unexpected.append(ti.name + " (block index beyond block_count)")
        else:
            inv.globals[suffix] = ti
        if cls == "mtp":
            inv.has_mtp = True
            inv.mtp_tensors.append(ti.name)

    # ---- globals
    _require(inv, "token_embd.weight", inv.globals.get("token_embd.weight"),
             (H, cfg["vocab_size"]))
    out = inv.globals.get("output.weight")
    if out is not None:
        _require(inv, "output.weight", out, (H, cfg["vocab_size"]))
    _require(inv, "output_hc_norm.weight", inv.globals.get("output_hc_norm.weight"),
             (cfg["hc_mult"] * H,))
    _require(inv, "output_hc_down.weight", inv.globals.get("output_hc_down.weight"),
             (cfg["hc_mult"] * H, cfg["hc_low_rank"]))
    _require(inv, "output_hc_up.weight", inv.globals.get("output_hc_up.weight"),
             (cfg["hc_low_rank"], cfg["hc_mult"] * H))
    if cfg["ple_layers"]:
        pt = inv.globals.get("per_layer_token_embd.weight")
        if pt is None or len(pt.ne) != 2 or pt.ne[0] != cfg["ple_head_dim"]:
            inv.errors.append("per_layer_token_embd.weight missing or not [ple_head_dim, rows]")
        else:
            inv.ple_rows = pt.ne[1]
            if inv.ple_rows < cfg["ple_rows_needed"]:
                inv.errors.append("per_layer_token_embd.weight has too few rows for the PLE head ranges")
            else:
                inv.ple_row_bytes = pt.nbytes // inv.ple_rows

    # ---- trunk layers
    for il in range(cfg["n_layers"]):
        L = inv.layers[il]["by_suffix"]
        get = lambda s: L.get(s)
        for s in ("hc_attn_norm.weight", "hc_attn_up.weight", "hc_ffn_norm.weight", "hc_ffn_up.weight",
                  "ffn_gate_inp.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight",
                  "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
            _require(inv, "blk.%d.%s" % (il, s), get(s))
        _pair(inv, L, il, "hc_attn_down_inject", ("hc_attn_down", "hc_attn_inject"))
        _pair(inv, L, il, "hc_ffn_down_inject", ("hc_ffn_down", "hc_ffn_inject"))
        _pair(inv, L, il, "ffn_gate_up_exps", ("ffn_gate_exps", "ffn_up_exps"))
        if cfg["is_recr"][il]:
            for s in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight"):
                _require(inv, "blk.%d.%s" % (il, s), get(s))
            _pair(inv, L, il, "attn_qkv_gate", ("attn_qkv", "attn_gate"), variant="gdn_qkv_gate")
            _pair(inv, L, il, "ssm_beta_alpha", ("ssm_beta", "ssm_alpha"), variant="gdn_beta_alpha")
            _require(inv, "blk.%d.ssm_conv1d.weight" % il, get("ssm_conv1d.weight"),
                     (cfg["ssm_d_conv"], cfg["gdn_conv_dim"]))
        else:
            for s in ("attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                      "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight",
                      "indexer.k_norm.weight"):
                _require(inv, "blk.%d.%s" % (il, s), get(s))
            _pair(inv, L, il, "attn_qkv", ("attn_q", "attn_k", "attn_v"), variant="attn_qkv")
        if il in cfg["ple_layers"]:
            for s in ("ple_key.weight", "ple_value.weight", "ple_norm_key.weight",
                      "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"):
                _require(inv, "blk.%d.%s" % (il, s), get(s))
        p = "blk.%d." % il
        _require(inv, p + "ffn_gate_inp.weight", get("ffn_gate_inp.weight"), (H, cfg["n_expert"]))
        _require(inv, p + "ffn_down_exps.weight", get("ffn_down_exps.weight"),
                 (cfg["n_ff_exp"], H, cfg["n_expert"]))
        gu = get("ffn_gate_up_exps.weight")
        if gu is not None:
            _require(inv, p + "ffn_gate_up_exps.weight", gu, (H, 2 * cfg["n_ff_exp"], cfg["n_expert"]))
        else:
            _require(inv, p + "ffn_gate_exps.weight", get("ffn_gate_exps.weight"),
                     (H, cfg["n_ff_exp"], cfg["n_expert"]))
            _require(inv, p + "ffn_up_exps.weight", get("ffn_up_exps.weight"),
                     (H, cfg["n_ff_exp"], cfg["n_expert"]))

    # classics: names that the engine would not use
    for (ti, il, suffix, _) in inv.tensors:
        b = base_of(suffix)
        if il >= 0:
            if il < n_all and b not in KNOWN_LAYER_BASES:
                inv.unexpected.append(ti.name)
        elif b not in KNOWN_GLOBAL_BASES:
            inv.unexpected.append(ti.name)

    return inv


def _require(inv, name, ti, shape=None):
    if ti is None:
        inv.errors.append("missing tensor " + name)
        return False
    if shape is not None and list(ti.ne) != list(shape):
        inv.errors.append("%s has ne %s, expected %s" % (name, list(ti.ne), list(shape)))
        return False
    return True


def _pair(inv, L, il, merged, parts, variant=None):
    if (merged + ".weight") in L:
        v = "merged"
    else:
        for p in parts:
            if (p + ".weight") not in L:
                inv.errors.append("blk.%d: neither %s nor %s is present" % (il, merged, p))
                return
        v = "separate"
    if variant is None:
        if merged.startswith("ffn_gate_up_exps"):
            variant = "experts_gate_up"
        else:
            variant = "hc_down_inject"
    cur = inv.variants.get(variant)
    if cur is None:
        inv.variants[variant] = v
    elif cur != v:
        inv.variants[variant] = "mixed"


def variant_report(inv):
    """'separate' when every folded pair is separate, else the offending variants."""
    bad = {k: v for k, v in inv.variants.items() if v != "separate"}
    return ("separate" if not bad else "mixed:" + ",".join("%s=%s" % kv for kv in sorted(bad.items()))), bad


def _human(b):
    if b >= 1e9:
        return "%.3f GB" % (b / 1e9)
    if b >= 1e6:
        return "%.3f MB" % (b / 1e6)
    return "%.3f KB" % (b / 1e3)


def print_inventory(gguf, cfg, inv, out, per_tensor=False):
    """Human-readable --inspect, mirroring the engine's print_inventory order."""
    w = out.write
    w("== hparams (general.architecture = %s) ==\n" % gguf.kv_str("general.architecture"))
    w("  block_count %d (trunk %d + nextn %d), hidden %d, vocab %d\n"
      % (cfg["n_layer_all"], cfg["n_layers"], cfg["n_nextn"], cfg["hidden"], cfg["vocab_size"]))
    w("  hyper_connection count %d low_rank %d\n" % (cfg["hc_mult"], cfg["hc_low_rank"]))
    w("  experts %d used %d ff %d shexp %d\n"
      % (cfg["n_expert"], cfg["n_expert_used"], cfg["n_ff_exp"], cfg["n_ff_shexp"]))
    w("  ssm conv %d state %d group %d dt_rank %d -> key %d value %d conv_dim %d\n"
      % (cfg["ssm_d_conv"], cfg["ssm_d_state"], cfg["ssm_n_group"], cfg["ssm_dt_rank"],
         cfg["gdn_key_dim"], cfg["gdn_value_dim"], cfg["gdn_conv_dim"]))
    w("  attention n_head %d n_head_kv %d head_dim %d/%d\n"
      % (cfg["n_head"], cfg["n_head_kv"], cfg["head_dim_k"], cfg["head_dim_v"]))
    w("  indexer heads %d dim %d top_k %d kpool %d\n"
      % (cfg["indexer_n_head"], cfg["indexer_head_dim"], cfg["indexer_top_k"], cfg["indexer_kpool"]))
    w("  ple layers %s head_dim %s rows_needed %d\n"
      % (cfg["ple_layers"], cfg.get("ple_head_dim"), cfg["ple_rows_needed"]))

    w("\n== inventory ==\n")
    w("  tensors %d, tensor bytes %d (%s)\n" % (len(inv.tensors), inv.total_bytes, _human(inv.total_bytes)))
    for c in CLASSES:
        if inv.class_bytes.get(c):
            w("  %-15s %6d tensors %14d B (%s)\n"
              % (c, sum(1 for t in inv.tensors if t[3] == c), inv.class_bytes[c], _human(inv.class_bytes[c])))
    w("  variants:")
    for k in ("gdn_qkv_gate", "gdn_beta_alpha", "attn_qkv", "experts_gate_up", "hc_down_inject"):
        w(" %s=%s" % (k, inv.variants.get(k, "absent")))
    w("\n")
    verdict, bad = variant_report(inv)
    w("  verdict: %s\n" % verdict)

    n = cfg["n_layers"]
    w("  layers: %d trunk" % n)
    if n:
        w(" | first 8: ")
        for il in range(min(8, n)):
            w("%d%s " % (il, "G" if cfg["is_recr"][il] else "A"))
        w("| last: %d%s" % (n - 1, "G" if cfg["is_recr"][n - 1] else "A"))
    w("  (G = gated DeltaNet, A = full attention)\n")

    if inv.has_mtp:
        w("  mtp: %d tensors in block(s) >= %d / nextn.*\n"
          % (len(inv.mtp_tensors), cfg["n_layers"]))
        for name in sorted(inv.mtp_tensors):
            ti = gguf.tensor(name)
            w("    %-44s type %-6s ne %-22s %10d B\n"
              % (name, ggml_types.type_name(ti.type_id), str(list(ti.ne)), ti.nbytes))
    else:
        w("  mtp: absent\n")

    if inv.unexpected:
        w("  unexpected tensors (%d):\n" % len(inv.unexpected))
        for name in inv.unexpected:
            w("    %s\n" % name)
    if inv.errors:
        w("  errors (%d):\n" % len(inv.errors))
        for e in inv.errors:
            w("    %s\n" % e)
    if per_tensor:
        w("  tensors:\n")
        for (ti, il, suffix, cls) in inv.tensors:
            w("    %-44s type %-6s ne %-24s %10d B\n"
              % (ti.name, ggml_types.type_name(ti.type_id), str(list(ti.ne)), ti.nbytes))
    ok = not inv.errors
    return ok, verdict, inv.errors, inv.unexpected

