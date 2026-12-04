"""The repack recipes: what the engine's Separate inventory needs, and where it comes from.

Two plans:

  plan_trunk  splits `blk.N.attn_qkv_gate` into `attn_qkv` + `attn_gate` and
              `blk.N.ssm_beta_alpha` into `ssm_beta` + `ssm_alpha`, and copies
              everything else unchanged. Splits are byte-exact: the boundary has
              to fall on a quantisation block (recipe refuses otherwise).

  plan_mtp    maps the release's `blk.<n>.nextn.*`/`hc_*`/`ffn_*` MTP block onto
              the engine head contract from src/model/qwen4exp/q4x_mtp.cu
              contract() (names and shapes), fusing gate/up experts and the
              indexer q|k projections, splitting the merged hyper-connection
              down|inject weights. No requantisation anywhere: the release type
              is carried over, and a type the contract asks for and the release
              does not have is reported as a blocker, not silently converted.
"""

import ggml_types
import inventory
import writer
from writer import PlanError, Piece


def _expect(ti, ne, what):
    if list(ti.ne) != list(ne):
        raise PlanError("%s has ne %s, %s needs ne %s"
                        % (ti.name, list(ti.ne), what, list(ne)))


def _expect_2d_axis(ti, total, what):
    if len(ti.ne) != 2:
        raise PlanError("%s: %s expects a 2-D tensor, got ne %s"
                        % (ti.name, what, list(ti.ne)))
    if ti.ne[0] == total:
        return 0
    if ti.ne[1] == total:
        return 1
    raise PlanError("%s: %s expects ne[0] or ne[1] == %d, got ne %s"
                    % (ti.name, what, total, list(ti.ne)))


# ---------------------------------------------------------------------- trunk
def plan_trunk(gguf, cfg, mtp_block=None):
    """Returns (plan, notes). plan entries: dict(name, ne, type_id, piece, op, note)."""
    plan = []
    notes = []
    H = cfg["hidden"]
    n_layers = cfg["n_layers"]
    for ti in gguf.tensors:
        il, suffix = inventory.split_block_name(ti.name)
        if mtp_block is not None and (il == mtp_block or "nextn." in ti.name):
            continue
        shard = gguf.shards[ti.shard]
        # hyper-connection down|inject: merged in the llama.cpp layout, two tensors
        # for the engine's Separate inventory (every trunk layer has it).
        if suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            side = "attn" if suffix.startswith("hc_attn") else "ffn"
            if ti.ne[0] != cfg["hc_mult"] * H:
                raise PlanError("%s has ne %s, expected ne[0] == hc_mult*hidden == %d"
                                % (ti.name, list(ti.ne), cfg["hc_mult"] * H))
            if ti.ne[1] != cfg["hc_low_rank"] + cfg["hc_mult"]:
                raise PlanError("%s has ne[1] %d, expected low_rank+count == %d"
                                % (ti.name, ti.ne[1], cfg["hc_low_rank"] + cfg["hc_mult"]))
            lr, hc = cfg["hc_low_rank"], cfg["hc_mult"]
            plan.append({"name": "blk.%d.hc_%s_down.weight" % (il, side),
                         "ne": (ti.ne[0], lr), "type_id": ti.type_id,
                         "piece": writer.axis_piece(ti, shard, 1, 0, lr),
                         "op": "split:hc_%s_down_inject[0:%d]" % (side, lr),
                         "note": "low-rank down projection"})
            plan.append({"name": "blk.%d.hc_%s_inject.weight" % (il, side),
                         "ne": (ti.ne[0], hc), "type_id": ti.type_id,
                         "piece": writer.axis_piece(ti, shard, 1, lr, lr + hc),
                         "op": "split:hc_%s_down_inject[%d:%d]" % (side, lr, lr + hc),
                         "note": "per-stream inject rows"})
            notes.append("blk.%d.%s: %d rows -> %d + %d"
                         % (il, suffix, ti.ne[1], lr, hc))
            continue
        if 0 <= il < n_layers and cfg["is_recr"][il]:
            if suffix == "attn_qkv_gate.weight":
                qkv_rows = 2 * cfg["gdn_key_dim"] + cfg["gdn_value_dim"]
                gate_rows = cfg["gdn_value_dim"]
                _expect(ti, (H, qkv_rows + gate_rows), "attn_qkv_gate")
                ne_a = (H, qkv_rows)
                ne_b = (H, gate_rows)
                pa = writer.axis_piece(ti, shard, 1, 0, qkv_rows)
                pb = writer.axis_piece(ti, shard, 1, qkv_rows, qkv_rows + gate_rows)
                plan.append({"name": "blk.%d.attn_qkv.weight" % il, "ne": ne_a,
                             "type_id": ti.type_id, "piece": pa,
                             "op": "split:attn_qkv_gate[0:%d]" % qkv_rows,
                             "note": "q|k|v rows, gate rows follow"})
                plan.append({"name": "blk.%d.attn_gate.weight" % il, "ne": ne_b,
                             "type_id": ti.type_id, "piece": pb,
                             "op": "split:attn_qkv_gate[%d:%d]" % (qkv_rows, qkv_rows + gate_rows),
                             "note": "output gate rows of the shared input matmul"})
                notes.append("blk.%d.attn_qkv_gate: %d rows -> attn_qkv 0..%d + attn_gate %d..%d "
                             "(%s, %d B per row)"
                             % (il, ti.ne[1], qkv_rows, qkv_rows, qkv_rows + gate_rows,
                                ggml_types.type_name(ti.type_id), ti.nbytes // ti.ne[1]))
                continue
            if suffix == "ssm_beta_alpha.weight":
                half = cfg["ssm_dt_rank"]
                _expect(ti, (H, 2 * half), "ssm_beta_alpha")
                pa = writer.axis_piece(ti, shard, 1, 0, half)
                pb = writer.axis_piece(ti, shard, 1, half, 2 * half)
                plan.append({"name": "blk.%d.ssm_beta.weight" % il, "ne": (H, half),
                             "type_id": ti.type_id, "piece": pa,
                             "op": "split:ssm_beta_alpha[0:%d]" % half, "note": "beta rows"})
                plan.append({"name": "blk.%d.ssm_alpha.weight" % il, "ne": (H, half),
                             "type_id": ti.type_id, "piece": pb,
                             "op": "split:ssm_beta_alpha[%d:%d]" % (half, 2 * half),
                             "note": "alpha rows"})
                notes.append("blk.%d.ssm_beta_alpha: 2*%d rows -> ssm_beta + ssm_alpha"
                             % (il, half))
                continue
        plan.append({"name": ti.name, "ne": ti.ne, "type_id": ti.type_id,
                     "piece": writer.whole(ti, shard), "op": "copy", "note": ""})
    return plan, notes


# ------------------------------------------------------------------------ MTP

def contract(cfg):
    """Port of q4x_mtp.cu contract(): (name, type name, ne)."""
    H = cfg["hidden"]
    HD = cfg["hc_mult"] * H
    LR = cfg["hc_low_rank"]
    hc = cfg["hc_mult"]
    D = cfg["head_dim_k"]
    NQ = cfg["n_head"] * D
    NKV = cfg["n_head_kv"] * D
    FF = cfg["n_ff_exp"]
    FS = cfg["n_ff_shexp"]
    E = cfg["n_expert"]
    IHD = cfg["indexer_head_dim"]
    IDX = cfg["indexer_n_head"] * IHD + IHD
    B, F, Q = "BF16", "F32", "Q2_0"
    w = [
        ("mtp.fc_embedding.weight", B, (H, H)),
        ("mtp.fc_hidden.weight", B, (H, H)),
        ("mtp.hyper_connection_mixer.hc_norm.weight", F, (HD,)),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", B, (HD, LR)),
        ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", B, (LR, HD)),
        ("mtp.layers.0.mlp.experts.down_proj", Q, (FF, H, E)),
        ("mtp.layers.0.mlp.experts.gate_up_proj", Q, (H, 2 * FF, E)),
        ("mtp.layers.0.mlp.gate.weight", B, (H, E)),
        ("mtp.layers.0.mlp.shared_expert.down_proj.weight", B, (FS, H)),
        ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", B, (H, FS)),
        ("mtp.layers.0.mlp.shared_expert.up_proj.weight", B, (H, FS)),
        ("mtp.layers.0.mlp.shared_expert_gate.weight", B, (H, 1)),
        ("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", B, (H, IDX)),
        ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", F, (IHD,)),
        ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", F, (IHD,)),
        ("mtp.layers.0.self_attn.k_norm.weight", F, (D,)),
        ("mtp.layers.0.self_attn.k_proj.weight", B, (H, NKV)),
        ("mtp.layers.0.self_attn.o_proj.weight", B, (NQ, H)),
        ("mtp.layers.0.self_attn.q_norm.weight", F, (D,)),
        ("mtp.layers.0.self_attn.q_proj.weight", B, (H, 2 * NQ)),
        ("mtp.layers.0.self_attn.v_proj.weight", B, (H, NKV)),
        ("mtp.pre_fc_norm_embedding.weight", F, (H,)),
        ("mtp.pre_fc_norm_hidden.weight", F, (HD,)),
    ]
    for side in ("attn", "mlp"):
        p = "mtp.layers.0.%s_hyper_connection." % side
        w.append((p + "block_inject_weight.weight", B, (HD, hc)))
        w.append((p + "hc_norm.weight", F, (HD,)))
        w.append((p + "input_mix_weight_down.weight", B, (HD, LR)))
        w.append((p + "input_mix_weight_up.weight", B, (LR, HD)))
    return w


def find_mtp_block(gguf, cfg):
    """The block index of the MTP head inside `gguf` (the release puts it in blk.40)."""
    idxs = {}
    for ti in gguf.tensors:
        il, suffix = inventory.split_block_name(ti.name)
        if "nextn." in suffix:
            idxs[il] = idxs.get(il, 0) + 1
    if idxs:
        return max(idxs, key=lambda k: idxs[k])
    if cfg is not None:
        cand = [i for i in range(cfg["n_layers"], cfg["n_layer_all"])]
        for i in cand:
            if any(inventory.split_block_name(t.name)[0] == i for t in gguf.tensors):
                return i
    all_blocks = sorted({inventory.split_block_name(t.name)[0] for t in gguf.tensors} - {-1})
    if len(all_blocks) == 1:
        return all_blocks[0]
    raise PlanError("cannot locate the MTP block in %s (blocks seen: %s)"
                    % (gguf.shards[0].path, all_blocks[:8]))


def _hc_side(gguf, L, S, side, prefix, HD, LR, hc, blockers):
    """attn/mlp hyper-connection trio: down|inject merged or separate."""
    out = {}
    merged = L.get("hc_%s_down_inject.weight" % side)
    if merged is not None:
        _expect(merged, (HD, LR + hc), "hc_%s_down_inject" % side)
        out[prefix + "input_mix_weight_down.weight"] = (
            (HD, LR), merged.type_id, writer.axis_piece(merged, S(merged), 1, 0, LR),
            "split:hc_%s_down_inject[0:%d]" % (side, LR))
        out[prefix + "block_inject_weight.weight"] = (
            (HD, hc), merged.type_id, writer.axis_piece(merged, S(merged), 1, LR, LR + hc),
            "split:hc_%s_down_inject[%d:%d]" % (side, LR, LR + hc))
    else:
        down = L.get("hc_%s_down.weight" % side)
        inj = L.get("hc_%s_inject.weight" % side)
        if down is None or inj is None:
            raise PlanError("missing hc_%s_down+hc_%s_inject (or the merged hc_%s_down_inject)"
                            % (side, side, side))
        _expect(down, (HD, LR), "hc_%s_down" % side)
        _expect(inj, (HD, hc), "hc_%s_inject" % side)
        out[prefix + "input_mix_weight_down.weight"] = (
            (HD, LR), down.type_id, writer.whole(down, S(down)), "copy")
        out[prefix + "block_inject_weight.weight"] = (
            (HD, hc), inj.type_id, writer.whole(inj, S(inj)), "copy")
    norm = L.get("hc_%s_norm.weight" % side)
    if norm is None:
        raise PlanError("missing hc_%s_norm.weight" % side)
    _expect(norm, (HD,), "hc_%s_norm" % side)
    out[prefix + "hc_norm.weight"] = ((HD,), norm.type_id, writer.whole(norm, S(norm)), "copy")
    up = L.get("hc_%s_up.weight" % side)
    if up is None:
        raise PlanError("missing hc_%s_up.weight" % side)
    _expect(up, (LR, HD), "hc_%s_up" % side)
    out[prefix + "input_mix_weight_up.weight"] = ((LR, HD), up.type_id, writer.whole(up, S(up)), "copy")
    return out


def plan_mtp(gguf, cfg, block_il):
    """Maps one MTP block onto the qwen4exp-mtp contract. Returns (plan, report, blockers)."""
    H = cfg["hidden"]
    HD = cfg["hc_mult"] * H
    LR = cfg["hc_low_rank"]
    hc = cfg["hc_mult"]
    FF = cfg["n_ff_exp"]
    FS = cfg["n_ff_shexp"]
    E = cfg["n_expert"]
    D = cfg["head_dim_k"]
    NQ = cfg["n_head"] * D
    NKV = cfg["n_head_kv"] * D
    IHD = cfg["indexer_head_dim"]

    L = {}
    for ti in gguf.tensors:
        il, suffix = inventory.split_block_name(ti.name)
        if il == block_il:
            L[suffix] = ti
    shard = None

    def need(suffix):
        ti = L.get(suffix)
        if ti is None:
            raise PlanError("MTP block %d: missing %s (have: %s)"
                            % (block_il, suffix, ", ".join(sorted(L))))
        return ti

    def S(ti):
        return gguf.shards[ti.shard]

    def S_of(suffix):
        return S(need(suffix))

    out = {}
    blockers = []
    notes = []

    # eh_proj [2H, H] -> fc_embedding | fc_hidden along the input axis. The
    # llama.cpp converter writes it as cat([fc_embedding, fc_hidden], dim=1),
    # i.e. in ggml order ne = [2H, H] and the halves are the first/second H
    # elements of every row (see README).
    eh = need("nextn.eh_proj.weight")
    axis = _expect_2d_axis(eh, 2 * H, "nextn.eh_proj")
    out["mtp.fc_embedding.weight"] = ((H, H), eh.type_id,
                                     writer.axis_piece(eh, S(eh), axis, 0, H),
                                     "split:nextn.eh_proj[0:%d] axis %d" % (H, axis))
    out["mtp.fc_hidden.weight"] = ((H, H), eh.type_id,
                                  writer.axis_piece(eh, S(eh), axis, H, 2 * H),
                                  "split:nextn.eh_proj[%d:%d] axis %d" % (H, 2 * H, axis))
    notes.append("nextn.eh_proj ne %s: axis %d, halves of %d elements" % (list(eh.ne), axis, H))

    for src, dst in (("nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
                     ("nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight")):
        ti = need(src)
        want = (H,) if dst.endswith("embedding.weight") else (HD,)
        _expect(ti, want, src)
        out[dst] = (want, ti.type_id, writer.whole(ti, S(ti)), "rename")

    # head mixer (no block_inject: the mixer has four streams and no inject)
    for src, dst, ne in (("nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", (HD,)),
                         ("nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", (HD, LR)),
                         ("nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", (LR, HD))):
        ti = need(src)
        _expect(ti, ne, src)
        out[dst] = (ne, ti.type_id, writer.whole(ti, S(ti)), "rename")

    # the two per-layer hyper-connections
    for side, prefix in (("attn", "mtp.layers.0.attn_hyper_connection."),
                         ("ffn", "mtp.layers.0.mlp_hyper_connection.")):
        out.update(_hc_side(gguf, L, S, side, prefix, HD, LR, hc, blockers))

    # router, shared expert, shared-expert gate
    ti = need("ffn_gate_inp.weight")
    _expect(ti, (H, E), "ffn_gate_inp")
    out["mtp.layers.0.mlp.gate.weight"] = ((H, E), ti.type_id, writer.whole(ti, S(ti)), "rename")
    ti = need("ffn_gate_inp_shexp.weight")
    # the release stores the shared-expert gate as a 1-D [H]; the contract wants
    # [H, 1]. Same bytes, same order: a shape reinterpretation, not a requant.
    if list(ti.ne) == [H, 1]:
        _expect(ti, (H, 1), "ffn_gate_inp_shexp")
        out["mtp.layers.0.mlp.shared_expert_gate.weight"] = ((H, 1), ti.type_id,
                                                             writer.whole(ti, S(ti)), "rename")
    elif list(ti.ne) == [H]:
        out["mtp.layers.0.mlp.shared_expert_gate.weight"] = (
            (H, 1), ti.type_id, writer.whole(ti, S(ti)), "reshape:[H]->[H,1]")
        notes.append("ffn_gate_inp_shexp [%d] -> [%d,1] (same bytes)" % (H, H))
    else:
        raise PlanError("ffn_gate_inp_shexp has ne %s, expected [%d] or [%d,1]"
                        % (list(ti.ne), H, H))
    for src, dst, ne in (("ffn_gate_shexp.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight", (H, FS)),
                         ("ffn_up_shexp.weight", "mtp.layers.0.mlp.shared_expert.up_proj.weight", (H, FS)),
                         ("ffn_down_shexp.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight", (FS, H))):
        ti = need(src)
        _expect(ti, ne, src)
        out[dst] = (ne, ti.type_id, writer.whole(ti, S(ti)), "rename")

    # routed experts: down passes through, gate|up fused per expert (gate rows first)
    dn = need("ffn_down_exps.weight")
    _expect(dn, (FF, H, E), "ffn_down_exps")
    out["mtp.layers.0.mlp.experts.down_proj"] = ((FF, H, E), dn.type_id,
                                                 writer.whole(dn, S(dn)), "rename")
    g = need("ffn_gate_exps.weight")
    u = need("ffn_up_exps.weight")
    _expect(g, (H, FF, E), "ffn_gate_exps")
    _expect(u, (H, FF, E), "ffn_up_exps")
    if g.type_id != u.type_id:
        raise PlanError("ffn_gate_exps is %s and ffn_up_exps is %s: cannot fuse across types"
                        % (ggml_types.type_name(g.type_id), ggml_types.type_name(u.type_id)))
    gs = gguf.shards[g.shard]
    us = gguf.shards[u.shard]
    runs = []
    for e in range(E):
        runs.extend(writer.axis_piece_at(g, gs, 1, 0, FF, e).runs)
        runs.extend(writer.axis_piece_at(u, us, 1, 0, FF, e).runs)
    out["mtp.layers.0.mlp.experts.gate_up_proj"] = ((H, 2 * FF, E), g.type_id,
                                                    Piece(runs),
                                                    "fuse:ffn_gate_exps|ffn_up_exps per expert")
    notes.append("routed experts: gate_up_proj fused from %s gate_exps + up_exps, %d experts, "
                 "gate rows first in each expert slice" % (ggml_types.type_name(g.type_id), E))

    # attention
    for src, dst, ne in (("attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight", (H, 2 * NQ)),
                         ("attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight", (H, NKV)),
                         ("attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight", (H, NKV)),
                         ("attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight", (NQ, H)),
                         ("attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight", (D,)),
                         ("attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight", (D,))):
        ti = need(src)
        _expect(ti, ne, src)
        out[dst] = (ne, ti.type_id, writer.whole(ti, S(ti)), "rename")

    # indexer: q|k are separate in the release, one projection in the contract
    iq = need("indexer.q_proj.weight")
    ik = need("indexer.k_proj.weight")
    _expect(iq, (H, cfg["indexer_n_head"] * IHD), "indexer.q_proj")
    _expect(ik, (H, IHD), "indexer.k_proj")
    if iq.type_id != ik.type_id:
        raise PlanError("indexer.q_proj is %s and indexer.k_proj is %s: cannot fuse across types"
                        % (ggml_types.type_name(iq.type_id), ggml_types.type_name(ik.type_id)))
    fused = Piece(writer.axis_piece(iq, gguf.shards[iq.shard], 1, 0, iq.ne[1]).runs +
                  writer.axis_piece(ik, gguf.shards[ik.shard], 1, 0, ik.ne[1]).runs)
    out["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] = (
        (H, iq.ne[1] + ik.ne[1]), iq.type_id, fused, "fuse:indexer.q_proj|indexer.k_proj")
    for src, dst in (("indexer.q_norm.weight", "mtp.layers.0.self_attn.indexer.q_layernorm.weight"),
                     ("indexer.k_norm.weight", "mtp.layers.0.self_attn.indexer.k_layernorm.weight")):
        ti = need(src)
        _expect(ti, (IHD,), src)
        out[dst] = ((IHD,), ti.type_id, writer.whole(ti, S(ti)), "rename")

    # ---- compare with the engine contract: names/shapes must match, types are
    # carried over from the release and any difference is a blocker.
    want = contract(cfg)
    want_names = [w[0] for w in want]
    missing = [n for n in want_names if n not in out]
    extra = [n for n in out if n not in want_names]
    if missing:
        raise PlanError("MTP: contract tensors with no source: %s" % ", ".join(missing))
    if extra:
        raise PlanError("MTP: produced tensors outside the contract: %s" % ", ".join(extra))
    report = []
    for (name, type_name_contract, ne) in want:
        ne_out, type_id, _piece, op = out[name]
        if list(ne_out) != list(ne):
            raise PlanError("MTP: %s shape %s, contract %s" % (name, list(ne_out), list(ne)))
        src_type = ggml_types.type_name(type_id)
        entry = {"name": name, "ne": list(ne), "source_type": src_type,
                 "contract_type": type_name_contract, "op": op,
                 "type_matches": src_type == type_name_contract}
        report.append(entry)
        if src_type != type_name_contract:
            blockers.append({
                "tensor": name,
                "source_type": src_type,
                "contract_type": type_name_contract,
                "reason": "the release stores %s; q4x_mtp.cu contract()/MtpBlock require %s "
                          "(BF16 dense, F32 norms, Q2_0 routed experts). Left as %s: no "
                          "requantisation in this tool." % (src_type, type_name_contract, src_type),
            })
    plan = []
    for (name, type_name_contract, ne) in want:
        ne_out, type_id, piece, op = out[name]
        plan.append({"name": name, "ne": ne_out, "type_id": type_id, "piece": piece,
                     "op": op, "note": "" if type_name_contract == ggml_types.type_name(type_id)
                     else "type differs from contract: %s" % type_name_contract})
    return plan, report, blockers, notes
