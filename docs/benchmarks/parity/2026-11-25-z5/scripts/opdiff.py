"""Per-op attribution of the batched prefill against the llama.cpp CPU oracle (free-running, same prompt).
usage: opdiff.py ORACLE_DIR ENGINE_DIR T [n_layers]
Both dirs hold <name>-<layer>[.dup1].bin f32 files of T rows (ne0 fastest). Walks the ops in execution
order and prints, per op, the rows bitwise equal to the oracle, the first unequal row, and rel-L2 at
row 0 and the median over rows; then the first op whose row 0 differs (the first mismatch on a token
with no history) and, per op name, the layer-median rel-L2."""
import os
import sys
import numpy as np

od, ed, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
NL = int(sys.argv[4]) if len(sys.argv) > 4 else 48
GDN_OPS = ["linear_attn_qkv_mixed", "z", "conv_output_silu", "q_conv_predelta", "k_conv_predelta", "beta_sigmoid", "gate", "attn_output", "final_output", "linear_attn_out"]
ATT_OPS = ["Qcur_full", "attn_gated", "attn_output"]
FFN_OPS = ["hc_mixed.dup1", "ffn_moe_topk", "ffn_moe_weights_norm", "ffn_out"]


def load(d, key):
    p = os.path.join(d, key + ".bin")
    if not os.path.exists(p):
        return None
    a = np.fromfile(p, dtype=np.float32)
    if a.size % T:
        return None
    return a.reshape(T, -1)


first0 = None
per_name = {}
PLE_OPS = ["ple_gate", "ple_gated_value", "ple_conv_out"]
for l in range(-1, NL):
    if l < 0:
        ops = ["ple_embd"]
    else:
        mixer = GDN_OPS if os.path.exists(os.path.join(od, "linear_attn_qkv_mixed-%d.bin" % l)) else ATT_OPS
        ple = PLE_OPS if os.path.exists(os.path.join(od, "ple_gate-%d.bin" % l)) else []
        ops = ple + ["hc_mixed"] + mixer + ["hc_combine"] + FFN_OPS + ["hc_combine.dup1"]
    for op in ops:
        name, _, dup = op.partition(".")
        key = ("%s-%d%s" % (name, l, ("." + dup) if dup else "")) if l >= 0 else name
        o, e = load(od, key), load(ed, key)
        if o is None and e is None:
            continue
        if o is None or e is None or o.shape != e.shape:
            print("%-30s missing or shape differs (%s / %s)" % (key, None if o is None else o.shape,
                                                               None if e is None else e.shape))
            continue
        eq = np.all(o.view(np.uint32) == e.view(np.uint32), axis=1)
        o64, e64 = o.astype(np.float64), e.astype(np.float64)
        den = np.linalg.norm(o64, axis=1)
        den[den == 0] = 1
        rel = np.linalg.norm(e64 - o64, axis=1) / den
        fu = int(np.argmin(eq)) if not eq.all() else -1
        if name == "ffn_moe_topk":   # ids: compare as sets per row (the order is the oracle's rank order)
            same_set = np.array([set(o[t]) == set(e[t]) for t in range(T)])
            extra = " same-set rows %d/%d" % (same_set.sum(), T)
        else:
            extra = ""
        print("%-30s bitwise rows %3d/%d first-unequal %4d rel row0 %.3e median %.3e%s" %
              (key, eq.sum(), T, fu, rel[0], np.median(rel), extra))
        if first0 is None and not eq[0]:
            first0 = key
        per_name.setdefault(op, []).append(np.median(rel))
print("first op whose row 0 differs from the oracle:", first0)
for op, v in per_name.items():
    print("  %-24s layer-median of the row-median rel-L2 %.3e (layers %d)" % (op, float(np.median(v)), len(v)))
