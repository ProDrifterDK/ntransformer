#!/usr/bin/env python3
"""Q8c: settle P2's three indexer_score pools (layers 3/23/43) at the oracle-source level. stdlib only.

For every completed pool of every QSA layer, the pooled key is recomputed in Python from the ORACLE's
dumped raw keys (l1-oracle-cpu/indexer_k_raw-<l>.bin; P2's forced engine run used those same values)
with the arithmetic of llama.cpp's CPU graph (qwen4exp.cpp build_qsa_sel + ggml-cpu ops):
  F16 cache rounding of the members, ((k0+k1)+k2)+k3 in f32, * 0.25, rms_norm (double sum of float
  squares, mean as float, 1/sqrtf), * k_norm, NEOX rope over 64 dims at the pool's first position,
  F16 rounding when stored.
The rope's pair update is evaluated in two forms:
  fused   : what libggml-cpu.so executes (objdump: vmulss + vfmsub231ss / vmulss + vfmadd132ss):
            d0 = fma(x0, c, -rn(x1*s)),  d1 = fma(x0, s, rn(x1*c))
  unfused : d0 = rn(rn(x0*c) - rn(x1*s)), d1 = rn(rn(x0*s) + rn(x1*c))   (CUDA __fmul_rn/__fsub_rn)
and cos/sin as glibc cosf/sinf (ctypes, what ggml calls) or correctly rounded (double -> float).
For each variant: the pools whose stored F16 key differs from the fused/glibc reference.
The engine's measured pool errors (P2, forced run) are layer 3 pool 139, layer 23 pool 352, layer 43
pool 211 (and only those). A variant that predicts exactly that set explains them.

usage: pool_emulate.py <oracle dump dir> <model first split> <out.json> [max_pool]
"""
import ctypes
import json
import math
import struct
import sys
from fractions import Fraction

sys.path.insert(0, __import__("os").path.dirname(__file__))
from gguf_f32 import read_f32  # noqa: E402

libm = ctypes.CDLL("libm.so.6")
libm.cosf.restype = ctypes.c_float
libm.cosf.argtypes = [ctypes.c_float]
libm.sinf.restype = ctypes.c_float
libm.sinf.argtypes = [ctypes.c_float]
libm.sqrtf.restype = ctypes.c_float
libm.sqrtf.argtypes = [ctypes.c_float]
libm.powf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def f32_exact(fr):
    """Round an exact rational to the nearest f32 (ties to even), normal range only."""
    if fr == 0:
        return 0.0
    neg = fr < 0
    a = -fr if neg else fr
    e = math.floor(math.log2(a.numerator) - math.log2(a.denominator))
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    scaled = a / (Fraction(2) ** (e - 23))   # in [2^23, 2^24)
    q, r = divmod(scaled.numerator, scaled.denominator)
    if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q & 1):
        q += 1
    v = math.ldexp(q, e - 23)
    return -v if neg else v


def fma32(a, b, c):
    return f32_exact(Fraction(a) * Fraction(b) + Fraction(c))


# d0 / d1 forms: g = libggml-cpu's fusion, s = the other operand pair fused, u = no fusion
FORMS = {"swapped": ("s", "s"), **{f"d0{a}_d1{b}": (a, b) for a in "gsu" for b in "gsu"}}


def main():
    D, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
    max_pool = int(sys.argv[4]) if len(sys.argv) > 4 else 583
    d, kpool, n_rot, eps = 128, 4, 64, 1e-6
    half = n_rot // 2
    theta_scale = libm.powf(1e7, -2.0 / n_rot)
    eps32 = f32(eps)
    cos_g = lambda t: libm.cosf(t)
    sin_g = lambda t: libm.sinf(t)
    cos_c = lambda t: f32(math.cos(t))
    sin_c = lambda t: f32(math.sin(t))
    variants = {"fused_glibc": (True, cos_g, sin_g, "seq"), "unfused_glibc": (False, cos_g, sin_g, "seq"),
                "fused_crround": (True, cos_c, sin_c, "seq"), "unfused_crround": (False, cos_c, sin_c, "seq"),
                "fused_glibc_treerms": (True, cos_g, sin_g, "tree"),
                "unfused_glibc_treerms": (False, cos_g, sin_g, "tree"),
                "swapped_glibc": ("swapped", cos_g, sin_g, "seq"),
                "swapped_crround": ("swapped", cos_c, sin_c, "seq"),
                **{k: (k, cos_g, sin_g, "seq") for k in FORMS if k.startswith("d0")}}
    res = {"theta_scale": theta_scale, "layers": {}}
    for il in range(3, 48, 4):
        gamma = read_f32(model, f"blk.{il}.indexer.k_norm.weight")
        raw = open(f"{D}/indexer_k_raw-{il}.bin", "rb")
        diffs = {v: [] for v in variants if v != "fused_glibc"}
        near = []
        for j in range(max_pool):
            raw.seek(j * kpool * d * 4)
            k = struct.unpack("<%df" % (kpool * d), raw.read(kpool * d * 4))
            row = []
            for i in range(d):
                acc = f16(k[i])
                for m in range(1, kpool):
                    acc = f32(acc + f16(k[m * d + i]))
                row.append(f32(acc * 0.25))
            s = 0.0
            for x in row:
                s += f32(x * x)               # (ggml_float)(x*x): float product, double sum
            red = [f32(x * x) for x in row]   # the engine's k_qsa_pool: 128-thread double tree
            w = len(red) // 2
            while w > 0:
                for t in range(w):
                    red[t] += red[t + w]
                w //= 2
            normed = {}
            for name, ss in (("seq", s), ("tree", red[0])):
                mean = f32(ss / d)
                scale = f32(1.0 / libm.sqrtf(f32(mean + eps32)))
                normed[name] = [f32(f32(x * scale) * g) for x, g in zip(row, gamma)]
            pos = j * kpool
            keys = {}
            for v, (fused, cf, sf, rms) in variants.items():
                row = normed[rms]
                o = list(row)
                theta = f32(float(pos))
                pre = [None] * n_rot
                for kk in range(half):
                    c, sn = cf(theta), sf(theta)
                    x0, x1 = row[kk], row[kk + half]
                    f0, f1 = FORMS[fused] if fused in FORMS else (("g", "g") if fused else ("u", "u"))
                    a = {"g": lambda: fma32(x0, c, -f32(x1 * sn)), "s": lambda: fma32(-x1, sn, f32(x0 * c)),
                         "u": lambda: f32(f32(x0 * c) - f32(x1 * sn))}[f0]()
                    b = {"g": lambda: fma32(x0, sn, f32(x1 * c)), "s": lambda: fma32(x1, c, f32(x0 * sn)),
                         "u": lambda: f32(f32(x0 * sn) + f32(x1 * c))}[f1]()
                    o[kk], o[kk + half] = a, b
                    pre[kk], pre[kk + half] = a, b
                    theta = f32(theta * theta_scale)
                keys[v] = ([f16(x) for x in o], o)
            ref, ref_pre = keys["fused_glibc"]
            for v in diffs:
                kv = keys[v][0]
                els = [i for i in range(d) if kv[i] != ref[i]]
                if els:
                    diffs[v].append({"pool": j, "elements": els,
                                     "ref": [ref[i] for i in els], "variant": [kv[i] for i in els],
                                     "pre_ref": [ref_pre[i] for i in els], "pre_variant": [keys[v][1][i] for i in els]})
        res["layers"][il] = {v: {"n_pools_differ": len(x), "pools": [y["pool"] for y in x], "detail": x}
                             for v, x in diffs.items()}
        print(il, {v: [y["pool"] for y in x] for v, x in diffs.items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
