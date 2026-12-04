"""GGML tensor type geometry and reference dequantizers.

Standard library only. The type ids and block sizes are the ones ggml uses on
disk (see llama.cpp ggml/include/ggml.h, enum ggml_type) and the ones the engine
mirrors in src/core/types.h (GGMLType) and src/model/loader.cpp
(ggml_type_nbytes).

A quantized type stores `block_elems` weights in `type_size` bytes. A tensor's
byte size is therefore prod(ne)/block_elems*type_size, which is only defined
when every dimension product is a multiple of block_elems. That property is the
whole basis of the byte-exact split rule in recipe.py.
"""

# name -> (ggml type id, elements per block, bytes per block)
TYPES = {
    "F32":     (0,  1,   4),
    "F16":     (1,  1,   2),
    "Q4_0":    (2,  32,  18),
    "Q4_1":    (3,  32,  20),
    "Q5_0":    (6,  32,  22),
    "Q5_1":    (7,  32,  24),
    "Q8_0":    (8,  32,  34),
    "Q8_1":    (9,  32,  40),
    "Q2_K":    (10, 256, 84),
    "Q3_K":    (11, 256, 110),
    "Q4_K":    (12, 256, 144),
    "Q5_K":    (13, 256, 176),
    "Q6_K":    (14, 256, 210),
    "Q8_K":    (15, 256, 292),
    "IQ2_XXS": (16, 256, 66),
    "IQ2_XS":  (17, 256, 74),
    "IQ3_XXS": (18, 256, 98),
    "IQ1_S":   (19, 256, 50),
    "IQ4_NL":  (20, 32,  18),
    "IQ3_S":   (21, 256, 110),
    "IQ2_S":   (22, 256, 82),
    "IQ4_XS":  (23, 256, 136),
    "I8":      (24, 1,   1),
    "I16":     (25, 1,   2),
    "I32":     (26, 1,   4),
    "I64":     (27, 1,   8),
    "F64":     (28, 1,   8),
    "IQ1_M":   (29, 256, 56),
    "BF16":    (30, 1,   2),
    "MXFP4":   (39, 32,  17),
    "Q2_0":    (42, 64,  18),
}

BY_ID = {tid: (name, blk, size) for name, (tid, blk, size) in TYPES.items()}


class GGMLTypeError(ValueError):
    pass


def type_name(tid):
    if tid not in BY_ID:
        return "type_%d" % tid
    return BY_ID[tid][0]


def type_id(name):
    if name not in TYPES:
        raise GGMLTypeError("unknown ggml type name %r" % (name,))
    return TYPES[name][0]


def block_elems(tid):
    if tid not in BY_ID:
        raise GGMLTypeError("unsupported ggml type id %d" % tid)
    return BY_ID[tid][1]


def block_bytes(tid):
    if tid not in BY_ID:
        raise GGMLTypeError("unsupported ggml type id %d" % tid)
    return BY_ID[tid][2]


def nbytes(tid, ne):
    """Bytes of a tensor with the given ne (ggml order: ne[0] innermost)."""
    n = 1
    for d in ne:
        n *= int(d)
    blk = block_elems(tid)
    if n % blk:
        raise GGMLTypeError(
            "%s tensor with ne %s has %d elements, not a multiple of the %d-element block"
            % (type_name(tid), list(ne), n, blk))
    return (n // blk) * block_bytes(tid)


# ---------------------------------------------------------------- dequantizers
# Only the types the release and the tests use. Each returns a list of floats
# for exactly `n` elements (n a multiple of the block size).

import struct


def _f16(b, off=0):
    return struct.unpack_from("<e", b, off)[0]


def _bf16(u16):
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def _get_scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return d, m


def dequant(tid, data, n):
    """Dequantize n elements from `data`. Raises for unsupported types."""
    name = type_name(tid)
    blk = block_elems(tid)
    if n % blk:
        raise GGMLTypeError("dequant of %d elements with block %d" % (n, blk))
    if name == "F32":
        return list(struct.unpack_from("<%df" % n, data, 0))
    if name == "F16":
        return list(struct.unpack_from("<%de" % n, data, 0))
    if name == "BF16":
        return [_bf16(u) for u in struct.unpack_from("<%dH" % n, data, 0)]
    if name == "Q8_0":
        out = []
        for b0 in range(0, n // 32):
            off = b0 * 34
            d = _f16(data, off)
            q = struct.unpack_from("<32b", data, off + 2)
            out.extend(d * v for v in q)
        return out
    if name == "Q4_0":
        out = []
        for b0 in range(0, n // 32):
            off = b0 * 18
            d = _f16(data, off)
            qs = data[off + 2:off + 18]
            for i in range(16):
                out.append(d * ((qs[i] & 0xF) - 8))
            for i in range(16):
                out.append(d * ((qs[i] >> 4) - 8))
        return out
    if name == "Q5_0":
        out = []
        for b0 in range(0, n // 32):
            off = b0 * 22
            d = _f16(data, off)
            qh = struct.unpack_from("<I", data, off + 2)[0]
            qs = data[off + 6:off + 22]
            for i in range(16):
                hi = 16 if (qh >> i) & 1 else 0
                out.append(d * (((qs[i] & 0xF) | hi) - 16))
            for i in range(16):
                hi = 16 if (qh >> (i + 12)) & 1 else 0
                out.append(d * (((qs[i] >> 4) | hi) - 16))
        return out
    if name == "Q4_K":
        out = []
        for b0 in range(0, n // 256):
            off = b0 * 144
            d = _f16(data, off)
            dmin = _f16(data, off + 2)
            scales = data[off + 4:off + 16]
            qs = data[off + 16:off + 144]
            for j in range(0, 256, 64):
                sc0, m0 = _get_scale_min_k4(j // 64 * 2, scales)
                sc1, m1 = _get_scale_min_k4(j // 64 * 2 + 1, scales)
                ql = qs[(j // 64) * 32:(j // 64) * 32 + 32]
                for l in range(32):
                    out.append(d * sc0 * (ql[l] & 0xF) - dmin * m0)
                for l in range(32):
                    out.append(d * sc1 * (ql[l] >> 4) - dmin * m1)
        return out
    if name == "Q5_K":
        out = []
        for b0 in range(0, n // 256):
            off = b0 * 176
            d = _f16(data, off)
            dmin = _f16(data, off + 2)
            scales = data[off + 4:off + 16]
            qh = data[off + 16:off + 48]
            qs = data[off + 48:off + 176]
            for c in range(4):
                sc0, m0 = _get_scale_min_k4(c * 2, scales)
                sc1, m1 = _get_scale_min_k4(c * 2 + 1, scales)
                ql = qs[c * 32:c * 32 + 32]
                # qh does not advance: element l of each 64-block reads bit 2c
                # (low nibble half) and 2c+1 (high nibble half) of qh[l]
                mask0 = 1 << (2 * c)
                mask1 = 2 << (2 * c)
                for l in range(32):
                    five = (ql[l] & 0xF) + (16 if (qh[l] & mask0) else 0)
                    out.append(d * sc0 * five - dmin * m0)
                for l in range(32):
                    five = (ql[l] >> 4) + (16 if (qh[l] & mask1) else 0)
                    out.append(d * sc1 * five - dmin * m1)
        return out
    raise GGMLTypeError("no reference dequantizer for %s" % name)
