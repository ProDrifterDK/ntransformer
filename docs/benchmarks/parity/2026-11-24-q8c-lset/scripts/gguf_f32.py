#!/usr/bin/env python3
"""Minimal GGUF v3 reader (stdlib): find an F32 tensor by name across the splits of a model.
usage (module): read_f32(first_split_path, name) -> list[float]"""
import glob
import os
import struct

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _skip_val(f, t):
    if t in _SCALAR:
        f.read(struct.calcsize(_SCALAR[t]))
    elif t == 8:
        _str(f)
    elif t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _skip_val(f, et)
    else:
        raise ValueError(f"gguf value type {t}")


def tensors(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(nkv):
            k = _str(f)
            (t,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and t == 4:
                (align,) = struct.unpack("<I", f.read(4))
            else:
                _skip_val(f, t)
        out = {}
        for _ in range(nt):
            name = _str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            out[name] = (dims, typ, off)
        base = (f.tell() + align - 1) // align * align
    return out, base


def read_f32(first_split, name):
    pat = first_split.replace("00001-of-", "*-of-")
    for p in sorted(glob.glob(pat)) or [first_split]:
        ts, base = tensors(p)
        if name in ts:
            dims, typ, off = ts[name]
            assert typ == 0, f"{name} type {typ} is not F32"
            n = 1
            for d in dims:
                n *= d
            with open(p, "rb") as f:
                f.seek(base + off)
                return list(struct.unpack("<%df" % n, f.read(4 * n)))
    raise KeyError(name)
