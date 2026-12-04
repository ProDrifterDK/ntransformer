"""Byte-exact slicing + a streaming GGUF v3 writer.

A Piece is an ordered list of byte runs in source files. Writing a Piece to the
output copies the bytes verbatim (no dequantize/requantize anywhere), so a
split/fuse/rename is lossless by construction; repack.py still re-reads the
output and compares it against the source runs (--verify) so the claim is
measured, not asserted.
"""

import hashlib
import os
import struct

import ggml_types
import gguf_reader
from gguf_reader import GGUFError, align_up


class PlanError(RuntimeError):
    pass


class BoundaryError(PlanError):
    def __init__(self, name, ne, type_id, axis, boundary):
        blk = ggml_types.block_elems(type_id)
        below = 1
        for d in ne[:axis]:
            below *= int(d)
        elems = boundary * below
        PlanError.__init__(
            self,
            "%s: boundary %d along axis %d of ne %s is element %d, not a multiple of the "
            "%d-element %s block (%d %% %d = %d): refusing to approximate"
            % (name, boundary, axis, list(ne), elems, blk,
               ggml_types.type_name(type_id), elems, blk, elems % blk))


def _check_boundary(name, ti, axis, boundary):
    if boundary == 0:
        return
    ne = ti.ne
    if boundary < 0 or boundary > ne[axis]:
        raise PlanError("%s: boundary %d outside axis %d of ne %s"
                        % (name, boundary, axis, list(ne)))
    below = 1
    for d in ne[:axis]:
        below *= int(d)
    blk = ggml_types.block_elems(ti.type_id)
    if (boundary * below) % blk:
        raise BoundaryError(name, ne, ti.type_id, axis, boundary)


class Piece(object):
    """Ordered source byte runs: [(shard, abs_offset, length, source_name)]."""

    __slots__ = ("runs",)

    def __init__(self, runs=()):
        self.runs = list(runs)

    def nbytes(self):
        return sum(r[2] for r in self.runs)

    def sources(self):
        seen = []
        for r in self.runs:
            if r[3] not in seen:
                seen.append(r[3])
        return seen

    def __repr__(self):
        return "Piece(%d runs, %d B)" % (len(self.runs), self.nbytes())


def whole(ti, shard):
    return Piece([(shard, ti.abs_offset, ti.nbytes, ti.name)])


def axis_piece_at(ti, shard, axis, start, stop, outer_index):
    """One outer group's [start, stop) slice along `axis` (contiguous run)."""
    _check_boundary(ti.name, ti, axis, start)
    _check_boundary(ti.name, ti, axis, stop)
    ne = ti.ne
    below = 1
    for d in ne[:axis]:
        below *= int(d)
    blk = ggml_types.block_elems(ti.type_id)
    bpb = ggml_types.block_bytes(ti.type_id)
    stride = (ne[axis] * below // blk) * bpb
    off0 = (start * below // blk) * bpb
    length = ((stop * below // blk) * bpb) - off0
    return Piece([(shard, ti.abs_offset + outer_index * stride + off0, length, ti.name)])


def axis_piece(ti, shard, axis, start, stop):
    """Contiguous runs of the [start, stop) slice along `axis`, in source order."""
    _check_boundary(ti.name, ti, axis, start)
    _check_boundary(ti.name, ti, axis, stop)
    ne = ti.ne
    below = 1
    for d in ne[:axis]:
        below *= int(d)
    blk = ggml_types.block_elems(ti.type_id)
    bpb = ggml_types.block_bytes(ti.type_id)
    outer = 1
    for d in ne[axis + 1:]:
        outer *= int(d)
    stride = (ne[axis] * below // blk) * bpb
    off0 = (start * below // blk) * bpb
    length = ((stop * below // blk) * bpb) - off0
    runs = []
    for o in range(outer):
        base = ti.abs_offset + o * stride + off0
        runs.append((shard, base, length, ti.name))
    return Piece(runs)


def concat(pieces):
    runs = []
    for p in pieces:
        runs.extend(p.runs)
    return Piece(runs)


# --------------------------------------------------------------------- writer

def enc_string(s):
    b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(b)) + b


def enc_scalar(vtype, value):
    fmt = gguf_reader.SCALAR_FMT[vtype]
    return struct.pack(fmt, value)


def enc_kv_str(key, value):
    return enc_string(key) + struct.pack("<I", gguf_reader.T_STRING) + enc_string(value)


def enc_kv_u32(key, value):
    return enc_string(key) + struct.pack("<I", gguf_reader.T_UINT32) + enc_scalar(gguf_reader.T_UINT32, value)


class Writer(object):
    """Streams tensor data from Pieces into one GGUF v3 file."""

    def __init__(self, path, alignment=32):
        self.path = path
        self.alignment = alignment
        self.kv_blobs = []
        self.kv_keys = set()
        self.tensors = []          # list of dicts

    def add_kv_raw(self, key, raw):
        if key in self.kv_keys:
            return
        self.kv_keys.add(key)
        self.kv_blobs.append(raw)

    def add_kv(self, key, raw, replace=False):
        if key in self.kv_keys and not replace:
            raise PlanError("duplicate metadata key %s" % key)
        if replace and key in self.kv_keys:
            self.kv_blobs = [b for b in self.kv_blobs if not self._blob_key(b) == key]
        self.kv_keys.add(key)
        self.kv_blobs.append(raw)

    @staticmethod
    def _blob_key(raw):
        n = struct.unpack_from("<Q", raw, 0)[0]
        return raw[8:8 + n].decode("utf-8", "surrogateescape")

    def add_tensor(self, name, ne, type_id, piece, op="copy", note=""):
        nb = ggml_types.nbytes(type_id, ne)
        if piece.nbytes() != nb:
            raise PlanError("%s: piece is %d B, ne %s at %s needs %d B"
                            % (name, piece.nbytes(), list(ne), ggml_types.type_name(type_id), nb))
        self.tensors.append({"name": name, "ne": tuple(int(d) for d in ne), "type_id": type_id,
                             "piece": piece, "op": op, "note": note})

    def _layout(self):
        header = 4 + 4 + 8 + 8
        header += sum(len(b) for b in self.kv_blobs)
        info_size = 0
        for t in self.tensors:
            info_size += len(enc_string(t["name"])) + 4 + 8 * len(t["ne"]) + 4 + 8
        header_end = header + info_size
        data_offset = align_up(header_end, self.alignment)
        off = 0
        for t in self.tensors:
            off = align_up(off, self.alignment)
            t["offset"] = off
            off += ggml_types.nbytes(t["type_id"], t["ne"])
        file_size = data_offset + off
        return header_end, data_offset, file_size

    def write(self, chunk):
        header_end, data_offset, file_size = self._layout()
        tmp = self.path + ".partial"
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        written = 0
        src_hashers = {}
        src_state = {}
        results = []
        try:
            with open(tmp, "wb", buffering=1 << 20) as f:
                f.write(gguf_reader.GGUF_MAGIC)
                f.write(struct.pack("<I", gguf_reader.GGUF_VERSION))
                f.write(struct.pack("<Q", len(self.tensors)))
                f.write(struct.pack("<Q", len(self.kv_blobs)))
                for blob in self.kv_blobs:
                    f.write(blob)
                for t in self.tensors:
                    f.write(enc_string(t["name"]))
                    f.write(struct.pack("<I", len(t["ne"])))
                    for d in t["ne"]:
                        f.write(struct.pack("<Q", d))
                    f.write(struct.pack("<I", t["type_id"]))
                    f.write(struct.pack("<Q", t["offset"]))
                pos = header_end
                if data_offset > pos:
                    f.write(b"\0" * (data_offset - pos))
                    pos = data_offset
                for t in self.tensors:
                    if t["offset"] > pos - data_offset:
                        pad = (data_offset + t["offset"]) - pos
                        f.write(b"\0" * pad)
                        pos += pad
                    h = hashlib.sha256()
                    for (shard, abs_off, length, src_name) in t["piece"].runs:
                        st = src_state.setdefault(src_name, {"next": None, "sequential": True,
                                                             "bytes": 0})
                        if st["next"] is not None and abs_off != st["next"]:
                            st["sequential"] = False
                        sh = src_hashers.get(src_name)
                        if sh is None:
                            sh = src_hashers[src_name] = hashlib.sha256()
                        for b in shard.chunks(abs_off, length, chunk):
                            f.write(b)
                            h.update(b)
                            sh.update(b)
                            pos += len(b)
                            written += len(b)
                            st["bytes"] += len(b)
                        st["next"] = abs_off + length
                    res = {
                        "name": t["name"],
                        "ne": list(t["ne"]),
                        "type": ggml_types.type_name(t["type_id"]),
                        "type_id": t["type_id"],
                        "bytes": ggml_types.nbytes(t["type_id"], t["ne"]),
                        "sha256": h.hexdigest(),
                        "op": t["op"],
                        "note": t["note"],
                        "sources": list(t["piece"].sources()),
                    }
                    results.append(res)
                if pos < file_size:
                    f.write(b"\0" * (file_size - pos))
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        src_summary = {}
        for name, h in src_hashers.items():
            st = src_state[name]
            src_summary[name] = {"bytes_copied": st["bytes"],
                                 "sha256_of_copied_stream": h.hexdigest(),
                                 "sequential": st["sequential"]}
        return {"path": self.path, "header_end": header_end, "data_offset": data_offset,
                "file_size": file_size, "tensor_bytes": written, "tensors": results,
                "sources": src_summary}


# --------------------------------------------------------------- verification

def stream_sha256(ti, shard, chunk):
    h = hashlib.sha256()
    for b in shard.chunks(ti.abs_offset, ti.nbytes, chunk):
        h.update(b)
    return h.hexdigest()


def compare_piece_to_output(out_path, out_offset, piece, chunk):
    """Compare the written output bytes with the source runs, chunk by chunk."""
    """Returns the number of bytes compared; raises PlanError on a mismatch."""
    fd = os.open(out_path, os.O_RDONLY)
    compared = 0
    try:
        pos = out_offset
        for (shard, abs_off, length, src_name) in piece.runs:
            sent = 0
            while sent < length:
                k = min(chunk, length - sent)
                got = os.pread(fd, k, pos + sent)
                want = shard.read(abs_off + sent, k)
                if got != want:
                    raise PlanError("output %s at %d differs from %s at %d"
                                    % (out_path, pos + sent, src_name, abs_off + sent))
                sent += k
            compared += length
            pos += length
    finally:
        os.close(fd)
    return compared
