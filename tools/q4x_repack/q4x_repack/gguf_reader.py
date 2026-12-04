"""Minimal GGUF v3 reader/writer core: header, metadata, tensor infos, range IO.

No mmap of the whole file and no third-party packages: the header is parsed
through a small read-ahead buffer, tensor data is read with pread into
caller-sized chunks. A 35 GB shard is never mapped, so the resident set is
bounded by the chunk size (see repack.py --ram-mb).

Layout (GGUF v3, all little endian):
  magic "GGUF" | version u32 | n_tensors u64 | n_kv u64
  n_kv * (key string, type u32, value)
  n_tensors * (name string, n_dims u32, dims u64[n_dims], type u32, offset u64)
  pad to general.alignment | tensor data
Offsets of the tensor infos are relative to the (aligned) data section start,
exactly as the engine computes them in src/model/loader.cpp.
"""

import os
import re
import struct

import ggml_types

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# metadata value type ids
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, \
    T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)

SCALAR_SIZE = {
    T_UINT8: 1, T_INT8: 1, T_UINT16: 2, T_INT16: 2, T_UINT32: 4, T_INT32: 4,
    T_FLOAT32: 4, T_BOOL: 1, T_UINT64: 8, T_INT64: 8, T_FLOAT64: 8,
}

SCALAR_FMT = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h",
    T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_BOOL: "<B",
    T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}

INT_TYPES = (T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_UINT64, T_INT64)


class GGUFError(RuntimeError):
    pass


def align_up(x, a):
    if a <= 1:
        return x
    return (x + a - 1) & ~(a - 1)


def _prod(seq):
    n = 1
    for d in seq:
        n *= int(d)
    return n


class _Cursor:
    """Sequential reader with read-ahead over one file."""

    def __init__(self, fd, size, pos=0, bufsize=1 << 20):
        self.fd = fd
        self.size = size
        self.pos = pos
        self.buf = b""
        self.buf_off = 0
        self.bufsize = bufsize

    def _fill(self, need):
        if self.pos >= self.buf_off and self.pos + need <= self.buf_off + len(self.buf):
            return
        start = self.pos
        want = max(need, self.bufsize)
        if start + want > self.size:
            want = max(0, self.size - start)
        chunks = []
        got = 0
        while got < want:
            b = os.pread(self.fd, want - got, start + got)
            if not b:
                break
            chunks.append(b)
            got += len(b)
        self.buf = b"".join(chunks)
        self.buf_off = start
        if need > len(self.buf):
            raise GGUFError("short read at %d: wanted %d, got %d" % (start, need, len(self.buf)))

    def read(self, n):
        if n == 0:
            return b""
        self._fill(n)
        off = self.pos - self.buf_off
        out = self.buf[off:off + n]
        if len(out) != n:
            raise GGUFError("short read at %d: wanted %d, got %d" % (self.pos, n, len(out)))
        self.pos += n
        return out

    def skip(self, n):
        self.pos += n
        if self.pos > self.size:
            raise GGUFError("skip past EOF at %d > %d" % (self.pos, self.size))

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n)

    def string_len(self):
        return self.u64()


class TensorInfo(object):
    __slots__ = ("name", "ne", "type_id", "offset", "shard", "nbytes", "abs_offset")

    def __init__(self, name, ne, type_id, offset, shard, nbytes):
        self.name = name
        self.ne = tuple(int(d) for d in ne)
        self.type_id = int(type_id)
        self.offset = int(offset)
        self.shard = int(shard)
        self.nbytes = int(nbytes)
        self.abs_offset = 0

    @property
    def n_elements(self):
        return _prod(self.ne)

    def __repr__(self):
        return "TensorInfo(%s, ne=%s, type=%d, %d B)" % (
            self.name, list(self.ne), self.type_id, self.nbytes)


class Shard(object):
    def __init__(self, index, path):
        self.index = index
        self.path = path
        self.fd = None
        self.file_size = 0
        self.alignment = 32
        self.data_offset = 0
        self.header_end = 0
        self.tensors = []
        self.kv = {}
        self.kv_raw = {}      # key -> (abs_start, abs_end) of the whole record
        self.split_no = 0
        self.split_count = 1
        self.kv_counts = {}

    def open(self):
        self.fd = os.open(self.path, os.O_RDONLY)
        self.file_size = os.fstat(self.fd).st_size
        return self

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def read(self, offset, n):
        out = []
        got = 0
        while got < n:
            b = os.pread(self.fd, n - got, offset + got)
            if not b:
                raise GGUFError("short read in %s at %d (+%d of %d)" % (self.path, offset, got, n))
            out.append(b)
            got += len(b)
        return out[0] if len(out) == 1 else b"".join(out)

    def chunks(self, offset, n, chunk):
        while n > 0:
            k = min(chunk, n)
            yield self.read(offset, k)
            offset += k
            n -= k


# keys whose array payload is materialized instead of skipped. Everything else
# (notably tokenizer.tokens and tokenizer.merges) is skipped but still copied
# verbatim by the writer through kv_raw.
_MATERIALIZE_MAX = 8 << 20


class GGUFFile(object):
    def __init__(self):
        self.shards = []
        self.tensors = []
        self.by_name = {}
        self.kv = {}
        self.kv_raw = {}
        self.kv_counts = {}
        self.alignment = 32

    # ------------------------------------------------------------- opening
    @classmethod
    def open(cls, path):
        path = os.path.abspath(path)
        paths = cls.discover_shards(path)
        self = cls()
        for i, p in enumerate(paths):
            sh = Shard(i, p).open()
            self.shards.append(sh)
            self._parse_shard(sh)
        self._merge_kv()
        return self

    @staticmethod
    def discover_shards(path):
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
        if not m:
            return [path]
        count = int(m.group(2))
        if count <= 1:
            return [path]
        paths = []
        for i in range(1, count + 1):
            p = path[:m.start(1)] + ("%05d" % i) + path[m.end(1):]
            if not os.path.exists(p):
                raise GGUFError("shard %d of %d is missing: %s" % (i, count, p))
            paths.append(p)
        return paths

    def close(self):
        for s in self.shards:
            s.close()

    # ------------------------------------------------------------- parsing
    def _parse_shard(self, sh):
        cur = _Cursor(sh.fd, sh.file_size)
        magic = cur.read(4)
        if magic != GGUF_MAGIC:
            raise GGUFError("%s: not a GGUF file (magic %r)" % (sh.path, magic))
        version = cur.u32()
        if version != GGUF_VERSION:
            raise GGUFError("%s: GGUF version %d, this tool reads v%d"
                            % (sh.path, version, GGUF_VERSION))
        n_tensors = cur.u64()
        n_kv = cur.u64()

        for _ in range(n_kv):
            rec_start = cur.pos
            key = cur.string().decode("utf-8", "surrogateescape")
            vtype = cur.u32()
            value, elem_type, count = self._read_value(cur, key, vtype)
            sh.kv[key] = value
            sh.kv_raw[key] = (rec_start, cur.pos)
            if count is not None:
                sh.kv_counts[key] = count
            if key == "general.alignment" and isinstance(value, int):
                sh.alignment = value
            elif key == "split.no" and isinstance(value, int):
                sh.split_no = value
            elif key == "split.count" and isinstance(value, int):
                sh.split_count = value

        for _ in range(n_tensors):
            name = cur.string().decode("utf-8", "surrogateescape")
            n_dims = cur.u32()
            ne = [cur.u64() for _ in range(n_dims)]
            type_id = cur.u32()
            offset = cur.u64()
            sh.tensors.append((name, ne, type_id, offset))

        sh.header_end = cur.pos
        sh.data_offset = align_up(sh.header_end, sh.alignment)

        for (name, ne, type_id, offset) in sh.tensors:
            nb = ggml_types.nbytes(type_id, ne)
            ti = TensorInfo(name, ne, type_id, offset, sh.index, nb)
            ti.abs_offset = sh.data_offset + offset
            if ti.abs_offset + nb > sh.file_size:
                raise GGUFError(
                    "%s: tensor %s extends past EOF (%d + %d > %d); truncated download?"
                    % (sh.path, name, ti.abs_offset, nb, sh.file_size))
            if name in self.by_name:
                raise GGUFError("duplicate tensor name %s in shards" % name)
            self.tensors.append(ti)
            self.by_name[name] = ti

    def _read_value(self, cur, key, vtype):
        if vtype == T_STRING:
            return cur.string(), None, None
        if vtype == T_ARRAY:
            elem_type = cur.u32()
            count = cur.u64()
            size = SCALAR_SIZE.get(elem_type)
            materialize = size is not None and count * size <= _MATERIALIZE_MAX
            if materialize:
                fmt = SCALAR_FMT[elem_type]
                vals = [struct.unpack(fmt, cur.read(size))[0] for _ in range(count)]
                return vals, elem_type, count
            if elem_type == T_STRING:
                for _ in range(count):
                    n = cur.string_len()
                    cur.skip(n)
                return None, elem_type, count
            if size is None:
                raise GGUFError("unsupported array element type %d for key %s" % (elem_type, key))
            cur.skip(count * size)
            return None, elem_type, count
        if vtype in SCALAR_FMT:
            size = SCALAR_SIZE[vtype]
            v = struct.unpack(SCALAR_FMT[vtype], cur.read(size))[0]
            return v, None, None
        raise GGUFError("unsupported metadata type %d for key %s" % (vtype, key))

    def _merge_kv(self):
        if not self.shards:
            return
        # shard 0 carries the model metadata; later shards repeat general.* and
        # add split.no only.
        first = self.shards[0]
        self.kv = dict(first.kv)
        self.kv_counts = dict(first.kv_counts)
        for key, rng in first.kv_raw.items():
            self.kv_raw[key] = (0, rng[0], rng[1])
        self.alignment = first.alignment

    # ------------------------------------------------------------- access
    def tensor(self, name):
        return self.by_name.get(name)

    def names(self):
        return [t.name for t in self.tensors]

    def read_tensor_bytes(self, ti, max_bytes=None):
        if max_bytes is not None and ti.nbytes > max_bytes:
            raise GGUFError("tensor %s is %d B, above the %d B in-memory limit"
                            % (ti.name, ti.nbytes, max_bytes))
        return self.shards[ti.shard].read(ti.abs_offset, ti.nbytes)

    def kv_str(self, key, default=None):
        v = self.kv.get(key)
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        return default

    def kv_int(self, key, default=None):
        v = self.kv.get(key)
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (int, float)):
            return int(v)
        return default

    def kv_float(self, key, default=None):
        v = self.kv.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return default

    def total_tensor_bytes(self):
        return sum(t.nbytes for t in self.tensors)
