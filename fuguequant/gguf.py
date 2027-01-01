"""Little-endian GGUF v3 floating tensors, without model-specific conversion.

Metadata values retain their exact wire encodings. Shapes exposed here follow
NumPy order, reversing only the dimension list in the GGUF tensor directory.
No tensor data is transposed.
"""

from __future__ import annotations

import math
import os
import stat
import struct
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import numpy as np

from .archive import _CHUNK, DTYPES, Reader, _finite
from .layout import MAX_HEADER, MAX_LEAVES, RAW, need

_FLOAT = {0: "F32", 1: "F16", 28: "F64", 30: "BF16"}
_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_RESERVED = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
_MAX_SIZE = (1 << 63) - 1


@contextmanager
def atomic_output(output):
    """Publish a new file on success. Never replace a pre-existing destination.

    The yielded binary w+b stream belongs to this context. A publish race
    fails closed. Non-Windows filesystems must support hard links.
    """
    dest = Path(output).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"refusing to overwrite {dest}")
    tmp = None
    try:
        with NamedTemporaryFile(mode="w+b", dir=dest.parent, prefix=".fq-", delete=False) as stream:
            tmp = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            os.rename(tmp, dest)  # Windows refuses to replace an existing destination.
        else:
            os.link(tmp, dest)
            tmp.unlink()
    except BaseException:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink()
        raise


class _Cursor:
    def __init__(self, stream):
        self.stream = stream
        self.pos = 0

    def take(self, n):
        need(0 <= n <= MAX_HEADER - self.pos, "GGUF header exceeds 64 MiB")
        data = self.stream.read(n)
        need(len(data) == n, "truncated GGUF header")
        self.pos += n
        return data

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def name(self, limit):
        n = self.u64()
        need(0 < n <= limit, "invalid GGUF name length")
        name = self.take(n).decode("utf-8")
        need("\0" not in name, "NUL in GGUF name")
        return name

    def value(self, kind):
        # Preserve the wire bytes including string lengths and array descriptors.
        # Some tokenizer strings contain individual bytes, not UTF-8 text.
        prefix, count = b"", 1
        if kind == 9:
            prefix = self.take(12)
            kind, count = struct.unpack("<IQ", prefix)
        if kind == 8:
            need(count <= (MAX_HEADER - self.pos) // 8, "excessive GGUF string count")
            raw = bytearray(prefix)
            for _ in range(count):
                length = self.take(8)
                raw.extend(length)
                raw.extend(self.take(struct.unpack("<Q", length)[0]))
            return bytes(raw)
        need(kind in _WIDTH, "unknown or nested GGUF metadata type")
        data = self.take(count * _WIDTH[kind])
        if kind == 7:
            need(data.count(0) + data.count(1) == count, "invalid GGUF boolean")
        return prefix + data


def _alignment(metadata):
    if "general.alignment" not in metadata:
        return 32
    kind, raw = metadata["general.alignment"]
    need(kind == 4 and len(raw) == 4, "expected UINT32 general.alignment")
    align = struct.unpack("<I", raw)[0]
    need(8 <= align <= 65536 and align & (align - 1) == 0, "invalid GGUF alignment")
    return align


def _metadata(cursor):
    need(cursor.take(8) == b"GGUF\x03\x00\x00\x00", "expected little-endian GGUF v3")
    n, m = cursor.u64(), cursor.u64()
    need(n <= MAX_LEAVES and m <= MAX_LEAVES, "excessive GGUF record count")
    meta = {}
    for _ in range(m):
        key = cursor.name(65535)
        need(key not in meta and key not in _RESERVED, "duplicate or reserved GGUF key")
        kind = cursor.u32()
        meta[key] = (kind, cursor.value(kind))
    _alignment(meta)
    return n, meta


def _stamp(st):
    need(stat.S_ISREG(st.st_mode), "expected a regular GGUF file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def metadata_only(template):
    """Return ordered {key: (GGUF value type, raw encoded value bytes)}.

    Only the fixed prefix and metadata are read. This helper does not validate
    tensor entries or their payloads and can also read quantized templates.
    """
    path = Path(template)
    stamp = _stamp(path.stat())
    with path.open("rb") as f:
        _, metadata = _metadata(_Cursor(f))
        need(_stamp(os.fstat(f.fileno())) == stamp, "GGUF source changed")
    return metadata


def _name_bytes(name, limit):
    need(isinstance(name, str) and "\0" not in name, "invalid GGUF name")
    data = name.encode("utf-8")
    need(0 < len(data) <= limit, "invalid GGUF name length")
    return struct.pack("<Q", len(data)) + data


def _shape(shape):
    need(
        isinstance(shape, (tuple, list))
        and 1 <= len(shape) <= 4
        and all(type(d) is int and 0 < d < 2**60 for d in shape)
        and math.prod(shape) < 2**60,
        "invalid GGUF shape",
    )


def build_header(metadata, tensors):
    """Return (padded v3 header, absolute offsets by name, padded file size).

    tensors maps each name to (GGML type ID, NumPy shape, payload byte count).
    Private wire type IDs can be serialized here. Only recognized floating
    types have their byte counts derived and checked by this helper.
    """
    need(isinstance(metadata, Mapping) and len(metadata) <= MAX_LEAVES, "invalid GGUF metadata")
    need(isinstance(tensors, Mapping) and len(tensors) <= MAX_LEAVES, "invalid GGUF tensors")
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, item in metadata.items():
        need(
            key not in _RESERVED and isinstance(item, tuple) and len(item) == 2,
            "invalid GGUF metadata entry",
        )
        kind, raw = item
        need(
            isinstance(kind, int)
            and not isinstance(kind, bool)
            and 0 <= kind <= 12
            and isinstance(raw, bytes)
            and len(raw) <= MAX_HEADER - len(header),
            "invalid GGUF metadata value",
        )
        value = _Cursor(BytesIO(raw))
        value.value(kind)
        need(value.pos == len(raw), "trailing bytes in GGUF metadata value")
        header.extend(_name_bytes(key, 65535))
        header.extend(struct.pack("<I", kind))
        header.extend(raw)
        need(len(header) <= MAX_HEADER, "GGUF header exceeds 64 MiB")
    alignment = _alignment(metadata)
    rel, total = {}, 0
    for name, item in tensors.items():
        need(isinstance(item, tuple) and len(item) == 3, "invalid GGUF tensor descriptor")
        kind, shape, nbytes = item
        _shape(shape)
        need(
            isinstance(kind, int)
            and not isinstance(kind, bool)
            and 0 <= kind < 2**32
            and type(nbytes) is int
            and 0 < nbytes <= _MAX_SIZE,
            "invalid GGUF tensor type or extent",
        )
        if kind in _FLOAT:
            need(math.prod(shape) * RAW[_FLOAT[kind]] == nbytes, "wrong GGUF float extent")
        header.extend(_name_bytes(name, 63))
        header.extend(struct.pack("<I", len(shape)))
        for dim in reversed(shape):
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", kind, total))
        need(len(header) <= MAX_HEADER, "GGUF header exceeds 64 MiB")
        rel[name] = total
        total += nbytes + (-nbytes % alignment)
        need(total <= _MAX_SIZE, "GGUF payload too large")
    header.extend(bytes(-len(header) % alignment))
    need(len(header) <= MAX_HEADER and len(header) + total <= _MAX_SIZE, "GGUF too large")
    return bytes(header), {key: len(header) + off for key, off in rel.items()}, len(header) + total


def _float_directory(stream, size):
    cur = _Cursor(stream)
    count, metadata = _metadata(cur)
    need(count > 0, "GGUF template has no tensors")
    need(not any(k.startswith("split.") for k in metadata), "split GGUF files are unsupported")
    kind, arch = metadata.get("general.architecture", (None, b""))
    need(kind == 8 and arch[8:] and b"\0" not in arch[8:], "missing GGUF architecture")
    arch[8:].decode("utf-8")
    alignment = _alignment(metadata)
    relative = {}
    total = 0
    kinds = set()
    for _ in range(count):
        name = cur.name(63)
        need(name not in relative, "duplicate GGUF tensor name")
        rank = cur.u32()
        need(1 <= rank <= 4, "invalid GGUF rank")
        shape = tuple(cur.u64() for _ in range(rank))[::-1]
        _shape(shape)
        kind, offset = cur.u32(), cur.u64()
        need(kind in _FLOAT, f"{name}: need a floating GGUF tensor")
        kinds.add(kind)
        need(offset == total, "noncanonical GGUF tensor offset")
        length = RAW[_FLOAT[kind]] * math.prod(shape)
        relative[name] = (kind, shape, offset, length)
        total += length + (-length % alignment)
        need(total <= _MAX_SIZE, "GGUF payload too large")
    if "general.file_type" in metadata:
        tag, encoded = metadata["general.file_type"]
        need(tag == 4, "expected UINT32 general.file_type")
        declared = struct.unpack("<I", encoded)[0]
        need(
            (declared == 0 and kinds == {0})
            or (declared == 1 and 1 in kinds)
            or (declared == 32 and 30 in kinds),
            "inconsistent or quantized GGUF file_type",
        )
    need(not any(cur.take(-cur.pos % alignment)), "nonzero GGUF directory padding")
    need(cur.pos + total == size, "incorrect GGUF file size including final alignment")
    records = {
        name: (kind, shape, cur.pos + offset, nbytes)
        for name, (kind, shape, offset, nbytes) in relative.items()
    }
    return metadata, records, alignment, cur.pos


class GgufSource:
    """Single regular local file with only F32, F16, BF16 or F64 GGUF tensors."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._stamp = _stamp(self.path.stat())
        self.size = self._stamp[2]
        self._lock = RLock()
        self._file = self.path.open("rb")
        try:
            self.metadata, self.records, self.alignment, self.header_bytes = _float_directory(
                self._file, self.size
            )
            self.specs = {
                name: (_FLOAT[kind], shape) for name, (kind, shape, _, _) in self.records.items()
            }
            self.check_stamps()
        except BaseException:
            self.close()
            raise

    def check_stamps(self):
        with self._lock:
            need(not self._file.closed, "closed GGUF source")
            need(
                _stamp(os.fstat(self._file.fileno())) == self._stamp == _stamp(self.path.stat()),
                "GGUF source changed",
            )

    def read(self, name, start, count):
        """Return a native flat C-order slice, preserving BF16 as uint16 bits."""
        with self._lock:
            self.check_stamps()
            kind, _, offset, nbytes = self.records[name]
            dtype = np.dtype(DTYPES[_FLOAT[kind]])
            n = nbytes // dtype.itemsize
            need(type(start) is int and 0 <= start <= n, "invalid GGUF element start")
            need(type(count) is int and 0 <= count <= n - start, "invalid GGUF element count")
            data = np.empty(count, dtype=dtype)
            self._file.seek(offset + start * dtype.itemsize)
            need(self._file.readinto(data) == data.nbytes, "short GGUF read")
            self.check_stamps()
            return data

    def close(self):
        with self._lock:
            self._file.close()

    def __enter__(self):
        self.check_stamps()
        return self

    def __exit__(self, *exc):
        self.close()


def _mapping(reader, template, names):
    available = reader.layout.by
    if names is None:
        names = {}
    need(isinstance(names, Mapping) and set(names) <= available.keys(), "unknown FQ names")
    inverse = {}
    for key, (label, shape, _) in available.items():
        dest = names.get(key, key)
        need(isinstance(dest, str) and dest not in inverse, "invalid or repeated GGUF target")
        need(
            template.specs.get(dest) == (label, tuple(shape)),
            f"{key}: GGUF tensor name, dtype or shape differs",
        )
        inverse[dest] = key
    need(inverse.keys() == template.specs.keys(), "incomplete GGUF tensor coverage")
    return inverse


def _replace(reader, template, output, names):
    inverse = _mapping(reader, template, names)
    tensors = {
        key: (kind, shape, nbytes) for key, (kind, shape, _, nbytes) in template.records.items()
    }
    header, offsets, size = build_header(template.metadata, tensors)
    need(size == template.size and len(header) == template.header_bytes, "wrong GGUF layout")
    digest = sha256()
    payload = 0
    with atomic_output(output) as f:

        def emit(data):
            need(f.write(data) == len(data), "short GGUF write")
            digest.update(data)

        emit(header)
        for key, (kind, shape, off, nbytes) in template.records.items():
            need(f.tell() == off == offsets[key], "wrong GGUF tensor position")
            label = _FLOAT[kind]
            length = math.prod(shape)
            for start in range(0, length, _CHUNK):
                count = min(length - start, _CHUNK)
                x = reader.read(inverse[key], start, count, native=True)
                need(x.shape == (count,) and x.dtype == DTYPES[label], "bad FQ tensor slice")
                _finite(x, label)
                emit(memoryview(x).cast("B"))
            need(f.tell() == off + nbytes, "incorrect decoded GGUF extent")
            payload += nbytes
            emit(bytes(-nbytes % template.alignment))
        need(f.tell() == size, "incorrect output GGUF length")
        template.check_stamps()
    return {
        "output": str(output),
        "bytes": size,
        "tensors": len(tensors),
        "header_bytes": len(header),
        "payload_bytes": payload,
        "padding_bytes": size - len(header) - payload,
        "sha256": digest.hexdigest(),
    }


def export(source, template, output, *, names=None, expected_sha256=None, **reader_options):
    """Decode FQ into a new ordinary floating GGUF using an exact trusted layout.

    names maps FQ names to GGUF names. Omitted names use identity. Every source
    and destination tensor must occur exactly once. No dtype, orientation or
    architecture conversion is inferred. The caller owns an already open reader.
    """
    from .io import _digest
    from .io import open as open_fq

    dest = Path(output)
    need(dest.suffix.lower() == ".gguf", "expected a .gguf output path")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"refusing to overwrite {dest}")
    with GgufSource(template) as original:
        if isinstance(source, Reader):
            need(not reader_options, "pass options when opening the FQ reader")
            if expected_sha256 is not None:
                wanted = _digest(expected_sha256)
                need(source.sha256() == wanted, "SHA-256 mismatch")
            return _replace(source, original, dest, names)
        with open_fq(source, expected_sha256=expected_sha256, **reader_options) as reader:
            return _replace(reader, original, dest, names)
