"""Local, streaming safetensors I/O for the dtypes supported by FugueQuant."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import struct
from contextlib import suppress
from pathlib import Path
from threading import RLock

import numpy as np

from .archive import _CHUNK, DTYPES, Reader
from .layout import MAX_HEADER, MAX_LEAVES, RAW, need

_SHARD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors")
_DEVICE = re.compile(r"(?i)(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\.")
_INDEX = "model.safetensors.index.json"


def _distinct(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError(f"invalid JSON number: {value}")


def _json(data):
    try:
        obj = json.loads(
            data.decode("utf-8"), object_pairs_hook=_distinct, parse_constant=_invalid_number
        )
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc
    need(isinstance(obj, dict), "expected a JSON object")
    return obj


def _name(key):
    need(key and "\0" not in key and key != "__metadata__", "invalid tensor name")
    key.encode("utf-8")  # Reject unpaired surrogates in JSON escape sequences.


def _length(prefix):
    need(len(prefix) == 8, "truncated safetensors prefix")
    n = struct.unpack("<Q", prefix)[0]
    need(0 < n <= MAX_HEADER, "invalid safetensors header length")
    return n


def parse_header(header: bytes, file_size: int) -> dict[str, tuple[str, tuple[int, ...], int, int]]:
    """Validate a complete length-prefixed header. Offsets are absolute file bytes."""
    need(isinstance(header, bytes), "expected header bytes")
    n = _length(header[:8])
    need(
        len(header) == n + 8
        and header[8:9] == b"{"
        and type(file_size) is int
        and len(header) <= file_size < 2**63,
        "inconsistent safetensors header or file length",
    )
    obj = _json(header[8:])
    meta = obj.pop("__metadata__", {})
    need(
        isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()),
        "invalid safetensors metadata",
    )
    for key, value in meta.items():
        key.encode("utf-8")
        value.encode("utf-8")
    need(0 < len(obj) <= MAX_LEAVES, "invalid tensor count")
    entries = {}
    spans = []
    for key, item in obj.items():
        _name(key)
        need(
            isinstance(item, dict) and set(item) == {"dtype", "shape", "data_offsets"},
            "invalid tensor entry",
        )
        dt, shape, offsets = item["dtype"], item["shape"], item["data_offsets"]
        need(isinstance(dt, str) and dt in DTYPES, f"{key}: unsupported dtype")
        need(
            isinstance(shape, list)
            and len(shape) <= 32
            and all(type(x) is int and 0 < x < 2**60 for x in shape)
            and math.prod(shape) < 2**60,
            f"{key}: invalid or empty tensor shape",
        )
        need(
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(x) is int for x in offsets),
            f"{key}: invalid offsets",
        )
        a, b = offsets
        need(
            0 <= a < b <= file_size - len(header) and b - a == math.prod(shape) * RAW[dt],
            f"{key}: invalid tensor extent",
        )
        spans.append((a, b))
        entries[key] = (dt, tuple(shape), len(header) + a, b - a)
    cursor = 0
    for a, b in sorted(spans):
        need(a == cursor, "gap or overlap in tensor data")
        cursor = b
    need(cursor + len(header) == file_size, "trailing safetensors data")
    return entries


def parse_index(data: bytes) -> dict[str, str]:
    """Return the tensor-to-shard map. Only portable, flat shard names are allowed."""
    need(isinstance(data, bytes) and 0 < len(data) <= MAX_HEADER, "invalid index length")
    refs = _json(data).get("weight_map")
    need(isinstance(refs, dict) and 0 < len(refs) <= MAX_LEAVES, "invalid weight_map")
    for key in refs:
        _name(key)
        need(isinstance(refs[key], str), "invalid shard name")
    names = set(refs.values())
    for name in names:
        need(
            len(name) <= 255 and _SHARD.fullmatch(name) and not _DEVICE.match(name),
            "unsafe shard name",
        )
    need(len({name.lower() for name in names}) == len(names), "ambiguous shard names")
    return refs


def _regular(path):
    st = path.stat()
    need(stat.S_ISREG(st.st_mode), "expected a regular file")
    return st


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _child(folder, name):
    child = (folder / name).resolve(strict=True)
    need(child.parent == folder, "source file escapes its directory")
    return child


def _locate(path, stamps):
    if path.is_dir():
        folder = path.resolve(strict=True)
        indexes = sorted(folder.glob("*.safetensors.index.json"))
        choices = indexes or sorted(folder.glob("*.safetensors"))
        need(len(choices) == 1, "expected a unique safetensors index or single file")
        path = _child(folder, choices[0].name)
    else:
        path = path.absolute()
    if path.suffix.lower() == ".safetensors":
        return None, [(None, path)]
    need(path.suffix.lower() == ".json", "expected safetensors file, index or directory")
    st = _regular(path)
    need(0 < st.st_size <= MAX_HEADER, "invalid index length")
    with path.open("rb") as f:
        data = f.read(st.st_size)
        need(len(data) == st.st_size and not f.read(1), "index size changed")
        need(_stamp(os.fstat(f.fileno())) == _stamp(st), "index changed during read")
    stamps[path] = _stamp(st)
    refs = parse_index(data)
    folder = path.parent.resolve(strict=True)
    files = [(name, _child(folder, name)) for name in sorted(set(refs.values()))]
    return refs, files


class SafeSource:
    """Read flat native slices from a single file or a local indexed checkpoint.

    Opening checks headers and the full indexed inventory. At most one shard
    handle is kept for subsequent reads. BF16 is represented by uint16 bits.
    """

    def __init__(self, path):
        self._lock = RLock()
        self._file = None
        self._path = None
        self._closed = False
        self._entries = {}
        self._stamps = {}
        refs, paths = _locate(Path(path), self._stamps)
        for name, shard in paths:
            st = _regular(shard)
            with shard.open("rb", buffering=0) as f:
                prefix = f.read(8)
                n = _length(prefix)
                need(n + 8 <= st.st_size, "truncated safetensors header")
                entries = parse_header(prefix + f.read(n), st.st_size)
                stamp = _stamp(os.fstat(f.fileno()))
                need(stamp == _stamp(st), "source changed while reading header")
            self._stamps[shard] = stamp
            for key, item in entries.items():
                need(
                    key not in self._entries and (refs is None or refs.get(key) == name),
                    f"{key}: duplicate, unindexed or misplaced tensor",
                )
                self._entries[key] = (shard, *item)
        need(refs is None or self._entries.keys() == refs.keys(), "missing indexed tensor")
        self.specs = {key: entry[1:3] for key, entry in self._entries.items()}

    def check_stamps(self):
        """Recheck file identities, sizes and mtimes, including any index."""
        for path, stamp in self._stamps.items():
            need(_stamp(_regular(path)) == stamp, f"source changed: {path.name}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            if self._file is not None:
                self._file.close()
                self._file = None

    def read(self, key: str, start: int, count: int) -> np.ndarray:
        """Return a contiguous one-dimensional array. start and count are in elements."""
        path, dt, _, offset, nbytes = self._entries[key]
        width = RAW[dt]
        size = nbytes // width
        need(type(start) is int and 0 <= start <= size, "invalid start")
        need(type(count) is int and 0 <= count <= size - start, "invalid count")
        with self._lock:
            need(not self._closed, "source is closed")
            if self._file is None or self._path != path:
                if self._file is not None:
                    self._file.close()
                    self._file = None
                self._file = path.open("rb", buffering=0)
                self._path = path
            f = self._file
            stamp = self._stamps[path]
            need(_stamp(os.fstat(f.fileno())) == stamp, "source changed before read")
            f.seek(offset + start * width)
            out = np.empty(count, dtype=DTYPES[dt])
            view = memoryview(out).cast("B")
            while view:
                got = f.readinto(view)
                need(got, "short safetensors read")
                view = view[got:]
            need(_stamp(os.fstat(f.fileno())) == stamp, "source changed during read")
        return out


def _groups(reader, limit):
    group = []
    size = 0
    for key in sorted(reader.layout.by):
        _name(key)
        dt, shape, _ = reader.layout.by[key]
        n = math.prod(shape) * RAW[dt]
        if group and limit is not None and size + n > limit:
            yield group
            group = []
            size = 0
        group.append((key, dt, shape, n))
        size += n
    if group:
        yield group


def _dump(obj):
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    need(len(data) <= MAX_HEADER, "safetensors header or index too large")
    return data


def _write_shard(reader, f, group):
    # Group membership is by name. Store wider dtypes first for natural alignment.
    ordered = sorted(group, key=lambda row: -RAW[row[1]])
    obj = {"__metadata__": {"format": "pt"}}
    payload = 0
    for key, dt, shape, n in ordered:
        obj[key] = {"dtype": dt, "shape": shape, "data_offsets": [payload, payload + n]}
        payload += n
    raw = _dump(obj)
    raw += b" " * (-len(raw) % 8)
    header = struct.pack("<Q", len(raw)) + raw
    need(f.write(header) == len(header), "short header write")
    for key, dt, shape, _ in ordered:
        size = math.prod(shape)
        for pos in range(0, size, _CHUNK):
            count = min(size - pos, _CHUNK)
            chunk = reader.read(key, pos, count, native=True)
            need(
                chunk.shape == (count,) and chunk.dtype == DTYPES[dt] and chunk.flags.c_contiguous,
                f"{key}: invalid decoded block",
            )
            need(f.write(memoryview(chunk).cast("B")) == chunk.nbytes, "short tensor write")
    need(f.tell() == len(header) + payload, "wrong shard length")
    return len(header), payload


def export(reader: Reader, output, *, max_shard_size: int | None = None) -> dict:
    """Export native weights into a new .safetensors file or new indexed directory.

    max_shard_size is the target payload bytes per shard, excluding headers and
    index. A tensor exceeding this limit gets its own shard. None means one shard.
    """
    need(
        max_shard_size is None or (type(max_shard_size) is int and max_shard_size > 0),
        "invalid shard size",
    )
    dest = Path(output)
    single = dest.suffix.lower() == ".safetensors"
    groups = list(_groups(reader, max_shard_size))
    need(groups, "empty tensor inventory")
    need(not single or len(groups) == 1, "multiple shards require a new directory")
    index = None if single else dest / _INDEX
    files = []
    refs = {}
    payload = headers = index_size = 0
    oversized = []
    if not single:
        dest.mkdir()
    try:
        for i, group in enumerate(groups, 1):
            path = dest if single else dest / f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            with path.open("xb") as f:
                files.append(path)
                h, n = _write_shard(reader, f, group)
            headers += h
            payload += n
            if max_shard_size is not None and n > max_shard_size:
                oversized.append(group[0][0])
            refs.update((key, path.name) for key, *_ in group)
        if index is not None:
            data = _dump({"metadata": {"total_size": payload}, "weight_map": refs})
            with index.open("xb") as f:
                files.append(index)
                index_size = f.write(data)
                need(index_size == len(data), "short index write")
        return {
            "output": str(dest),
            "bytes": payload + headers + index_size,
            "tensors": len(refs),
            "shards": len(groups),
            "payload_bytes": payload,
            "header_bytes": headers,
            "index_bytes": index_size,
            "index": str(index) if index is not None else None,
            "max_shard_size": max_shard_size,
            "oversized": oversized,
        }
    except BaseException:
        for path in reversed(files):
            with suppress(OSError):
                path.unlink()
        if not single:
            with suppress(OSError):
                dest.rmdir()  # Leave any files we did not create alone.
        raise
