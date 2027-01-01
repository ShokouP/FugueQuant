"""Packing and random access for CPU weight arrays. No model code runs on load."""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import RLock

import numpy as np

from . import _codec, _search
from .layout import MAX_HEADER, RAW, TARIFF, Layout, need, settings

DTYPES = {
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "BOOL": "?",
    "I8": "i1",
    "U8": "u1",
    "I16": "<i2",
    "I32": "<i4",
    "I64": "<i8",
}
_LABELS = {np.dtype(v): k for k, v in DTYPES.items()}
_CHUNK = 256 * 1024


def bf16_bits(a):
    """Round a real array to BF16 (ties to even). Return little-endian uint16 bits."""
    x = np.asarray(a)
    need(x.dtype.kind in "fiu", "expected real values")
    with np.errstate(over="raise", invalid="raise"):
        v = x.astype("<f4", copy=False).view("<u4")
        result = ((v + np.uint32(0x7FFF) + ((v >> 16) & 1)) >> 16).astype("<u2")
    need(not ((result & 0x7F80) == 0x7F80).any(), "nonfinite or out-of-range BF16")
    return result


def bf16_float(bits):
    """Expand uint16 BF16 bit patterns to FP32. This is not a numeric integer cast."""
    x = np.asarray(bits)
    need(x.dtype.kind == "u" and x.dtype.itemsize == 2, "expected uint16 BF16 bits")
    return (x.astype("<u4") << 16).view("<f4")


def _arrays(state):
    need(isinstance(state, Mapping) and state, "expected a nonempty weight mapping")
    result = {}
    for key, a in state.items():
        need(isinstance(key, str) and key and "\0" not in key, "invalid tensor name")
        need(isinstance(a, np.ndarray), f"{key}: expected a NumPy array")
        if a.dtype.name == "bfloat16":
            a = a.view(np.uint16)
        dt = _LABELS.get(a.dtype.newbyteorder("<"))
        need(dt is not None and a.size > 0, f"{key}: unsupported or empty tensor")
        result[key] = (dt, a)
    return result


def plan(state, *, roles=None, profile="standard"):
    """Plan byte caps from array metadata only. No encoding or forward pass."""
    specs = {k: (dt, a.shape) for k, (dt, a) in _arrays(state).items()}
    return Layout.from_specs(specs, roles=roles, profile=profile)


def _finite(x, dt):
    if dt == "BF16":
        need(not ((x & 0x7F80) == 0x7F80).any(), "nonfinite BF16 value")
    elif dt.startswith("F"):
        need(np.isfinite(x).all(), "nonfinite floating-point value")


def encode_group(x, d, *, backend=None, adaptive=False, weights=None, metric=None):
    """Return a payload for 1,024 scalars, without a file header or padding."""
    a = np.asarray(x)
    need(
        a.size == 1024 and type(d) is int and d in TARIFF,
        "expected 1024 values and a coding dimension",
    )
    dt, a = _arrays({"group": a})["group"]
    need(dt in ("F32", "F16", "BF16"), "invalid group dtype")
    if weights is not None:
        weights = _search.broadcast_weights(weights, a.shape).reshape(-1)
    _finite(a, dt)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        return _search.encode(
            a.reshape(-1),
            dt,
            d,
            settings("qm41"),
            backend,
            adaptive=adaptive,
            weights=weights,
            metric=metric,
        )


def decode_group(payload, d):
    """Decode a single 1,024-position group into a flat FP32 array."""
    need(type(d) is int and d in TARIFF, "invalid coding dimension")
    n, b, _ = TARIFF[d]
    need(len(payload) == b * (1024 // n), "wrong group length")
    return _codec.decode(payload, d, settings("qm41"))


def _write(
    state,
    stream,
    *,
    cap=None,
    field_cap=None,
    roles=None,
    profile="standard",
    backend=None,
    adaptive=False,
    weights=None,
    metric=None,
):
    layout = plan(state, roles=roles, profile=profile)
    arrays = _arrays(state)
    receipt = layout.receipt(cap, field_cap)
    need(type(adaptive) is bool, "adaptive must be a boolean")
    need(metric is None or callable(metric), "metric must be callable")
    weights = {} if weights is None else weights
    need(
        isinstance(weights, Mapping) and set(weights) <= set(arrays),
        "weights must map known tensor names to error weights",
    )
    stats = None
    if adaptive or weights or metric is not None:
        stats = receipt["search"] = {"packets": 0, "searched": 0, "changed": 0}
    step = receipt["step"]
    books = settings(profile)
    checksum = sha256()

    def emit(data):
        need(stream.write(data) == len(data), "short write")
        checksum.update(data)

    emit(layout.header(step))
    for k, runs in layout.runs(step).items():
        dt, a = arrays[k]
        flat = a.reshape(-1, order="C")
        w = _search.broadcast_weights(weights[k], a.shape) if k in weights else None
        for run in runs:
            need(stream.tell() == run.offset, "payload position")
            for i in range(0, run.n, _CHUNK):
                n = min(_CHUNK, run.n - i)
                x = flat[run.pos + i : run.pos + i + n].astype(DTYPES[dt], copy=False)
                _finite(x, dt)
                if run.d == 0:
                    emit(x.tobytes())
                    continue
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    emit(
                        _search.encode(
                            x,
                            dt,
                            run.d,
                            books,
                            backend,
                            adaptive=adaptive,
                            metric=metric,
                            weights=None if w is None else w.flat[run.pos + i : run.pos + i + n],
                            stats=stats,
                        )
                    )
            need(stream.tell() == run.offset + run.size, "payload length")
    need(stream.tell() == receipt["bytes"], "archive length")
    receipt["sha256"] = checksum.hexdigest()
    return receipt


def dumps(state, **kwargs):
    """Compress named arrays to bytes. See pack for optional keyword arguments."""
    out = BytesIO()
    _write(state, out, **kwargs)
    return out.getvalue()


def pack(
    state,
    path,
    *,
    cap=None,
    field_cap=None,
    roles=None,
    profile="standard",
    backend=None,
    adaptive=False,
    weights=None,
    metric=None,
):
    """Write a new file and return its receipt. Existing paths are never overwritten.

    cap is an integer byte limit for this whole archive. With no limits the anchor
    layout is selected. Failure removes only the incomplete file opened here.
    Optional adaptive search, broadcastable weights by name and a vectorized
    packet metric affect the encoder only. No extra fields are serialized.
    """
    path = Path(path)
    f = path.open("xb")
    try:
        with f:
            receipt = _write(
                state,
                f,
                cap=cap,
                field_cap=field_cap,
                roles=roles,
                profile=profile,
                backend=backend,
                adaptive=adaptive,
                weights=weights,
                metric=metric,
            )
            f.flush()
            os.fsync(f.fileno())
        return receipt
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class Reader:
    """Context-managed reader for a local path or bytes, with packet-level slicing.

    On open the directory, embedded codec settings and physical length are checked.
    Supply a trusted expected_sha256 to check all bytes. verify() also decodes them.
    """

    def __init__(self, source, *, expected_sha256=None, backend=None):
        self._backend = backend or _codec
        self._lock = RLock()
        self._file = (
            BytesIO(source)
            if isinstance(source, (bytes, bytearray, memoryview))
            else Path(source).open("rb")  # noqa: SIM115 - closed by Reader.__exit__
        )
        try:
            if expected_sha256 is not None:
                need(
                    isinstance(expected_sha256, str) and self.sha256() == expected_sha256.lower(),
                    "SHA-256 mismatch",
                )
            self._parse()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._file.close()

    def _read(self, offset, size):
        with self._lock:
            self._file.seek(offset)
            blob = self._file.read(size)
        need(len(blob) == size, "truncated archive")
        return blob

    def sha256(self):
        with self._lock:
            self._file.seek(0)
            h = sha256()
            while block := self._file.read(1 << 20):
                h.update(block)
        return h.hexdigest()

    def _parse(self):
        top = self._read(0, 16)
        tag, t, n = struct.unpack("<4sIQ", top)
        nano = top[:8] == b"EPATG01\n"
        anchor = nano or top[:8] == b"EPATM01\n"
        need(anchor or tag in (b"EMB2", b"QM41"), "invalid file magic")
        need(0 < n <= MAX_HEADER, "invalid directory size")
        body = self._read(16, n)
        profile = "qm41" if tag == b"QM41" else "standard"
        if nano:
            need(
                sha256(top + body).hexdigest()
                == "99039e5658a6b5207d41e8c59b720d2177e0e3adc101d7278cf965433ab1e831",
                "unknown Nano directory",
            )
            profile = "nano"
        try:
            self.layout = Layout(json.loads(body.decode("utf-8")), profile)
        except RecursionError as e:
            raise ValueError("malformed directory") from e
        self.step = self.layout.anchor if anchor else t
        need(top + body == self.layout.header(self.step), "noncanonical or inconsistent directory")
        self.size = self._file.seek(0, 2)
        need(self.size == self.layout.cost(self.step)[0], "physical size mismatch")
        self.runs = self.layout.runs(self.step)
        self._books = settings(profile)

    def __iter__(self):
        return iter(self.layout.by)

    def keys(self):
        return self.layout.by.keys()

    def _chunks(self, key, start, end):
        dt, _, _ = self.layout.by[key]
        for run in self.runs[key]:
            a = max(start, run.pos) - run.pos
            b = min(end, run.pos + run.n) - run.pos
            if a >= b:
                continue
            unit, width = TARIFF[run.d][:2] if run.d else (1, RAW[dt])
            for p in range(a // unit * unit, b, _CHUNK):
                stop = min(b, p + _CHUNK)
                count = (stop - p + unit - 1) // unit
                data = self._read(run.offset + p // unit * width, count * width)
                if run.d:
                    x = self._backend.decode(data, run.d, self._books)
                else:
                    x = np.frombuffer(data, DTYPES[dt])
                    _finite(x, dt)
                yield x[max(a - p, 0) : stop - p]

    def read(self, key, start=0, count=None, *, native=False):
        """Read a flat slice. Coded values use FP32 unless native=True.

        Raw integer arrays remain integers. Raw BF16 becomes FP32 by default.
        Native BF16 is returned as uint16 bit patterns, including for coded tensors.
        """
        dt, shape, d = self.layout.by[key]
        n = math.prod(shape)
        need(type(start) is int and 0 <= start <= n, "invalid start")
        if count is None:
            count = n - start
        need(type(count) is int and 0 <= count <= n - start, "invalid count")
        dtype = DTYPES[dt] if native or (not d and dt != "BF16") else "<f4"
        out = np.empty(count, dtype=dtype)
        i = 0
        with np.errstate(over="raise", invalid="raise"):
            for chunk in self._chunks(key, start, start + count):
                if dt == "BF16":
                    if d and native:
                        chunk = bf16_bits(chunk)
                    if not d and not native:
                        chunk = bf16_float(chunk)
                out[i : i + len(chunk)] = chunk
                i += len(chunk)
        need(i == count, "incomplete range")
        return out

    def tensor(self, key, *, native=False):
        return self.read(key, native=native).reshape(self.layout.by[key][1])

    def matvec(self, key, vector, *, expert=None, rows=None):
        """Stream a matrix-vector product, optionally for a contiguous slice of rows."""
        from .matrix import from_reader

        return from_reader(self, key, expert, rows=rows, vector=vector)

    def bind(self, key, *, expert=None, rows=None):
        """Bind a validated matrix or row slice for repeated products, even after close."""
        from .matrix import from_reader

        return from_reader(self, key, expert, rows=rows)

    def state(self, *, native=False):
        return {key: self.tensor(key, native=native) for key in self.keys()}

    def verify(self):
        """Decode every packet in bounded chunks and return the byte ledger."""
        for k, (_, shape, _) in self.layout.by.items():
            total = sum(len(x) for x in self._chunks(k, 0, math.prod(shape)))
            need(total == math.prod(shape), "incomplete tensor")
        return dict(self.layout.receipt(step=self.step), sha256=self.sha256())


def unpack(source, *, native=False, expected_sha256=None, backend=None):
    """Read a complete archive into NumPy arrays. Use Reader for bounded access."""
    with Reader(source, expected_sha256=expected_sha256, backend=backend) as reader:
        return reader.state(native=native)
