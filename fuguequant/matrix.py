"""Packet-resident matrix-vector products, with bounded scratch space."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import _codec
from .archive import DTYPES, _finite, bf16_float
from .layout import RAW, TARIFF, need, settings

# In positions. Divisible by every packet size. The reference path unpacks
# one such tile, the native kernel consumes one codeword or packet at a time.
_TILE = 65536
_BIND = object()


def _tile_size(backend, d, cols, bound):
    # Amortize the FFI for large bound matrices. Avoid moving reductions
    # across tile boundaries for matrices with non-aligned row strides.
    if bound and d and getattr(backend, "fused", False) and _TILE % cols == 0:
        return 1 << 23  # <= 65,536 packets at all rates
    return _TILE


class _Part(NamedTuple):
    data: bytes
    pos: int  # first logical position in the requested matrix
    count: int
    skip: int  # positions before it in the first packet
    d: int
    dtype: str


def _checked(part, backend, books):
    if part.d:
        if getattr(backend, "fused", False):
            backend._validate(part.data, part.d, books)
        else:
            _codec.validate(part.data, part.d, books[str(part.d)])
    else:
        _finite(np.frombuffer(part.data, DTYPES[part.dtype]), part.dtype)
    return part


def _parts(reader, key, start, n, cols, bound):
    dt = reader.layout.by[key][0]
    for run in reader.runs[key]:
        a = max(start, run.pos) - run.pos
        b = min(start + n, run.pos + run.n) - run.pos
        if a >= b:
            continue
        unit, width = TARIFF[run.d][:2] if run.d else (1, RAW[dt])
        tile = _tile_size(reader._backend, run.d, cols, bound)
        for i in range(a // unit * unit, b, tile):
            end = min(b, i + tile)
            skip = max(0, a - i)
            size = (end - i + unit - 1) // unit * width
            data = reader._read(run.offset + (i // unit) * width, size)
            part = _Part(data, run.pos + i + skip - start, end - i - skip, skip, run.d, dt)
            yield _checked(part, reader._backend, reader._books)


def _reference(part, rot, books):
    """Return the values of one tile and whether it uses rotated coordinates."""
    if not part.d:
        raw = np.frombuffer(part.data, DTYPES[part.dtype])
        return (bf16_float(raw) if part.dtype == "BF16" else raw), False
    # _checked has already validated these immutable bytes. Avoid another
    # comparison against every modulus on every query.
    span, width, _ = TARIFF[part.d]
    a = np.frombuffer(part.data, "u1").reshape(-1, width)
    words = a[:, :-2].reshape(-1, 16)
    gain = a[:, -2:].copy().view("<f2").astype("<f4")
    z = _codec._chart(words, gain, part.d, books[str(part.d)])
    if rot is not None and part.pos % 32 == 0 and not part.skip and part.count == len(a) * span:
        return z.ravel(), True
    return _codec.signed(_codec.walsh(z) * _codec.INV).ravel(), False


def _contract(flat, x, out, start):
    """Add a partial first row, whole middle rows and a partial last row."""
    row, col = divmod(start, x.size)
    if col:
        n = min(x.size - col, flat.size)
        out[row] += flat[:n] @ x[col : col + n]
        row += 1
        flat = flat[n:]
    rows, last = divmod(flat.size, x.size)
    if rows:
        out[row : row + rows] += flat[: rows * x.size].reshape(rows, x.size) @ x
    if last:
        out[row + rows] += flat[-last:] @ x[:last]


def _multiply(shape, parts, vector, backend, books):
    rows, cols = shape
    vector = np.asarray(vector)
    need(
        vector.shape == (cols,) and vector.dtype.kind in "fiu", f"expected a real ({cols},) vector"
    )
    native = getattr(backend, "fused", False)
    need(cols <= 0x7FFFFFFF or not native, "matrix too wide for native matvec")
    with np.errstate(over="raise", invalid="raise"):
        x = np.ascontiguousarray(vector, dtype="<f4")
        need(np.isfinite(x).all(), "nonfinite query")
        out = np.zeros(rows, "<f4")
        rot = None
        pos = 0
        for part in parts:
            need(part.pos == pos and 0 < part.count <= rows * cols - pos, "invalid matrix range")
            if part.d and cols % 32 == 0 and rot is None:
                rot = backend._rotate(x) if native else _codec.walsh(_codec.signed(x)) * _codec.INV
            if native and part.d:
                backend._accumulate(part, x, rot, out)
            else:
                a, transformed = _reference(part, rot, books)
                flat = a[part.skip : part.skip + part.count]
                _contract(flat, rot if transformed else x, out, pos)
            pos += part.count
        need(pos == rows * cols and np.isfinite(out).all(), "invalid matvec output")
        return out


class CompressedMatrix:
    """A read-only compressed snapshot created by Reader.bind or bind_packets.

    Products use FP32 and can differ from dense multiplication by rounding.
    No open file, decoded weight matrix or shared mutable scratch is retained.
    """

    __slots__ = ("_backend", "_books", "_parts", "_shape")

    def __init__(self, shape, parts, backend, *, _token=None):
        if _token is not _BIND:
            raise TypeError("use Reader.bind or bind_packets")
        self._shape = shape
        self._parts = tuple(parts)
        self._backend = backend
        self._books = settings("qm41")

    @property
    def shape(self):
        return self._shape

    @property
    def nbytes(self):
        """Bytes retained in raw/coded packets, including any shared boundary packets."""
        return sum(len(part.data) for part in self._parts)

    def matvec(self, vector):
        return _multiply(self.shape, self._parts, vector, self._backend, self._books)

    __matmul__ = matvec


def from_reader(reader, key, expert, *, rows=None, vector=_BIND):
    _, shape, _ = reader.layout.by[key]
    if expert is None:
        need(len(shape) == 2, "expected a matrix, or specify expert for a 3-D stack")
        start = 0
    else:
        need(
            len(shape) == 3 and type(expert) is int and 0 <= expert < shape[0],
            "invalid expert index",
        )
        shape = shape[1:]
        start = expert * math.prod(shape)
    if rows is not None:
        need(isinstance(rows, slice), "rows must be a contiguous slice")
        first, stop, step = rows.indices(shape[0])
        need(step == 1 and stop > first, "expected a nonempty contiguous row slice")
        start += first * shape[1]
        shape = (stop - first, shape[1])
    parts = _parts(reader, key, start, math.prod(shape), shape[1], vector is _BIND)
    if vector is _BIND:
        return CompressedMatrix(shape, parts, reader._backend, _token=_BIND)
    return _multiply(shape, parts, vector, reader._backend, reader._books)


def bind_packets(data, d, shape, *, backend=None):
    """Bind one rate of packed data, including the final zero-padded packet."""
    need(type(d) is int and d in TARIFF, "invalid coding dimension")
    need(
        isinstance(shape, (tuple, list))
        and len(shape) == 2
        and all(type(n) is int and n > 0 for n in shape),
        "expected positive row and column counts",
    )
    span, width, _ = TARIFF[d]
    n = math.prod(shape)
    view = memoryview(data).cast("B")
    need(len(view) == (n + span - 1) // span * width, "wrong packet length")
    books = settings("qm41")

    def parts():
        tile = _tile_size(backend, d, shape[1], True)
        for i in range(0, n, tile):
            count = min(n - i, tile)
            begin = i // span * width
            size = (count + span - 1) // span * width
            part = _Part(bytes(view[begin : begin + size]), i, count, 0, d, "BF16")
            yield _checked(part, backend, books)

    return CompressedMatrix(tuple(shape), parts(), backend, _token=_BIND)
