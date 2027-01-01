"""Bind packet-aligned subsets of a v0.3.0 scientific archive.

The directory and complete descriptor are checked on open. Numerical packet
validation is local to each evaluation. For untrusted transport pass a trusted
expected_sha256, or call the original Reader.verify for full packet validation.
A bound request holds selected packets, statistics and indices, never samples.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

from fuguequant.archive import Reader
from fuguequant.layout import TARIFF

from ._coordinate_types import unambiguous
from ._frame import GROUP, MAX_ARCHIVE, MAX_SIDE, extract, parse_sidecar, unbits
from ._window_reader import WindowReader
from .codec import DATA, LEVELS, META, _check_csr, _means

__all__ = ["open_field"]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(x):
    unambiguous(x)
    return operator.index(x)


def _spans(ids):
    """Yield half-open spans of consecutive, sorted packet numbers."""
    if len(ids):
        ix = np.flatnonzero(np.diff(ids) != 1)
        for a, b in zip(np.r_[ids[0], ids[ix + 1]], np.r_[ids[ix] + 1, ids[-1] + 1]):
            yield int(a), int(b)


@dataclass(frozen=True)
class _Piece:
    start: int
    n: int
    d: int
    raw: bytes
    mean: np.ndarray
    scale: np.ndarray


class _Bound:
    def __init__(self, src, pieces, index, shape):
        self._decode = src._reader._backend.decode
        self._books = src._reader._books
        self._pieces = tuple(pieces)
        self._index = index
        self._dtype = src.dtype
        self.shape = shape
        self.packet_bytes = sum(len(p.raw) for p in pieces)
        self.packet_count = sum(len(p.raw) // TARIFF[p.d][1] for p in pieces)
        self.decoded_components = sum(p.n for p in pieces)
        self.statistics_bytes = sum(p.mean.nbytes + p.scale.nbytes for p in pieces)

    def __call__(self):
        y = np.empty(self.decoded_components, dtype="<f8")
        pos = 0
        with np.errstate(over="raise", invalid="raise"):
            for p in self._pieces:
                z = y[pos : pos + p.n]
                z[:] = self._decode(p.raw, p.d, self._books)[: p.n]
                z -= np.repeat(_means(z), GROUP)[: p.n]
                z *= np.repeat(p.scale, GROUP)[: p.n]
                z += np.repeat(p.mean, GROUP)[: p.n]
                pos += p.n
            # Component planes are separate. A normalization group can straddle
            # their boundary, so combine them only after projecting the packet.
            if self._dtype.kind == "c":
                out = np.empty(self.shape, self._dtype)
                out.real[...] = y[self._index[0]]
                out.imag[...] = y[self._index[1]]
            else:
                out = np.asarray(y[self._index[0]], dtype=self._dtype).reshape(self.shape)
                if out.size < y.size and np.shares_memory(out, y):
                    out = out.copy()
        _require(np.isfinite(out).all(), "nonfinite coordinates on reconstruction")
        return out


class _Stream:
    def __init__(self, source, backend, expected_sha256, fast_header):
        if type(fast_header) is not bool:
            raise TypeError("expected a boolean fast_header")
        cls = WindowReader if fast_header else Reader
        self._reader = r = cls(source, backend=backend, expected_sha256=expected_sha256)
        self.short_header = getattr(r, "short_header", False)
        self.closed = False
        try:
            _require(set(r.keys()) == {DATA, META}, "expected a scientific archive")
            _require(r.size <= MAX_ARCHIVE and r.layout.profile == "standard", "wrong profile")
            dt, shape, role = r.layout.by[META]
            _require(
                dt == "U8" and len(shape) == 1 and role == 0 and shape[0] <= MAX_SIDE + (1 << 20),
                "invalid descriptor",
            )
            self.size = r.size
            self.descriptor_bytes = shape[0]
            self.header_bytes = min(z.offset for rr in r.runs.values() for z in rr)
            self.meta, side = parse_sidecar(r.tensor(META, native=True).tobytes())
            m = self.meta
            self.shape = tuple(m["shape"])
            self.attrs = m["attrs"]
            self.dtype = np.dtype(m["dtype"])
            self._count = count = m["count"]
            self.bad = unbits(side, "bad", count) if "bad" in side else None
            self.mask = unbits(side, "mask", count) if m["use_mask"] else None
            if self.mask is not None and self.mask.any():
                _require(self.bad is not None and not (self.mask & ~self.bad).any(), "invalid mask")
            missing = int(self.bad.sum()) if self.bad is not None else 0
            self._saved = None
            if missing:
                saved = extract(side, "saved", "|u1", (missing * self.dtype.itemsize,))
                self._saved = saved
                ok = ~np.isfinite(saved.view(self.dtype))
                if self.mask is not None:
                    ok |= self.mask[self.bad]
                _require(ok.all(), "invalid protected samples")
            self.n = count - missing
            self._m = self.n * (2 if self.dtype.kind == "c" else 1)
            dt, dims, role = r.layout.by[DATA]
            _require(
                dt in ("F32", "F16", "BF16") and tuple(dims) == (self._m,) and self.n > 0 and role in LEVELS,
                "invalid residual stream",
            )
            runs = r.runs[DATA]
            pos = 0
            for z in runs:
                _require(z.pos == pos and pos % GROUP == 0 and z.d in LEVELS, "group boundary")
                pos += z.n
            _require(pos == self._m, "wrong stream length")
            # Logical level sequence, independent of full-packet/tail bookkeeping.
            self.levels = tuple(z.d for i, z in enumerate(runs) if not i or z.d != runs[i - 1].d)
            groups = (self._m + GROUP - 1) // GROUP
            self._mu = extract(side, "mean", "<f8", (groups,))
            self._scale = extract(side, "scale", "<f8", (groups,))
            _require(
                np.isfinite(self._mu).all()
                and np.isfinite(self._scale).all()
                and (self._scale > 0).all(),
                "invalid group statistics",
            )
            self.indptr = self.indices = None
            if m["kind"] == "csr":
                self.indptr = extract(side, "ptr", "<i4", (self.shape[0] + 1,))
                self.indices = extract(side, "col", "<i4", (count,))
                _check_csr(self.indptr, self.indices, self.shape, count)
            _require(all(k.startswith("aux/") and len(k) > 4 for k in side), "extra descriptor")
            self.aux = {k[4:]: v for k, v in side.items()}
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._reader.close()
        self.closed = True

    def _bind(self, coordinates, shape, interval):
        if self.closed:
            raise ValueError("closed archive")
        pieces = []
        if self.dtype.kind == "c":
            offsets = (0, self.n)
        else:
            offsets = (0,)
        for r in self._reader.runs[DATA]:
            unit, width, _ = TARIFF[r.d]
            if interval:
                parts = []
                a, b = coordinates
                for offset in offsets:
                    lo, hi = max(0, a + offset - r.pos), min(r.n, b + offset - r.pos)
                    if lo >= hi:
                        continue
                    first, end = lo // unit, (hi - 1) // unit + 1
                    if parts and parts[-1][1] >= first:
                        parts[-1] = (parts[-1][0], end)
                    else:
                        parts.append((first, end))
            else:
                slots = []
                for offset in offsets:
                    points = coordinates + offset - r.pos
                    slots.append(points[(points >= 0) & (points < r.n)] // unit)
                parts = _spans(np.unique(np.concatenate(slots)))
            for first, end in parts:
                start = r.pos + first * unit
                stop = r.pos + min(r.n, end * unit)
                g = slice(start // GROUP, (stop + GROUP - 1) // GROUP)
                raw = self._reader._read(r.offset + first * width, (end - first) * width)
                pieces.append(
                    _Piece(start, stop - start, r.d, raw, self._mu[g].copy(), self._scale[g].copy())
                )
        begins = np.array([p.start for p in pieces], np.int64)
        skipped = begins - np.cumsum([0] + [p.n for p in pieces[:-1]]) if pieces else begins
        indexes = []
        for offset in offsets:
            if interval:
                a, b = coordinates
                shift = (
                    0 if a == b else int(skipped[np.searchsorted(begins, a + offset, "right") - 1])
                )
                indexes.append(slice(a + offset - shift, b + offset - shift))
            else:
                points = coordinates + offset
                indexes.append(points - skipped[np.searchsorted(begins, points, "right") - 1])
        return _Bound(self, pieces, indexes, shape)

    def window(self, start, stop):
        """Bind [start, stop) in the compact stream of valid samples (not components)."""
        a, b = _integer(start), _integer(stop)
        _require(0 <= a <= b <= self.n, "invalid window")
        return self._bind((a, b), (b - a,), True)

    def gather(self, indices):
        """Bind flat original sample indices, or CSR storage indices. Reject missing values."""
        unambiguous(indices, ValueError)
        z = np.asarray(indices)
        if not z.size:
            z = np.empty(z.shape, dtype=np.int64)
        _require(z.dtype.kind in "iu", "integer coordinates required")
        _require(not z.size or (z.min() >= 0 and z.max() < self._count), "sample outside field")
        z = z.astype(np.int64, copy=False)
        if self.bad is not None:
            _require(not self.bad[z].any(), "masked or nonfinite sample requested")
            z = z - np.searchsorted(np.flatnonzero(self.bad), z)
        return self._bind(z, z.shape, False)


def open_field(path_or_bytes, backend=None, *, expected_sha256=None, fast_header=True):
    """Open an immutable v0.3.0 fqsci file. Bind in a context, evaluate even after closing.

    The complete sidecar, including auxiliary arrays, is read on open. Bind retains
    exactly the contacted packets and their statistics. Mixed d16/d32/d64 works.
    For a packed structured field the coordinates refer to the stored plane, not
    an inverse physical transform. Use the original structure API for that step.
    """
    return _Stream(path_or_bytes, backend, expected_sha256, fast_header)
