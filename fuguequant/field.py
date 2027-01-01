"""A progressive scientific field stored as an ordinary, named FQ archive.

The format uses original codewords as-is. Raw arrays pay for the shape,
group gains and exact sparse entries. Layers follow in prefix order.
"""

from __future__ import annotations

import math
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from . import _codec, _search, physics
from .archive import DTYPES, Reader, bf16_float
from .layout import TARIFF, Layout, need, settings

_META = "field/v1/0/header"
_INDEX = "field/v1/0/indices"
_EXACT = "field/v1/0/values"
_MAX_LAYERS = 32
_CHUNK = 65536


def _layer(i):
    return f"field/v1/1/{i:02d}/gain", f"field/v1/1/{i:02d}/residual"


def _layout(shape, precision, group, count, layers):
    n = math.prod(shape)
    need(1 <= len(shape) <= 32 and min(shape) > 0 and n < 2**60, "invalid field shape")
    need(precision in (4, 8) and 0 <= group <= 2**60 and 0 <= count <= n, "invalid field header")
    need(
        1 <= len(layers) <= _MAX_LAYERS and all(type(d) is int and d in TARIFF for d in layers),
        "expected 1 to 32 coding dimensions",
    )
    profile = "qm41" if 128 in layers else "standard"
    dt = "F64" if precision == 8 else "F32"
    specs = {_META: ("I64", (len(shape) + 2,))}
    if count:
        specs[_INDEX] = ("I32" if n <= 2**31 else "I64", (count,))
        specs[_EXACT] = (dt, (count,))
    roles = {}
    for i, d in enumerate(layers):
        gain, code = _layer(i)
        if group:
            specs[gain] = (dt, ((n + group - 1) // group,))
        # QM41 represents a d=64 run as one padded expert and a d=128 run
        # as a phrase table. The logical extent always comes from _META.
        coded_shape = shape
        if d == 128:
            coded_shape = ((n + 127) // 128, 128)
        if d == 64 and profile == "qm41":
            coded_shape = (1, (n + 1023) // 1024, 1024)
        specs[code] = ("BF16", coded_shape)
        roles[code] = d
    return Layout.from_specs(specs, roles=roles, profile=profile)


def _source(array):
    x = np.asarray(array)
    if x.dtype.name == "bfloat16":
        x = x.view(np.uint16)
    if x.dtype.kind == "u" and x.itemsize == 2:
        x = bf16_float(x)
    need(
        x.dtype.kind == "f" and x.itemsize in (2, 4, 8) and x.ndim and x.size,
        "expected a nonempty floating-point field",
    )
    need(np.isfinite(x).all(), "nonfinite field")
    return x.astype("<f8" if x.itemsize == 8 else "<f4", copy=False, order="C")


def _count(outliers, shape):
    if type(outliers) is int:
        need(0 <= outliers <= math.prod(shape), "invalid outlier count")
        return outliers
    mask = np.asarray(outliers)
    need(mask.dtype.kind == "b" and mask.shape == shape, "expected a count or Boolean outlier mask")
    return int(np.count_nonzero(mask))


def _indices(x, outliers, count):
    if not count:
        return np.empty(0, dtype=np.intp)
    if type(outliers) is not int:
        return np.flatnonzero(outliers)
    # Resolve absolute-value ties by original flat position, including +/-0.
    flat = x.ravel()
    a = np.abs(flat)
    a.partition(len(a) - count)
    cutoff = a[len(a) - count]
    del a
    keep = np.empty(len(flat), dtype=bool)
    for i in range(0, len(flat), _CHUNK):
        keep[i : i + _CHUNK] = np.abs(flat[i : i + _CHUNK]) > cutoff
    ties = count - int(keep.sum())
    # An all-zero sparse tensor can have billions of tied positions. Only
    # materialize tie indices for the current tile.
    for i in range(0, len(flat), _CHUNK):
        if not ties:
            break
        matches = np.flatnonzero(np.abs(flat[i : i + _CHUNK]) == cutoff)[:ties]
        keep[i + matches] = True
        ties -= len(matches)
    return np.flatnonzero(keep)


def _plan(shape, precision, layers, group_size, outliers, cap, field_cap):
    need(group_size is None or (type(group_size) is int and group_size > 0), "invalid group size")
    for limit in (cap, field_cap):
        need(limit is None or (type(limit) is int and limit >= 0), "invalid field budget")
    group = group_size or 0
    count = _count(outliers, shape)
    n = math.prod(shape)
    need(isinstance(layers, (list, tuple)), "layers must be a sequence of dimensions")
    layers = tuple(layers)
    args = (shape, precision, group, count)
    _layout(*args, layers)  # validate even layers excluded by the cap
    costs = []
    take = 0
    for k in range(1, len(layers) + 1):
        layout = _layout(*args, layers[:k])
        size, fields = layout.cost(layout.anchor)
        costs.append({"bytes": size, "fields": fields})
        if (cap is None or size <= cap) and (field_cap is None or fields <= field_cap):
            take = k
    need(take, f"below first layer: {costs[0]['bytes']} bytes, {costs[0]['fields']} fields")
    layout = _layout(*args, layers[:take])
    receipt = layout.receipt(step=layout.anchor)
    # Split out the optional cost. Raw gains are separate from the FP16
    # gain embedded in every coded packet (already in split["scales"]).
    raw = {
        "metadata": (len(shape) + 2) * 8,
        "indices": count * (4 if n <= 2**31 else 8),
        "exact_values": count * precision,
        "group_gains": take * ((n + group - 1) // group) * precision if group else 0,
    }
    need(sum(raw.values()) == receipt["split"]["raw"], "raw field costs")
    return layout, {
        "shape": list(shape),
        "layers": list(layers[:take]),
        "prefixes": costs,
        "outliers": count,
        "group_size": group_size,
        "cap": cap,
        "field_cap": field_cap,
        "bytes": receipt["bytes"],
        "fields": receipt["fields"],
        "split": receipt["split"],
        "raw_breakdown": raw,
        "unused": None if cap is None else cap - receipt["bytes"],
        "next_bytes": costs[take]["bytes"] if take < len(layers) else None,
    }


def plan_field(array, *, layers=(64,), group_size=None, outliers=0, cap=None, field_cap=None):
    """Account for each whole prefix including raw metadata, gains and outliers."""
    x = _source(array)
    return _plan(x.shape, x.itemsize, layers, group_size, outliers, cap, field_cap)[1]


def plan_field_shape(
    shape, dtype, *, layers=(64,), group_size=None, outliers=0, cap=None, field_cap=None
):
    """Price every prefix from metadata alone, without allocating the field."""
    need(
        isinstance(shape, (list, tuple)) and all(type(v) is int and v > 0 for v in shape),
        "invalid field shape",
    )
    dt = np.dtype(dtype)
    need(
        (dt.kind == "f" and dt.itemsize in (2, 4, 8)) or dt.name in ("uint16", "bfloat16"),
        "invalid field dtype",
    )
    return _plan(tuple(shape), max(dt.itemsize, 4), layers, group_size, outliers, cap, field_cap)[1]


def _gains(residual, group, dtype):
    """One max-abs per group with no full-size absolute-value workspace."""
    n, tail = divmod(len(residual), group)
    gains = np.empty(n + bool(tail), dtype=dtype)
    step = max(1, _CHUNK // group)
    for start in range(0, n, step):
        stop = min(start + step, n)
        tile = residual[start * group : stop * group].reshape(-1, group)
        gains[start:stop] = np.maximum(tile.max(axis=1), -tile.min(axis=1))
    if tail:
        last = residual[-tail:]
        gains[-1] = max(last.max(), -last.min())
    gains[gains == 0] = 1
    return gains


def _keep_improvements(payload, d, residual, delta, weights, metric):
    """A legal zero FP16 packet gain suppresses a non-improving increment."""
    span, width, _ = TARIFF[d]
    full, tail = divmod(len(residual), span)
    packets = np.frombuffer(payload, "u1").reshape(-1, width).copy()
    skipped = 0
    for i, count, n in ((0, full, span), (full, int(bool(tail)), tail)):
        if not count:
            continue
        sl = slice(i * span, i * span + count * n)
        target = residual[sl].reshape(count, n)
        update = delta[sl].reshape(count, n)
        a, b = _search._rescale_rows(target, update)
        keep = np.sum((a - b) ** 2, axis=1) < np.sum(a**2, axis=1)
        if weights is not None or metric is not None:
            if metric is not None:
                a, b = target, update
            w = (
                None
                if weights is None
                else _search._relative_weights(weights[sl].reshape(count, n))
            )
            before = _search._cost(a, np.zeros_like(a), w, metric)
            keep &= _search._cost(a, b, w, metric) <= before
        update[~keep] = 0
        packets[i : i + count, -2:][~keep] = 0
        skipped += int(np.sum(~keep))
    return packets.tobytes(), skipped


def _write_field(
    array,
    stream,
    *,
    layers=(64,),
    group_size=None,
    outliers=0,
    cap=None,
    field_cap=None,
    backend=None,
    adaptive=False,
    weights=None,
    metric=None,
):
    x = _source(array)
    layout, receipt = _plan(x.shape, x.itemsize, layers, group_size, outliers, cap, field_cap)
    indices = _indices(x, outliers, receipt["outliers"])
    w = None if weights is None else _search.broadcast_weights(weights, x.shape)
    books = settings(layout.profile)
    impl = backend or _codec
    checksum = sha256()
    runs = layout.runs(layout.anchor)

    def write(data):
        need(stream.write(data) == len(data), "short write")
        checksum.update(data)

    def raw(name, values):
        need(stream.tell() == runs[name][0].offset, "field offset")
        dtype = DTYPES[layout.by[name][0]]
        for start in range(0, len(values), _CHUNK):
            write(np.asarray(values[start : start + _CHUNK], dtype=dtype).tobytes())

    write(layout.header(layout.anchor))
    raw(_META, (group_size or 0, x.itemsize, *x.shape))
    if indices.size:
        raw(_INDEX, indices)
        raw(_EXACT, x.ravel()[indices])

    residual = x.ravel().astype(np.float64, copy=True)
    residual[indices] = 0
    receipt["suppressed_packets"] = []
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for i, d in enumerate(receipt["layers"]):
            gain, code = _layer(i)
            if group_size:
                # The gain used in the search is exactly the one we store.
                gains = _gains(residual, group_size, x.dtype)
                raw(gain, gains)
            need(stream.tell() == runs[code][0].offset, "field offset")
            skipped = 0
            for begin in range(0, x.size, _CHUNK):
                end = min(x.size, begin + _CHUNK)
                r = residual[begin:end]
                scale = (
                    gains[np.arange(begin, end) // group_size].astype(np.float64)
                    if group_size
                    else np.ones_like(r)
                )
                normalized = (r / scale).astype("<f4")
                left, right = np.searchsorted(indices, (begin, end))
                scale[indices[left:right] - begin] = 0  # protected at every prefix
                weight = None if w is None else w.flat[begin:end].astype(np.float64)
                buf = _search.encode(
                    normalized,
                    "F32",
                    d,
                    books,
                    impl,
                    adaptive=adaptive,
                    weights=weight,
                    metric=metric,
                    physical=(r, scale),
                )
                delta = impl.decode(buf, d, books)[: len(r)] * scale
                buf, removed = _keep_improvements(buf, d, r, delta, weight, metric)
                skipped += removed
                write(buf)
                r -= delta
            receipt["suppressed_packets"].append(skipped)
    need(stream.tell() == receipt["bytes"], "field length")
    return dict(receipt, sha256=checksum.hexdigest())


def encode_field(array, **options):
    """Encode one field to an ordinary .fq byte string. See pack_field."""
    stream = BytesIO()
    _write_field(array, stream, **options)
    return stream.getvalue()


def pack_field(array, path, **options):
    """Write an exclusive progressive archive, returning its exact receipt.

    layers is an ordered sequence of dimensions. group_size controls the
    optional external gain in flat positions. outliers is a top-k count or
    a Boolean mask. cap and field_cap select whole prefixes. adaptive,
    weights, metric and backend are optional encoder settings.
    """
    path = Path(path)
    stream = path.open("xb")
    try:
        with stream:
            receipt = _write_field(array, stream, **options)
            stream.flush()
            os.fsync(stream.fileno())
        return receipt
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class FieldReader:
    """Read a prefix of a field. Projections run only when explicitly supplied."""

    def __init__(self, source, *, backend=None, expected_sha256=None):
        self._reader = Reader(source, backend=backend, expected_sha256=expected_sha256)
        try:
            self._parse()
        except BaseException:
            self.close()
            raise

    def close(self):
        self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _parse(self):
        r = self._reader
        layout = r.layout
        dt, shape, d = layout.by.get(_META, (None, (), None))
        need(
            dt == "I64" and d == 0 and len(shape) == 1 and 3 <= shape[0] <= 34,
            "missing or invalid field metadata",
        )
        group, precision, *dims = r.read(_META).tolist()
        self.shape = tuple(dims)
        self.group_size = group or None
        self._precision = precision
        self.layers = tuple(
            layout.by[k][2] for _, k in map(_layer, range(_MAX_LAYERS)) if k in layout.by
        )
        self.outliers = math.prod(layout.by[_INDEX][1]) if _INDEX in layout.by else 0
        expected = _layout(self.shape, precision, group, self.outliers, self.layers)
        need(
            expected.header(expected.anchor) == layout.header(r.step),
            "inconsistent field directory",
        )
        if self.outliers:
            self._index = r.read(_INDEX)
            need(
                0 <= self._index[0]
                and self._index[-1] < math.prod(dims)
                and (self._index[1:] > self._index[:-1]).all(),
                "invalid sparse indices",
            )
            self._values = r.read(_EXACT)
        else:
            self._index = np.empty(0, dtype=np.intp)
            self._values = np.empty(0, dtype=np.float64)

    def _length(self, layers):
        if layers is None:
            return len(self.layers)
        need(type(layers) is int and 1 <= layers <= len(self.layers), "invalid layer count")
        return layers

    def _tiles(self, layers):
        n = math.prod(self.shape)
        group = self.group_size
        r = self._reader
        with np.errstate(over="raise", invalid="raise"):
            for begin in range(0, n, _CHUNK):
                end = min(n, begin + _CHUNK)
                tile = np.zeros(end - begin, dtype=np.float64)
                for i in range(layers):
                    gain, code = _layer(i)
                    x = r.read(code, begin, len(tile))
                    if group:
                        lo = begin // group
                        g = r.read(gain, lo, (end - 1) // group + 1 - lo)
                        need((g > 0).all(), "nonpositive group gain")
                        scale = g[np.arange(begin, end) // group - lo].astype(np.float64)
                        tile += x * scale
                    else:
                        tile += x
                left, right = np.searchsorted(self._index, (begin, end))
                tile[self._index[left:right] - begin] = self._values[left:right]
                need(np.isfinite(tile).all(), "nonfinite field")
                yield begin, tile

    def read(self, layers=None, *, constraints=None, atol=1e-9, max_iter=128):
        """Sum the requested prefix in FP64 and restore all protected entries."""
        length = self._length(layers)
        x = np.empty(math.prod(self.shape), dtype=np.float64)
        for begin, tile in self._tiles(length):
            x[begin : begin + len(tile)] = tile
        x = x.reshape(self.shape)
        if constraints is not None:
            fixed = None
            if self.outliers:
                fixed = np.zeros(self.shape, dtype=bool)
                fixed.flat[self._index] = True
            x = physics.project(x, constraints, fixed=fixed, atol=atol, max_iter=max_iter)
        return x

    def matvec(self, vector, *, layers=None):
        """Stream a prefix, including gains and sparse replacements, without projections."""
        from .matrix import _contract

        need(len(self.shape) == 2, "field is not a matrix")
        v = np.asarray(vector)
        need(v.shape == (self.shape[1],) and v.dtype.kind in "fiu", "invalid query vector")
        v = np.ascontiguousarray(v, dtype=np.float64)
        need(np.isfinite(v).all(), "nonfinite query")
        out = np.zeros(self.shape[0], dtype=np.float64)
        for begin, tile in self._tiles(self._length(layers)):
            _contract(tile, v, out, begin)
        need(np.isfinite(out).all(), "nonfinite product")
        return out

    def _copy_prefix(self, layers, out):
        r = self._reader
        layout = _layout(
            self.shape,
            self._precision,
            self.group_size or 0,
            self.outliers,
            self.layers[: self._length(layers)],
        )
        checksum = sha256()

        def emit(chunk):
            need(out.write(chunk) == len(chunk), "short write")
            checksum.update(chunk)

        emit(layout.header(layout.anchor))
        for k in layout.by:
            for run in r.runs[k]:
                for i in range(0, run.size, 1 << 20):
                    emit(r._read(run.offset + i, min(run.size - i, 1 << 20)))
        size, fields = layout.cost(layout.anchor)
        need(out.tell() == size, "invalid prefix length")
        return {
            "bytes": size,
            "fields": fields,
            "sha256": checksum.hexdigest(),
            "layers": list(self.layers[:layers]),
        }

    def prefix(self, layers):
        """Copy a standalone shorter archive without re-encoding its packets."""
        out = BytesIO()
        self._copy_prefix(layers, out)
        return out.getvalue()

    def write_prefix(self, path, layers):
        """Stream a prefix to a new file. Call verify() first for an untrusted source."""
        path = Path(path)
        stream = path.open("xb")
        try:
            with stream:
                receipt = self._copy_prefix(layers, stream)
                stream.flush()
                os.fsync(stream.fileno())
            return receipt
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def verify(self):
        """Read every layer and check its gains, sparse indices and reconstruction."""
        for _ in self._tiles(len(self.layers)):
            pass
        return {
            "bytes": self._reader.size,
            "sha256": self._reader.sha256(),
            "layers": list(self.layers),
            "shape": list(self.shape),
            "group_size": self.group_size,
            "outliers": self.outliers,
        }


def decode_field(
    source,
    *,
    layers=None,
    backend=None,
    expected_sha256=None,
    constraints=None,
    atol=1e-9,
    max_iter=128,
):
    """Read a scientific field from a path or byte string."""
    with FieldReader(source, backend=backend, expected_sha256=expected_sha256) as f:
        return f.read(layers, constraints=constraints, atol=atol, max_iter=max_iter)
