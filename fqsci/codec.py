"""SDK companion: two ordinary, named, legacy FQ tensors."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

import fuguequant as fq

from ._frame import (
    DTYPES,
    GROUP,
    MAX_ARCHIVE,
    MAX_COUNT,
    MAX_SIDE,
    Field,
    checked_shape,
    extract,
    parse_sidecar,
    sidecar,
    unbits,
)

DATA = "science.residual"
META = "science.descriptor"
LEVELS = (64, 32, 16)


def _check_csr(ptr, col, shape, n):
    if ptr[0] != 0 or ptr[-1] != n or (ptr[1:] < ptr[:-1]).any():
        raise ValueError("invalid CSR row pointer")
    if col.min() < 0 or col.max() >= shape[1]:
        raise ValueError("invalid CSR column")
    decreases = col[:-1] >= col[1:]
    starts = ptr[1:-1]
    starts = starts[(starts > 0) & (starts < n)]
    decreases[starts - 1] = False
    if decreases.any():
        raise ValueError("CSR indices must be sorted and unique in each row")


def _coerce(field):
    if not isinstance(field, Field):
        field = Field(field)
    x = field.values
    pieces = {}
    if field.aux is not None:
        if not isinstance(field.aux, dict):
            raise TypeError("aux must be a dictionary")
        for key, arr in field.aux.items():
            if type(key) is not str or not key:
                raise ValueError("nonempty auxiliary names required")
            pieces["aux/" + key] = (
                np.asarray(arr) if not np.ma.isMaskedArray(arr) else arr
            )
    mask = None
    if getattr(x, "format", None) == "csr":
        shape = checked_shape(x.shape, MAX_COUNT**2)
        if len(shape) != 2 or max(shape) > MAX_COUNT or not 0 < x.nnz <= MAX_COUNT:
            raise ValueError("CSR outside profile")
        kind = "csr"
        ptr = pieces["ptr"] = x.indptr.astype("<i4", copy=False)
        col = pieces["col"] = x.indices.astype("<i4", copy=False)
        if (
            ptr.shape != (shape[0] + 1,)
            or col.shape != (x.nnz,)
            or x.data.shape != (x.nnz,)
        ):
            raise ValueError("invalid CSR arrays")
        _check_csr(x.indptr, x.indices, shape, x.nnz)
        a = x.data
    else:
        if hasattr(x, "format") and hasattr(x, "nnz"):
            raise TypeError("use explicit canonical CSR")
        kind = "dense"
        a = np.asarray(x)
        shape = checked_shape(a.shape)
        if np.ma.isMaskedArray(x):
            mask = np.ma.getmaskarray(x).ravel()
            pieces["mask"] = np.packbits(mask, bitorder="little")
    dtype = a.dtype.newbyteorder("<")
    if dtype.str not in DTYPES:
        raise TypeError("expected float32, float64, complex64 or complex128")
    a = np.ascontiguousarray(a, dtype=dtype).reshape(-1)
    invalid = ~np.isfinite(a)
    if mask is not None:
        invalid |= mask
    if invalid.any():
        pieces["bad"] = np.packbits(invalid, bitorder="little")
        pieces["saved"] = a[invalid].view("u1").copy()
        a = a[~invalid]
    if not a.size:
        raise ValueError("need at least one finite unmasked sample")
    meta = {
        "shape": list(shape),
        "kind": kind,
        "dtype": dtype.str,
        "count": int(invalid.size),
        "attrs": {} if field.attrs is None else field.attrs,
        "use_mask": mask is not None,
        "group": GROUP,
    }
    return a, meta, pieces


def _means(flat):
    starts = np.arange(0, flat.size, GROUP)
    sizes = np.minimum(GROUP, flat.size - starts)
    return np.add.reduceat(flat, starts, dtype="f8") / sizes


def _repeat(v, length):
    return np.repeat(v, GROUP)[:length]


@dataclass(frozen=True)
class Prepared:
    descriptor: bytes
    residual: np.ndarray
    sample_bytes: int
    side_raw: int
    finite: int
    components: int

    def components_dict(self, level):
        if type(level) is not int or level not in LEVELS:
            raise ValueError("level must be 16, 32 or 64")
        return (
            {DATA: self.residual, META: np.frombuffer(self.descriptor, "u1")},
            {DATA: level, META: 0},
        )

    def plan(self, level=32, *, cap=None):
        from fuguequant.archive import plan

        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("cap must be a nonnegative integer")
        state, roles = self.components_dict(level)
        layout = plan(state, roles=roles, profile="standard")
        initial = layout.receipt()
        if cap is not None and cap < initial["minimum"]:
            return {
                "fits": False,
                "minimum": initial["minimum"],
                "maximum": initial["maximum"],
                "cap": cap,
            }
        return dict(fits=True, **layout.receipt(cap))

    def dumps(self, level=32, *, cap=None, backend=None):
        if cap is not None and not self.plan(level, cap=cap)["fits"]:
            raise ValueError("complete FQ file cannot fit the requested cap")
        state, roles = self.components_dict(level)
        blob = fq.dumps(
            state, roles=roles, profile="standard", cap=cap, backend=backend
        )
        if len(blob) > MAX_ARCHIVE:
            raise ValueError("archive outside profile")
        if cap is not None and len(blob) > cap:
            raise ArithmeticError("file exceeded budget")
        return blob


def prepare(field):
    """Prepare exact auxiliary data and a bounded real F32 residual vector.

    Real and imaginary components are consecutive planes. Blocks cover consecutive
    valid components in this order. Only missing/masked samples travel verbatim.
    """
    a, meta, pieces = _coerce(field)
    x = (np.concatenate([a.real, a.imag]) if np.iscomplexobj(a) else a).astype("<f8")
    # Reserve headroom for reduction and reconstruction. Units must be rescaled
    # explicitly near the FP64 overflow limit.
    if np.abs(x).max() > np.finfo("f8").max / (4 * GROUP):
        raise ValueError("input magnitude outside normalization range")
    base_bytes = sum(y.nbytes for y in pieces.values())
    mu = pieces["mean"] = _means(x)
    diff = x - _repeat(mu, x.size)
    scales = pieces["scale"] = np.maximum.reduceat(
        np.abs(diff), np.arange(0, x.size, GROUP)
    )
    scales[scales == 0] = 1.0
    residual = np.asarray(diff / _repeat(scales, x.size), dtype="<f4")
    if not np.all(np.isfinite(residual)):
        raise ValueError("normalization produced a nonfinite component")
    return Prepared(
        sidecar(meta, pieces),
        residual,
        meta["count"] * a.dtype.itemsize,
        base_bytes,
        int(a.size),
        int(x.size),
    )


def reconstruct(descriptor, residual, *, project=True):
    """Restore a field. project=False is only the fixed-byte ablation."""
    meta, pieces = parse_sidecar(descriptor)
    dtype = np.dtype(meta["dtype"])
    count = meta["count"]
    flags = unbits(pieces, "bad", count) if "bad" in pieces else np.zeros(count, bool)
    mask = unbits(pieces, "mask", count) if meta["use_mask"] else None
    if mask is not None and (mask & ~flags).any():
        raise ValueError("mask does not match saved samples")
    n = count - int(flags.sum())
    m = n * (2 if dtype.kind == "c" else 1)
    values = np.asarray(residual)
    if (
        m <= 0
        or values.shape != (m,)
        or values.dtype.kind != "f"
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid real component stream")
    blocks = (m + GROUP - 1) // GROUP
    mu = extract(pieces, "mean", "<f8", (blocks,))
    scales = extract(pieces, "scale", "<f8", (blocks,))
    if (
        not np.isfinite(mu).all()
        or not np.isfinite(scales).all()
        or not (scales > 0.0).all()
    ):
        raise ValueError("invalid block statistics")
    y = values.astype("<f8")
    with np.errstate(over="raise", invalid="raise"):
        if project:
            y -= _repeat(_means(y), m)
        y = y * _repeat(scales, m) + _repeat(mu, m)
        if dtype.kind == "c":
            z = np.empty(n, dtype)
            z.real, z.imag = y[:n], y[n:]
        else:
            z = y.astype(dtype)
    return _restore(z, meta, pieces, flags, mask)


def _restore(z, meta, pieces, flags, mask):
    dtype = np.dtype(meta["dtype"])
    count, shape, n = meta["count"], tuple(meta["shape"]), z.size
    if not np.isfinite(z).all():
        raise ValueError("finite coordinates overflowed")
    if n < count:
        saved = extract(pieces, "saved", "|u1", ((count - n) * dtype.itemsize,)).view(
            dtype
        )
        if np.any(np.isfinite(saved) & (True if mask is None else ~mask[flags])):
            raise ValueError("invalid nonfinite payload")
        all_values = np.empty(count, dtype)
        all_values[flags] = saved
        all_values[~flags] = z
        z = all_values
    if meta["kind"] == "csr":
        from scipy.sparse import csr_matrix

        ptr = extract(pieces, "ptr", "<i4", (shape[0] + 1,))
        col = extract(pieces, "col", "<i4", (count,))
        _check_csr(ptr, col, shape, count)
        z = csr_matrix((z, col, ptr), shape=shape)
    else:
        z = z.reshape(shape)
        if mask is not None:
            z = np.ma.array(z, mask=mask.reshape(shape), copy=False)
    if any(not k.startswith("aux/") or len(k) == 4 for k in pieces):
        raise ValueError("unexpected side data")
    return Field(z, meta["attrs"], {k[4:]: v for k, v in pieces.items()})


def restore_direct(descriptor, z):
    """Shared metadata only. z contains original-domain finite values."""
    meta, pieces = parse_sidecar(descriptor)
    count = meta["count"]
    flags = unbits(pieces, "bad", count) if "bad" in pieces else np.zeros(count, bool)
    mask = unbits(pieces, "mask", count) if meta["use_mask"] else None
    if mask is not None and (mask & ~flags).any():
        raise ValueError("inconsistent mask")
    if z.dtype.str != meta["dtype"] or z.shape != (count - int(flags.sum()),):
        raise ValueError("invalid direct value length or dtype")
    return _restore(z, meta, pieces, flags, mask)


def dumps(field, level=32, *, cap=None, backend=None):
    return prepare(field).dumps(level, cap=cap, backend=backend)


def inspect(blob, *, expected_sha256=None, backend=None):
    """Return a byte ledger and raw components. Limit inputs to small FQ science archives."""
    if not isinstance(blob, bytes) or len(blob) > MAX_ARCHIVE:
        raise ValueError("expected bounded archive bytes")
    if expected_sha256 is not None and sha256(blob).hexdigest() != expected_sha256:
        raise ValueError("archive digest mismatch")
    # Reader is shared by the original, CPU-only and SDK distributions.
    with fq.Reader(blob, backend=backend) as reader:
        if set(reader.keys()) != {META, DATA}:
            raise ValueError("unexpected science archive keys")
        report = reader.verify()
        if report["profile"] != "standard" or report["bytes"] != len(blob):
            raise ValueError("invalid FQ profile or length")
        levels = set(report["by_level"])
        if (
            "0" not in levels
            or len(levels) < 2
            or not levels.issubset({"0", "16", "32", "64"})
        ):
            raise ValueError("expected FQ levels plus an exact descriptor")
        if report["by_level"]["0"]["positions"] > MAX_SIDE + (1 << 20):
            raise ValueError("oversized descriptor")
        if report["positions"] - report["by_level"]["0"]["positions"] > 2 * MAX_COUNT:
            raise ValueError("oversized numerical stream")
        descriptor = reader.tensor(META, native=True)
        x = reader.tensor(DATA)
        if (
            descriptor.dtype != np.dtype("u1")
            or descriptor.ndim != 1
            or x.ndim != 1
            or x.dtype != np.dtype("float32")
        ):
            raise ValueError("invalid science archive layout")
        if report["split"]["raw"] != descriptor.nbytes:
            raise ValueError("descriptor is not the raw tensor")
        return report, descriptor.tobytes(), x


def loads(blob, *, expected_sha256=None, backend=None):
    _, meta, data = inspect(blob, expected_sha256=expected_sha256, backend=backend)
    return reconstruct(meta, data)
