"""Pointwise finite differences on real Cartesian fields.

All index tuples follow NumPy axis order. No axis reordering, unit conversion,
metric correction, smoothing, missing-value interpolation or result cache.
Only explicitly trusted immutable inputs are suitable for validation="selected".
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from ._coordinate_types import unambiguous
from .query import run

__all__ = ["gradient_at", "laplacian_at"]

# Equal unit labels ensure that components can be summed. The scalar field's
# value unit is opaque and need not be the unit of the independent variables.
_UNITS = frozenset(
    (
        "1",
        "index",
        "pixel",
        "dimensionless",
        "km",
        "m",
        "cm",
        "mm",
        "um",
        "µm",
        "nm",
        "angstrom",
        "Å",
        "bohr",
        "s",
        "ms",
        "us",
        "µs",
        "ns",
    )
)
_BOUNDARIES = ("valid", "zero", "periodic", "reflect")
_BATCH = 4096
_TINY = np.finfo(np.float64).tiny


def _names(labels, rank):
    if isinstance(labels, str):
        labels = (labels,)
    if not isinstance(labels, (list, tuple)) or len(labels) != rank:
        raise ValueError("one axis name per array dimension required")
    if any(not isinstance(k, str) or not k for k in labels) or len(set(labels)) != rank:
        raise ValueError("axis names must be distinct, nonempty strings")
    return tuple(labels)


def _boundaries(boundary, rank, attrs):
    def expand(spec):
        out = (spec,) * rank if isinstance(spec, str) else spec
        if not isinstance(out, (list, tuple)) or len(out) != rank:
            raise ValueError("expected one boundary mode per axis")
        if not all(isinstance(z, str) for z in out):
            raise TypeError("boundary modes must be strings")
        return tuple(out)

    modes = expand(boundary)
    if any(z not in _BOUNDARIES for z in modes):
        raise ValueError("boundary must be valid, zero, periodic or reflect")
    if "boundary" in attrs:
        stored = expand(attrs["boundary"])
        for mode, key in zip(modes, stored):
            if mode != "valid" and mode != ("zero" if key == "zero Dirichlet" else key):
                raise ValueError("requested extension conflicts with stored boundary")
    return modes


def _check_units(unit, attrs, names, have_coordinates):
    if unit is not None and not isinstance(unit, str):
        raise TypeError("axis unit must be a string")
    if "axis_units" in attrs:
        mapping = attrs["axis_units"]
        if not names or not isinstance(mapping, dict) or set(mapping) != set(names):
            raise ValueError("axis_units must cover exactly the named axes")
        labels = [mapping[k] for k in names]
        if any(label != labels[0] for label in labels):
            raise ValueError("convert axes to a common Cartesian unit before encoding")
        if unit is not None and unit != labels[0]:
            raise ValueError("unit disagrees with stored axis_units")
        unit = labels[0]
        if unit is None:
            raise ValueError("missing axis unit")
    if unit is None:
        if have_coordinates:
            raise ValueError("attach axis_units or explicitly declare a Cartesian unit")
    elif not isinstance(unit, str) or unit not in _UNITS:
        raise ValueError("unsupported Cartesian axis unit")


def _spacing(h):
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, Real):
        raise TypeError("spacing must be real")
    try:
        h = float(h)
    except OverflowError as exc:
        raise ValueError("spacing outside float64 range") from exc
    if not 0 < h < math.inf:
        raise ValueError("spacing must be finite and positive")
    return h


def _geometry(shape, attrs, aux, axes, spacing, unit, modes):
    rank = len(shape)
    declared = _names(attrs["dimensions"], rank) if "dimensions" in attrs else None
    names = _names(axes, rank) if axes is not None else declared
    if declared and declared != names:
        raise ValueError("axis names must follow stored dimension order")
    linked = axes is not None or (names is not None and any(key in aux for key in names))
    if linked and not all(key in aux for key in names):
        raise ValueError("incomplete auxiliary coordinates")
    if aux and not linked:
        raise ValueError("identify the auxiliary coordinate vectors with axes")
    _check_units(unit, attrs, names, linked)
    if "spacing" in attrs:
        if spacing is not None:
            raise ValueError("spacing is already declared in the field")
        spacing = attrs["spacing"]
        if spacing is None:
            raise ValueError("missing stored spacing")
    if linked:
        if spacing is not None:
            raise ValueError("do not override or combine stored coordinates with spacing")
        vectors = []
        for key, n, mode in zip(names, shape, modes):
            v = aux[key]
            if v.shape != (n,) or v.dtype.kind not in "fiu":
                raise ValueError("expected one real vector along each named axis")
            if v.dtype.kind in "iu" and (int(v.min()) < -(2**53) or int(v.max()) > 2**53):
                raise ValueError("integer coordinate outside exact float64 range")
            v = v.astype(np.float64, copy=False)
            if not np.isfinite(v).all():
                raise ValueError("nonfinite axis coordinate")
            delta = np.diff(v)
            if not (np.all(delta > 0) or np.all(delta < 0)):
                raise ValueError("coordinates must be strictly monotone")
            if mode == "periodic" and not np.all(delta == delta[0]):
                raise ValueError("periodic coordinates require equal signed steps")
            vectors.append((v, delta))
        return vectors
    if spacing is None:
        if "axis_units" in attrs or unit is not None:
            raise ValueError("supply spacing or coordinates for a declared axis unit")
        spacing = 1.0
    if isinstance(spacing, Real):
        spacing = (spacing,) * rank
    if np.ma.isMaskedArray(spacing):
        raise TypeError("masked spacings are not supported")
    steps = tuple(_spacing(h) for h in spacing)
    if len(steps) != rank:
        raise ValueError("one spacing per axis required")
    return [(None, h) for h in steps]


def _points(points, shape):
    unambiguous(points)
    p = np.asarray(points)
    if p.ndim == 0 or p.shape[-1] != len(shape):
        raise ValueError("points must have shape (..., field.ndim)")
    if p.dtype.kind not in "iu":
        raise TypeError("integer query coordinates required")
    q = p.reshape(-1, len(shape))
    if q.size and any(int(c.min()) < 0 or int(c.max()) >= n for c, n in zip(q.T, shape)):
        raise IndexError("point outside field")
    return q.astype(np.intp, copy=False), p.shape


def _neighbors(q, shape, modes):
    """Flat C-order gather, one center and two samples per axis at each point."""
    center = np.ravel_multi_index(q.T, shape)
    ids = np.empty((1 + 2 * len(shape), len(q)), np.intp)
    ids[0] = center
    stride = math.prod(shape)
    for i, (col, n, mode) in enumerate(zip(q.T, shape, modes)):
        stride //= n
        left, right = ids[2 * i + 1 : 2 * i + 3]
        left[:] = center - stride
        right[:] = center + stride
        at_lo, at_hi = col == 0, col == n - 1
        if mode == "valid" and (at_lo.any() or at_hi.any()):
            raise ValueError("valid boundary requires two stored neighbors on each axis")
        offset = {"periodic": n - 1, "reflect": 1}.get(mode, 0) * stride
        # Zero ghosts initially alias the center, never an out-of-range sample.
        left[at_lo] = center[at_lo] + offset
        right[at_hi] = center[at_hi] - offset
    return ids


def _uniform(l, c, r, h, first):
    if first:
        return (r - l) / (2.0 * h)
    # Keep the common reduction and denominator order. A nonzero subnormal
    # squared step can have order-one relative error. Divide successively
    # only for those entries. A zero or infinite square remains an error.
    numerator = (l - c) + (r - c)
    with np.errstate(under="ignore"):
        square = h * h
    if np.ndim(square) == 0:
        if 0 < square < _TINY:
            return (numerator / h) / h
        return numerator / square
    small = (square > 0) & (square < _TINY)
    if not small.any():
        return numerator / square
    result = np.empty_like(numerator)
    result[small] = (numerator[small] / h[small]) / h[small]
    result[~small] = numerator[~small] / square[~small]
    return result


def _unequal(l, c, r, a, b, first):
    # An extreme ratio can round to zero and later multiply a large slope.
    # Retry only affected scalar stencils with the exact rational values of
    # the supplied binary64 data and spacings. The common path is unchanged.
    try:
        with np.errstate(under="raise", over="raise", divide="raise", invalid="raise"):
            dl = (c - l) / a
            dr = (r - c) / b
            total = a + b
            if first:
                return (b / total) * dl + (a / total) * dr
            return 2.0 * (dr - dl) / total
    except FloatingPointError:
        if len(c) > 1:
            p = len(c) // 2
            left = _unequal(l[:p], c[:p], r[:p], a[:p], b[:p], first)
            right = _unequal(l[p:], c[p:], r[p:], a[p:], b[p:], first)
            return np.concatenate((left, right))
        from fractions import Fraction

        x, y, z, da, db = (Fraction(float(v[0])) for v in (l, c, r, a, b))
        dl, dr = (y - x) / da, (z - y) / db
        exact = (db * dl + da * dr if first else 2 * (dr - dl)) / (da + db)
        try:
            return np.array([float(exact)], dtype=np.float64)
        except OverflowError as exc:
            raise FloatingPointError("finite difference outside float64 range") from exc


def _component(l, c, r, col, axis, first):
    vector, delta = axis
    if vector is None:
        return _uniform(l, c, r, np.float64(delta), first)
    # For exterior ghosts extend the closest interval. Signed steps also
    # handle strictly decreasing coordinate arrays.
    a = delta[np.maximum(col - 1, 0)]
    b = delta[np.minimum(col, delta.size - 1)]
    same = a == b
    if same.all():
        return _uniform(l, c, r, a, first)
    result = np.empty_like(c)
    result[same] = _uniform(l[same], c[same], r[same], a[same], first)
    use = ~same
    result[use] = _unequal(l[use], c[use], r[use], a[use], b[use], first)
    return result


def _tile(q, shape, modes, geometry, first, read):
    samples = read(_neighbors(q, shape, modes))
    raw = np.ma.getdata(samples)
    bad = ~np.isfinite(raw)
    if np.ma.isMaskedArray(samples):
        bad |= np.ma.getmaskarray(samples)
    if bad.any():
        # Filter before widening. A protected signaling float32 NaN can
        # otherwise raise during conversion, even if never used in arithmetic.
        raw = raw.copy()
        raw[bad] = 0
    values = raw.astype(np.float64, copy=False)
    center = values[0]
    out = np.zeros(q.shape if first else (len(q),), dtype=np.float64)
    missing = np.zeros(out.shape, bool)
    for i, (col, n, mode, axis) in enumerate(zip(q.T, shape, modes, geometry)):
        start = 1 + 2 * i
        l, r = values[start : start + 2]
        if mode == "zero":
            l[col == 0] = r[col == n - 1] = 0.0
        invalid = bad[0] | bad[start] | bad[start + 1]
        if invalid.any():
            # A protected NaN or a masked fill value must never enter arithmetic.
            l, c, r = (np.where(invalid, 0.0, a) for a in (l, center, r))
        else:
            c = center
        component = _component(l, c, r, col, axis, first)
        if first:
            out[:, i] = component
            missing[:, i] = invalid
        else:
            out += component
            missing |= invalid
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite finite-difference result")
    out[missing] = np.nan
    return out, missing


def _evaluate(
    source,
    points,
    first,
    spacing,
    boundary,
    axes,
    unit,
    return_coordinates,
    backend,
    expected_sha256,
    validation,
    report,
):
    if not isinstance(return_coordinates, (bool, np.bool_)):
        raise TypeError("return_coordinates must be a boolean")

    def compute(shape, dtype, attrs, aux, read, masked):
        if dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise TypeError("a dense float32 or float64 scalar field is required")
        if min(shape) < 3:
            raise ValueError("each differentiated axis must have at least three nodes")
        q, request_shape = _points(points, shape)
        modes = _boundaries(boundary, len(shape), attrs)
        dims = request_shape if first else request_shape[:-1]
        answer = np.empty((len(q), len(shape)) if first else (len(q),), np.float64)
        mask = np.empty(answer.shape, bool) if masked else None
        coords = np.empty(q.shape, np.float64) if return_coordinates else None
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            geometry = _geometry(shape, attrs, aux, axes, spacing, unit, modes)
            for start in range(0, len(q), _BATCH):
                s = slice(start, start + _BATCH)
                result, missing = _tile(q[s], shape, modes, geometry, first, read)
                answer[s] = result
                if mask is not None:
                    mask[s] = missing
                if coords is not None:
                    for i, (v, h) in enumerate(geometry):
                        col = q[s, i]
                        coords[s, i] = col * h if v is None else v[col]
        out = answer.reshape(dims)
        if mask is not None:
            out = np.ma.array(out, mask=mask.reshape(dims), copy=False)
        if coords is not None:
            return out, coords.reshape(request_shape)
        return out

    def full(field):
        data = field.values
        if not isinstance(data, np.ndarray):
            raise TypeError("sparse fields are not Cartesian scalar grids")
        return compute(
            data.shape,
            data.dtype,
            field.attrs,
            field.aux,
            data.reshape(-1).__getitem__,
            np.ma.isMaskedArray(data),
        )

    def local(view):
        if view.meta["kind"] != "dense":
            raise TypeError("sparse fields are not Cartesian scalar grids")
        return compute(
            view.shape, view.dtype, view.attrs, view.aux, lambda ids: view.gather(ids)(), False
        )

    return run(
        source,
        full,
        local,
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )


def laplacian_at(
    source,
    points,
    *,
    spacing=None,
    boundary="valid",
    axes=None,
    unit=None,
    return_coordinates=False,
    backend=None,
    expected_sha256=None,
    validation="full",
    report=None,
):
    """Evaluate the sum of second derivatives at integer grid nodes.

    Pass an FQ science path or bytes and points of shape (..., ndim) in array
    order. Each axis needs at least three nodes. The float64 result has shape
    (...,). Set return_coordinates=True for (values, center_coordinates).

    A positive scalar or per-axis spacing places index zero at coordinate zero.
    Bare grids use unit index steps. Alternatively identify 1-D auxiliary axes
    with axes=(...) or attrs["dimensions"]. Supply a common Cartesian unit
    via unit or attrs["axis_units"] for attached coordinates. No conversions.
    Allowed labels are 1, dimensionless, index, pixel, km, m, cm, mm, um, µm,
    nm, angstrom, Å, bohr, s, ms, us, µs and ns. Value units remain opaque.
    Each named axis must match the stored array order. Coordinates returned
    for an implicit grid are index * spacing, using a zero origin.
    Strictly monotone coordinates in either direction use the three-point
    nonuniform stencil. Unequal spacing can reduce the order of accuracy.

    Each boundary may be 'valid' (stored neighbors required), 'zero' (one zero
    ghost), 'reflect' (mirror the adjacent interior node), or 'periodic'
    (equal steps, distinct end nodes). Exterior spacing repeats the edge step.
    A missing center or neighbor yields NaN, also masked for masked sources.
    Full validation is the default. Use 'selected' only for previously checked
    immutable archives. Inverse transforms and protected data use full decode.
    """
    return _evaluate(
        source,
        points,
        False,
        spacing,
        boundary,
        axes,
        unit,
        return_coordinates,
        backend,
        expected_sha256,
        validation,
        report,
    )


def gradient_at(
    source,
    points,
    *,
    spacing=None,
    boundary="valid",
    axes=None,
    unit=None,
    return_coordinates=False,
    backend=None,
    expected_sha256=None,
    validation="full",
    report=None,
):
    """Evaluate first partial derivatives at nodes. See laplacian_at for options.

    The trailing axis lists components in array order. Coordinates, if requested,
    have the same shape as the points. A missing center invalidates the complete
    gradient. A missing neighbor invalidates only its component. Masked sources
    produce a masked array, with NaN under invalid outputs.
    """
    return _evaluate(
        source,
        points,
        True,
        spacing,
        boundary,
        axes,
        unit,
        return_coordinates,
        backend,
        expected_sha256,
        validation,
        report,
    )
