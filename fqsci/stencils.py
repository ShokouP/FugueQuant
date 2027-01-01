"""Local, real-valued queries on plain science fields.

Bind while the stream is open. Each call to the returned function decodes the
selected samples again and returns a fresh float64 array.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from numbers import Real

import numpy as np

from .operators import TAG
from ._coordinate_types import unambiguous

__all__ = ["bind_hann_power", "bind_laplacian"]


def _field(stream, ndim):
    shape = tuple(stream.shape)
    dtype = np.dtype(stream.dtype)
    if (
        len(shape) != ndim
        or stream.meta.get("kind") != "dense"
        or TAG in stream.meta.get("attrs", {})
        or dtype.kind != "f"
        or dtype.itemsize not in (4, 8)
    ):
        raise ValueError(f"expected a plain {ndim}-D dense real field")
    if stream.mask is not None or stream.bad is not None or stream.n != math.prod(shape):
        raise ValueError("masked or nonfinite fields are not supported")
    return shape


def _integer(value):
    unambiguous(value)
    return operator.index(value)


def _bounds(s, n):
    if not isinstance(s, slice):
        raise TypeError("rows and cols must be slices")
    lo = 0 if s.start is None else _integer(s.start)
    hi = n if s.stop is None else _integer(s.stop)
    if (s.step is not None and _integer(s.step) != 1) or not 0 <= lo < hi <= n:
        raise ValueError("use a nonempty in-bounds slice with unit step and nonnegative indices")
    return lo, hi


def _weight(h):
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, Real):
        raise TypeError("spacing must be real")
    try:
        step = float(h)
    except OverflowError as exc:
        raise ValueError("spacing outside float64 range") from exc
    if not math.isfinite(step) or step <= 0:
        raise ValueError("spacing must be finite and positive")
    inverse = 1.0 / step
    weight = inverse * inverse
    if not math.isfinite(weight) or weight == 0:
        raise ValueError("inverse squared spacing outside float64 range")
    # A subnormal prefactor may be inaccurate even when the final value
    # is normal. Divide successively by the original positive step instead.
    return weight if weight >= np.finfo(float).tiny else (step,)


def _scale(values, weight):
    if isinstance(weight, tuple):
        values /= weight[0]
        values /= weight[0]
    else:
        values *= weight
    return values


def _footprint(shape, rows, cols, boundary):
    """Return distinct flat sample IDs and four views into their gathered values."""
    m, n = shape
    i, j = rows
    k, l = cols
    if boundary == "valid" and (i == 0 or j == m or k == 0 or l == n):
        raise ValueError("valid boundary requires one stored neighbor on every side")
    y = np.arange(i, j, dtype=np.intp) * n
    x = np.arange(k, l, dtype=np.intp)
    core = (y[:, None] + x).ravel()
    parts = [core]
    offset = core.size
    edges = {}

    def side(axis, position):
        nonlocal offset
        if not 0 <= position < shape[axis]:
            if boundary == "zero":
                return None
            position %= shape[axis]
        # Periodic wrapping can land in the core, or both sides can use
        # the same exterior row or column. Avoid a second retrieval.
        if axis == 0 and i <= position < j:
            begin = (position - i) * x.size
            return slice(begin, begin + x.size)
        if axis == 1 and k <= position < l:
            return slice(position - k, core.size, x.size)
        key = (axis, position)
        if key not in edges:
            extra = position * n + x if axis == 0 else y + position
            edges[key] = slice(offset, offset + extra.size)
            parts.append(extra)
            offset += extra.size
        return edges[key]

    views = (side(0, i - 1), side(0, j), side(1, k - 1), side(1, l))
    return np.concatenate(parts) if edges else core, views


def _samples(read, size):
    a = read()
    if np.ma.isMaskedArray(a):
        raise ValueError("unexpected masked samples")
    values = np.asarray(a)
    if values.shape != (size,) or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError("expected a finite, real vector of selected samples")
    return values.astype(np.float64, copy=False)


def _second(a, before, after):
    # Work with edge differences to cancel a constant background first.
    result = np.empty_like(a)
    result[0] = before - a[0]
    np.subtract(a[:-1], a[1:], out=result[1:])
    result[:-1] += a[1:] - a[:-1]
    result[-1] += after - a[-1]
    return result


def bind_laplacian(
    stream, rows: slice, cols: slice, *, spacing=1.0, boundary="valid"
) -> Callable[[], np.ndarray]:
    """Bind the five-point Laplacian on a rectangular part of a 2-D field.

    Use half-open, nonnegative, unit-step slices and scalar spacing or (dy, dx).
    The sign is d²/dy² + d²/dx². Boundary handling applies at the field edge,
    never at the query edge. 'valid' requires stored neighbors, 'zero' extends
    the field with zeros and 'periodic' wraps both axes. The result has shape
    (number of rows, number of columns).
    """
    shape = _field(stream, 2)
    yr = _bounds(rows, shape[0])
    xr = _bounds(cols, shape[1])
    if not isinstance(boundary, str) or boundary not in ("valid", "zero", "periodic"):
        raise ValueError("boundary must be valid, zero or periodic")
    if isinstance(spacing, Real):
        wy = wx = _weight(spacing)
    else:
        if np.ma.isMaskedArray(spacing):
            raise TypeError("masked spacing is ambiguous")
        dy, dx = spacing
        wy, wx = _weight(dy), _weight(dx)
    ids, views = _footprint(shape, yr, xr, boundary)
    h, w = yr[1] - yr[0], xr[1] - xr[0]
    count = ids.size
    read = stream.gather(ids)

    def apply():
        values = _samples(read, count)
        tile = values[: h * w].reshape(h, w)
        up, down, left, right = (0.0 if s is None else values[s] for s in views)
        with np.errstate(over="raise", invalid="raise"):
            result = _second(tile, up, down)
            _scale(result, wy)
            result += _scale(_second(tile.T, left, right).T, wx)
        return result

    return apply


def bind_hann_power(
    stream, start: int, length: int, *, demean: bool = True
) -> Callable[[], np.ndarray]:
    """Bind unnormalized squared rFFT magnitudes of a 1-D real signal segment.

    Select [start, start + length) with length >= 3. Optionally subtract its
    arithmetic mean, then apply NumPy's symmetric Hann window. Return length//2+1
    bins, starting at DC, with no doubling, taper correction or PSD scaling.
    """
    (n,) = _field(stream, 1)
    start, length = _integer(start), _integer(length)
    if length < 3 or start < 0 or start + length > n:
        raise ValueError("expected at least three samples within the stored signal")
    if not isinstance(demean, (bool, np.bool_)):
        raise TypeError("demean must be a boolean")
    read = stream.window(start, start + length)
    taper = np.hanning(length)

    def apply():
        values = _samples(read, length)
        with np.errstate(over="raise", invalid="raise"):
            centered = values - values.mean() if demean else values
            power = np.square(np.abs(np.fft.rfft(centered * taper)))
        if not np.isfinite(power).all():
            raise FloatingPointError("nonfinite spectrum")
        return power

    return apply
