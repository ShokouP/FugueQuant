"""Opt-in pixel-aperture photometry and a single emission-line centroid.

These operators act on a reconstructed image or spectrum. They do not
perform astrometric registration, flat-field correction, line identification
or unit conversion. Positions are pixel centres in the supplied array.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from ._frame import MAX_COUNT
from .query import _coordinates, run

__all__ = ["aperture", "line_redshift"]


def _number(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real):
        raise TypeError(f"expected a real {name}")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"nonfinite {name}")
    return x


def _radii(pair, radius):
    if isinstance(pair, (str, bytes, dict)) or np.ma.isMaskedArray(pair):
        raise TypeError("expected a pair of radii")
    lo, hi = pair
    lo = _number(lo, "inner radius")
    hi = _number(hi, "outer radius")
    if not radius < lo <= hi:
        raise ValueError("background must be outside the source")
    return lo, hi


def _access(obj, local, ndim, unit):
    if local:
        shape, dtype = obj.shape, obj.dtype
        dense = obj.meta["kind"] == "dense"

        def read(index):
            return obj.gather(index)()

        bad = None
    else:
        data = obj.values
        shape, dtype = data.shape, data.dtype
        dense = getattr(data, "format", None) is None
        bad = None
        if dense:
            raw = np.ma.getdata(data).reshape(-1)
            bad = ~np.isfinite(raw)
            if np.ma.isMaskedArray(data):
                bad |= np.ma.getmaskarray(data).reshape(-1)

        def read(index):
            return raw[index]

    if not dense or dtype.kind != "f" or len(shape) != ndim:
        raise TypeError(f"expected a dense {ndim}-D real array")
    if unit is not None and (
        not isinstance(unit, str) or not unit or (obj.attrs or {}).get("unit") != unit
    ):
        raise ValueError("missing or incompatible field unit")
    return shape, bad, read


def aperture(
    source,
    centres,
    radius,
    *,
    background=None,
    unit=None,
    backend=None,
    expected_sha256=None,
    validation="full",
    report=None,
):
    """Sum pixels inside circular apertures, optionally subtracting sky.

    centres has shape (..., 2) and holds integer (y, x) positions. All
    distances are in pixels. The source disc and optional background annulus
    (inner, outer) include their boundaries, do not intersect, and must fit
    inside the array. A pixel contributes with unit weight inside the disc.
    The sampled background mean times the disc count is subtracted using
    a fixed float64 weighted product. There is no area or WCS correction.
    A masked or nonfinite contributing pixel makes that output NaN.
    """
    points = _coordinates(centres)
    if not points.ndim or points.shape[-1] != 2:
        raise ValueError("centres must have a final (y, x) axis")
    radius = _number(radius, "radius")
    if radius < 0:
        raise ValueError("negative radius")
    sky = None if background is None else _radii(background, radius)
    reach = math.floor(radius if sky is None else sky[1])
    flat = points.reshape(-1, 2)

    def compute(obj, local):
        (height, width), bad, read = _access(obj, local, 2, unit)
        if 2 * reach + 1 > min(height, width):
            raise ValueError("footprint cannot fit the image")
        if flat.size and (
            flat.min() < reach
            or flat[:, 0].max() >= height - reach
            or flat[:, 1].max() >= width - reach
        ):
            raise IndexError("aperture crosses the image boundary")
        axis = np.arange(-reach, reach + 1)
        q = axis[:, None] ** 2 + axis[None, :] ** 2
        on = q <= radius * radius
        if sky is None:
            dy, dx = np.nonzero(on)
            weights = np.ones(dy.size, dtype=np.float64)
        else:
            lo, hi = sky
            off = (q >= lo * lo) & (q <= hi * hi)
            if not off.any() or (on & off).any():
                raise ValueError("empty or ambiguous background")
            pick = on | off
            dy, dx = np.nonzero(pick)
            weights = np.where(on[pick], 1.0, -int(on.sum()) / int(off.sum()))
        deltas = (dy - reach) * width + (dx - reach)
        size = max(1, min(MAX_COUNT, 262144) // weights.size)
        result = np.empty(len(flat), np.float64)
        for lo in range(0, len(flat), size):
            p = flat[lo : lo + size]
            loc = (p[:, 0] * width + p[:, 1])[:, None] + deltas
            values = read(loc)
            if bad is not None and bad.any():
                values[bad[loc]] = np.nan
            with np.errstate(over="raise", invalid="raise"):
                y = values @ weights
            invalid = bad[loc].any(axis=1) if bad is not None else False
            if (np.logical_not(invalid) & ~np.isfinite(y)).any():
                raise FloatingPointError("aperture overflow")
            result[lo : lo + len(p)] = y
        return result.reshape(points.shape[:-1])

    return run(
        source,
        lambda f: compute(f, False),
        lambda v: compute(v, True),
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )


def line_redshift(
    source,
    rest,
    seed,
    half_width,
    background,
    *,
    axis,
    log10=False,
    wavelength_unit=None,
    min_flux=0.0,
    backend=None,
    expected_sha256=None,
    validation="full",
    report=None,
):
    """Estimate z = centroid/rest - 1 for one isolated emission line.

    axis names a lossless auxiliary array of strictly increasing wavelengths
    (or their base-10 logarithms). All wavelengths, rest and half widths
    share one caller-supplied physical unit. An optional wavelength_unit must
    match field.attrs['wavelength_unit'] or the designated axis_units entry
    (with the log10(...) wrapper for a logarithmic axis). The band about rest*(1+seed)
    is inclusive. Subtract a constant median continuum from two symmetric
    sidebands with absolute distance in background=(inner, outer), clip the
    residual below at zero, and use np.gradient(wavelength) for bin widths.
    Missing flux samples are skipped, without bridging gaps or adjusting
    widths. At least three source and five total sideband samples are needed.
    Returns a Python float, or NaN for integrated flux <= min_flux.
    """
    if not isinstance(axis, str) or not axis or type(log10) is not bool:
        raise TypeError("provide an auxiliary axis name and boolean log10")
    rest = _number(rest, "rest wavelength")
    seed = _number(seed, "seed")
    width = _number(half_width, "half-width")
    minimum = _number(min_flux, "minimum flux")
    if rest <= 0 or seed <= -1 or width <= 0 or minimum < 0:
        raise ValueError("invalid wavelength, seed, width or minimum flux")
    lo, hi = _radii(background, width)
    centre = rest * (1.0 + seed)
    if not math.isfinite(centre) or centre <= 0:
        raise ValueError("invalid wavelength centre")

    def compute(obj, local):
        shape, bad, read = _access(obj, local, 1, None)
        if wavelength_unit is not None:
            attrs = obj.attrs or {}
            units = attrs.get("axis_units", {})
            if (
                not isinstance(wavelength_unit, str)
                or not wavelength_unit
                or not isinstance(units, dict)
            ):
                raise ValueError("missing or incompatible wavelength unit")
            expected = f"log10({wavelength_unit})" if log10 else wavelength_unit
            if (
                ("wavelength_unit" not in attrs and axis not in units)
                or attrs.get("wavelength_unit", wavelength_unit) != wavelength_unit
                or units.get(axis, expected) != expected
            ):
                raise ValueError("missing or incompatible wavelength unit")
        x = (obj.aux or {}).get(axis)
        if x is None or x.shape != shape or x.dtype.kind not in "iuf":
            raise ValueError("missing or invalid wavelength axis")
        w = x.astype(np.float64)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if log10:
                w = 10.0**w
            if not np.isfinite(w).all() or w[0] <= 0 or (w[1:] <= w[:-1]).any():
                raise ValueError("expected positive, strictly increasing wavelengths")
            distance = np.abs(w - centre)
            ok = True if bad is None else ~bad
            on = np.flatnonzero(ok & (distance <= width))
            off = np.flatnonzero(ok & (distance >= lo) & (distance <= hi))
            n = on.size
            if n < 3 or off.size < 5:
                raise ValueError("insufficient spectral support")
            flux = read(np.concatenate((on, off))).astype(np.float64, copy=False)
            z = np.maximum(flux[:n] - np.median(flux[n:]), 0.0) * np.gradient(w)[on]
            mass = z.sum()
            if mass <= minimum:
                return math.nan
            result = float(((z @ w[on]) / mass) / rest - 1.0)
            if not math.isfinite(result):
                raise FloatingPointError("centroid overflow")
            return result

    return run(
        source,
        lambda f: compute(f, False),
        lambda v: compute(v, True),
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )
