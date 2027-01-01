"""Joint grid queries for a pinned v0.4 candidate. No state survives a request."""

from __future__ import annotations

import numpy as np
from fqsci import grid_queries as grid
from fqsci.query import run

__all__ = ["gradient_laplacian_at", "via_tiles_at"]


def _selected(view, q, modes):
    """Read the union of the requested packets once, even across tile boundaries."""
    if len(q) <= grid._BATCH:
        # gather groups even duplicate and unordered addresses by physical packet.
        return lambda ids: view.gather(ids)()

    # For large requests keep a one-bit-of-information per position as a byte.
    # Address blocks are bounded. No dense vector of decoded values is requested
    # unless every location is needed. The samples only live inside this call.
    used = np.zeros(view.n, dtype=bool)
    for start in range(0, len(q), grid._BATCH):
        used[grid._neighbors(q[start : start + grid._BATCH], view.shape, modes)] = True
    if used.all():
        return view.window(0, view.n)().__getitem__
    support = np.flatnonzero(used)
    samples = view.gather(support)()
    return lambda ids: samples[np.searchsorted(support, ids)]


def _reference_pair(q, shape, modes, geometry, read):
    """Minimal implementation: unchanged reference tiles over a single gather."""
    shared = None

    def supply(ids):
        nonlocal shared
        if shared is None:
            shared = read(ids)
            # The original tile may write into the zero ghosts of float64 samples.
            if "zero" in modes and shared.dtype.itemsize == 8:
                return shared.copy()
        return shared

    grad, gm = grid._tile(q, shape, modes, geometry, True, supply)
    lap, lm = grid._tile(q, shape, modes, geometry, False, supply)
    return grad, lap, gm, lm


def _finite_pair(q, shape, modes, geometry, read):
    """Visit each stencil once. Delegate protected inputs to the original code."""
    samples = read(grid._neighbors(q, shape, modes))
    if np.ma.isMaskedArray(samples) or not np.isfinite(samples).all():
        return _reference_pair(q, shape, modes, geometry, lambda ids: samples)
    a = samples.astype(np.float64, copy=False)
    center = a[0]
    grad = np.empty(q.shape, np.float64)
    lap = np.zeros(len(q), np.float64)
    for i, (col, n, mode, axis) in enumerate(zip(q.T, shape, modes, geometry)):
        left, right = a[1 + 2 * i : 3 + 2 * i]
        if mode == "zero":
            left[col == 0] = right[col == n - 1] = 0.0
        grad[:, i] = grid._component(left, center, right, col, axis, True)
        lap += grid._component(left, center, right, col, axis, False)
    if not (np.isfinite(grad).all() and np.isfinite(lap).all()):
        raise FloatingPointError("nonfinite finite-difference result")
    return grad, lap, None, None


def _paired(
    tile,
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
    if not isinstance(return_coordinates, (bool, np.bool_)):
        raise TypeError("return_coordinates must be a boolean")

    def compute(shape, dtype, attrs, aux, data=None, view=None):
        if dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise TypeError("a dense float32 or float64 scalar field is required")
        if min(shape) < 3:
            raise ValueError("each differentiated axis must have at least three nodes")
        q, dims = grid._points(points, shape)
        modes = grid._boundaries(boundary, len(shape), attrs)
        masked = np.ma.isMaskedArray(data)
        grad = np.empty(q.shape, np.float64)
        lap = np.empty(len(q), np.float64)
        if masked:
            gm, lm = np.empty(q.shape, bool), np.empty(len(q), bool)
        if return_coordinates:
            coords = np.empty(q.shape, np.float64)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            geom = grid._geometry(shape, attrs, aux, axes, spacing, unit, modes)
            read = _selected(view, q, modes) if view is not None else data.reshape(-1).__getitem__
            for start in range(0, len(q), grid._BATCH):
                s = slice(start, start + grid._BATCH)
                grad[s], lap[s], bad_g, bad_l = tile(q[s], shape, modes, geom, read)
                if masked:
                    gm[s], lm[s] = bad_g, bad_l
                if return_coordinates:
                    for i, (v, h) in enumerate(geom):
                        col = q[s, i]
                        coords[s, i] = col * h if v is None else v[col]
        if masked:
            grad = np.ma.array(grad, mask=gm, copy=False)
            lap = np.ma.array(lap, mask=lm, copy=False)
        result = (grad.reshape(dims), lap.reshape(dims[:-1]))
        if return_coordinates:
            return (*result, coords.reshape(dims))
        return result

    def full(field):
        a = field.values
        if not isinstance(a, np.ndarray):
            raise TypeError("sparse fields are not Cartesian scalar grids")
        return compute(a.shape, a.dtype, field.attrs, field.aux, data=a)

    def local(view):
        if view.meta["kind"] != "dense":
            raise TypeError("sparse fields are not Cartesian scalar grids")
        return compute(view.shape, view.dtype, view.attrs, view.aux, view=view)

    return run(
        source,
        full,
        local,
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )


def gradient_laplacian_at(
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
    """Evaluate gradient_at and laplacian_at at the same points in a single read.

    All options and units follow fqsci.grid_queries. Returns (gradient, laplacian)
    or (gradient, laplacian, coordinates). Failure of either calculation raises.
    Selected access requires a previously checked and immutable archive.
    """
    return _paired(
        _finite_pair,
        source,
        points,
        spacing=spacing,
        boundary=boundary,
        axes=axes,
        unit=unit,
        return_coordinates=return_coordinates,
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )


def via_tiles_at(source, points, **options):
    """Same contract, using both original _tile calls and the shared reader."""
    return _paired(_reference_pair, source, points, **options)
