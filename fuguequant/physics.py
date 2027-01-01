"""Explicit post-decode projections for scientific arrays. No serialized code."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .layout import need


def _real(value, *, finite=True):
    a = np.asarray(value)
    need(a.dtype.kind in "iuf", "expected real numbers")
    a = a.astype(np.float64, copy=False)
    need((np.isfinite(a) if finite else ~np.isnan(a)).all(), "invalid constraint value")
    return a


@dataclass(frozen=True)
class Constraint:
    """A caller-supplied projector and an independently evaluated residual.

    Both functions receive a private FP64 array. The projector returns an
    array of the same shape. Every absolute residual must be <= atol.
    """

    name: str
    project: Callable
    residual: Callable
    project_fixed: Callable | None = None

    def __post_init__(self):
        need(isinstance(self.name, str) and self.name, "name the constraint")
        need(callable(self.project) and callable(self.residual), "expected two callbacks")
        need(self.project_fixed is None or callable(self.project_fixed), "invalid fixed projector")

    def violation(self, x):
        residual = _real(self.residual(x.copy()))
        need(residual.size > 0, "empty constraint residual")
        return float(np.max(np.abs(residual)))


def bounds(lower=-np.inf, upper=np.inf):
    """Clip into a scalar or broadcastable per-cell interval."""
    lo, hi = (_real(v, finite=False).copy() for v in (lower, upper))
    need((lo <= hi).all() and (lo < np.inf).all() and (hi > -np.inf).all(), "invalid bounds")

    def residual(x):
        return np.maximum(0, np.maximum(lo - x, x - hi))

    return Constraint("bounds", lambda x: np.clip(x, lo, hi), residual)


def conserve(total, *, axis=None, weights=None):
    """Conserve a sum or quadrature-weighted integral, globally or along one axis.

    total broadcasts to the shape after reduction. weights broadcast to the
    full field. The correction has minimum Euclidean norm for this equality.
    """
    target = _real(total).copy()
    w = _real(1 if weights is None else weights).copy()
    need(axis is None or type(axis) is int, "expected an integer axis or None")

    def difference(x):
        need(axis is None or -x.ndim <= axis < x.ndim, "axis outside field")
        v = np.broadcast_to(w, x.shape)
        observed = np.sum(x * v, axis=axis)
        return np.broadcast_to(target, observed.shape) - observed

    def apply(x, fixed=None):
        delta = difference(x)
        v = np.broadcast_to(w, x.shape)
        if fixed is not None:
            # Contributions from measured entries stay in the residual, but
            # their quadrature weights are excluded from the correction.
            v = np.where(fixed, 0.0, v)
        denominator = np.sum(v * v, axis=axis)
        need(np.isfinite(denominator).all(), "invalid integral weights")
        if fixed is None:
            need((denominator > 0).all(), "invalid integral weights")
        # A fully pinned row cannot move. Its residual is still checked.
        step = np.divide(delta, denominator, out=np.zeros_like(delta), where=denominator > 0)
        if axis is not None:
            step = np.expand_dims(step, axis)
        return x + v * step

    return Constraint("conservation", apply, difference, apply)


def symmetry(axes=(-2, -1), *, sign=1):
    """Impose permutation symmetry (+1) or antisymmetry (-1) on two axes."""
    need(isinstance(axes, (tuple, list)) and len(axes) == 2, "two symmetry axes required")
    a, b = axes
    need(
        type(a) is int and type(b) is int and type(sign) is int and sign in (-1, 1),
        "invalid symmetry axes or sign",
    )

    def partner(x):
        n = x.ndim
        need(
            -n <= a < n and -n <= b < n and a % n != b % n and x.shape[a] == x.shape[b],
            "symmetry requires two equal axes",
        )
        return sign * x.swapaxes(a, b)

    def apply(x, fixed=None):
        other = partner(x)
        y = x * 0.5 + other * 0.5
        if fixed is not None:
            # A free coordinate paired with a fixed one has only one choice.
            y = np.where(fixed.swapaxes(a, b), other, y)
        return y

    return Constraint("symmetry", apply, lambda x: x - partner(x), apply)


def divergence_free(spacing=1.0):
    """Periodic, backward-difference divergence on a 2-D or 3-D vector field.

    Store the components first, in spatial-axis order. Supply one positive
    spacing or one per axis. The FFT projection preserves the constant mode.
    The final residual uses differences in physical space, independently of
    the spectral calculation.
    """
    h = _real(spacing).copy()
    need(h.ndim <= 1 and h.size > 0 and (h > 0).all(), "invalid grid spacing")

    def grid(x):
        shape = x.shape[1:]
        need(
            len(shape) in (2, 3) and x.shape[0] == len(shape) and min(shape) > 0,
            "expected a (2, nx, ny) or (3, nx, ny, nz) periodic field",
        )
        return shape, np.broadcast_to(h, (len(shape),))

    def residual(x):
        shape, steps = grid(x)
        result = np.zeros(shape, dtype=np.float64)
        for j, step in enumerate(steps):
            result += (x[j] - np.roll(x[j], 1, axis=j)) / step
        return result

    def apply(x):
        shape, steps = grid(x)
        axes = tuple(range(1, x.ndim))
        spec = np.fft.rfftn(x, axes=axes)
        div = np.zeros_like(spec[0])
        norm = np.zeros_like(div.real)
        symbols = []
        for j, (n, step) in enumerate(zip(shape, steps, strict=True)):
            freq = np.fft.rfftfreq(n) if j == len(shape) - 1 else np.fft.fftfreq(n)
            # The adjoint uses the conjugated symbol, including at Nyquist.
            symbol = -np.expm1(-2j * np.pi * freq) / step
            if n % 2 == 0:
                symbol[n // 2] = 2 / step
            view = [1] * len(shape)
            view[j] = len(freq)
            symbol = symbol.reshape(view)
            symbols.append(symbol)
            div += symbol * spec[j]
            norm += np.abs(symbol) ** 2
        np.divide(div, norm, out=div, where=norm > 0)
        for j, symbol in enumerate(symbols):
            spec[j] -= symbol.conj() * div
        return np.fft.irfftn(spec, s=shape, axes=axes)

    return Constraint("periodic divergence", apply, residual)


def project(array, constraints, *, fixed=None, atol=1e-9, max_iter=128):
    """Run alternating projections, checking all residuals after each sweep.

    fixed is a Boolean mask of immutable source values. A nonconvergent or
    conflicting specification raises ValueError. No feasibility or global
    minimum-distance guarantee is assumed for a composition of projections.
    """
    x = _real(array).copy()
    need(x.size > 0, "empty field")
    checks = (constraints,) if isinstance(constraints, Constraint) else tuple(constraints)
    need(checks and all(isinstance(c, Constraint) for c in checks), "expected constraints")
    need(
        type(max_iter) is int
        and max_iter > 0
        and isinstance(atol, (float, int))
        and not isinstance(atol, bool)
        and np.isfinite(atol)
        and atol >= 0,
        "invalid tolerance or iteration count",
    )
    if fixed is not None:
        fixed = np.asarray(fixed)
        need(fixed.dtype.kind == "b" and fixed.shape == x.shape, "invalid fixed mask")
        pinned = x[fixed].copy()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(max_iter):
            for c in checks:
                if fixed is not None and c.project_fixed is not None:
                    proposal = _real(c.project_fixed(x.copy(), fixed.copy()))
                else:
                    proposal = _real(c.project(x.copy()))
                need(proposal.shape == x.shape, f"{c.name}: projector changed shape")
                x = proposal.copy()
                if fixed is not None:
                    x[fixed] = pinned
            errors = [(c.name, c.violation(x)) for c in checks]
            if all(err <= atol for _, err in errors):
                return x
    name, error = max(errors, key=lambda pair: pair[1])
    raise ValueError(f"constraints did not converge ({name}, residual {error:.6g})")
