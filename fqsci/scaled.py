"""Explicit preflight of the v0.3 Cartesian transform's floating-point range.

No unit conversion, change of codes, metadata or replacement of fqsci itself.
Use scaled.prepare / scaled.dumps on new files. These checks concern arithmetic
range, not conditioning, physical validity, discretization or codec accuracy.
Previously lost values cannot be recovered from a legacy archive.
"""

from __future__ import annotations

import math
import sys
from numbers import Real

import numpy as np

from . import codec, profiles
from ._frame import Field
from .operators import TAG, inverse, transform

__all__ = ["prepare", "dumps", "loads"]

_SPATIAL = ("dirichlet", "orbital")


def _steps(shape, spacing, shift):
    if spacing is None or np.ma.isMaskedArray(spacing):
        raise ValueError("supply one unmasked positive real step per dimension")
    if isinstance(spacing, (dict, str, bytes, set, frozenset)):
        raise TypeError("ordered numeric steps required")
    if not 1 <= len(shape) <= 3 or len(spacing) != len(shape):
        raise ValueError("one spacing per dimension required")
    steps = []
    upper = shift
    for n, dx in zip(shape, spacing):
        if not n or isinstance(dx, (bool, np.bool_)) or not isinstance(dx, Real):
            raise TypeError("positive integer grid lengths and real steps required")
        try:
            h = float(dx)
        except OverflowError as exc:
            raise ValueError("spacing outside float64 range") from exc
        if not math.isfinite(h) or h <= 0:
            raise ValueError("finite positive spacing required")
        # Same eigenvalue scale as the released inverse. Both ends of the
        # positive frequency interval and the maximum sum must be in range.
        square = h * h
        angle = math.pi / (2 * int(n) + 2)
        small = 2 * math.sin(angle) / h
        large = 2 * math.sin(int(n) * angle) / h
        upper += large * large
        if (
            not sys.float_info.min <= square <= sys.float_info.max
            or not sys.float_info.min <= small * small
            or not math.isfinite(upper)
        ):
            raise ValueError("unsafe finite-difference scale; rescale coordinates explicitly")
        steps.append(h)
    if len(steps) != len(shape):
        raise ValueError("inconsistent spacing count")
    return steps


def prepare(field, *, mode="plain", spacing=None):
    """Use the original representation, refusing unrepresentable grid scales."""
    if mode not in _SPATIAL:
        return profiles.prepare(field, mode=mode, spacing=spacing)
    values = field.values if isinstance(field, Field) else field
    steps = _steps(np.shape(values), spacing, float(mode == "orbital"))
    with np.errstate(under="raise", divide="raise", over="raise", invalid="raise"):
        encoded = transform(field, mode, spacing=steps)
    return codec.prepare(encoded)


def dumps(field, level=32, *, mode="plain", spacing=None, cap=None, backend=None):
    return prepare(field, mode=mode, spacing=spacing).dumps(level, cap=cap, backend=backend)


def restore(encoded):
    if TAG not in encoded.attrs:
        return encoded
    recipe = encoded.attrs[TAG]
    if not isinstance(recipe, dict):
        raise ValueError("invalid transform descriptor")
    mode = recipe.get("mode")
    if mode in _SPATIAL:
        _steps(encoded.values.shape, recipe.get("spacing"), float(mode == "orbital"))
    return inverse(encoded)


def loads(blob, *, expected_sha256=None, backend=None):
    """Check the stored recipe before the public inverse transform."""
    return restore(codec.loads(blob, expected_sha256=expected_sha256, backend=backend))
