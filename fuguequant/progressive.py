"""Optional queries on the public progressive FieldReader format (including d128)."""

from __future__ import annotations

import math

import numpy as np

from .batch import read_ranges
from .field import FieldReader, _layer
from .layout import need
from .matrix import _contract

__all__ = ["field_products", "field_ranges"]


def field_products(field, vectors, *, layers=None):
    """Apply one selected prefix to a stack of real row vectors, returning (k, rows).

    Each layer is read once per underlying field tile, independently of k. Every
    right hand side sees the original v0.3.0 contraction order and protected
    values. No global constraints or inverse physical transforms are imposed.
    """
    if not isinstance(field, FieldReader):
        raise TypeError("use a FieldReader")
    need(len(field.shape) == 2, "expected a matrix")
    length = field._length(layers)
    query = np.asarray(vectors)
    need(
        query.ndim == 2
        and query.shape[0] != 0
        and query.shape[1] == field.shape[1]
        and query.dtype.kind in "fiu",
        "expected a nonempty stack of real vectors",
    )
    query = np.ascontiguousarray(query, dtype=np.float64)
    need(np.isfinite(query).all(), "nonfinite input")
    result = np.zeros((len(query), field.shape[0]), dtype=np.float64)
    for begin, tile in field._tiles(length):
        for i, vec in enumerate(query):
            _contract(tile, vec, result[i], begin)
    need(np.isfinite(result).all(), "nonfinite product")
    return result


def field_ranges(field, ranges, *, layers=None):
    """Read half-open intervals in the logical field with all outliers restored.

    Requests are coalesced separately for each layer and gain array. This
    evaluates the same unprojected prefix as FieldReader.read(layers=...).
    """
    if not isinstance(field, FieldReader):
        raise TypeError("use a FieldReader")
    length = field._length(layers)
    count = math.prod(field.shape)
    spans = [(a, b) for a, b in ranges]
    for a, b in spans:
        need(type(a) is int and type(b) is int and 0 <= a <= b <= count, "invalid range")
    result = [np.zeros(b - a, dtype=np.float64) for a, b in spans]
    group = field.group_size
    if group:
        blocks = [(a // group, (b - 1) // group + 1) if a < b else (0, 0) for a, b in spans]
    with np.errstate(over="raise", invalid="raise"):
        for i in range(length):
            gain, code = _layer(i)
            chunks = read_ranges(field._reader, code, spans)
            if group:
                scales = read_ranges(field._reader, gain, blocks)
            for j, (a, b) in enumerate(spans):
                if group:
                    g = scales[j]
                    need((g > 0).all(), "nonpositive group gain")
                    scale = g[np.arange(a, b) // group - a // group].astype(np.float64)
                    result[j] += chunks[j] * scale
                else:
                    result[j] += chunks[j]
        for j, (a, b) in enumerate(spans):
            lo, hi = np.searchsorted(field._index, (a, b))
            result[j][field._index[lo:hi] - a] = field._values[lo:hi]
            need(np.isfinite(result[j]).all(), "nonfinite field")
    return result
