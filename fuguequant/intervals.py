"""Optional union of overlapping logical windows, with no input-dependent cache.

Tables are read in their original dtype rules. Fields are unprojected prefixes
of the existing FieldReader. No encoder, packet, archive format or default
operation is replaced by importing this module.
"""

from __future__ import annotations

import math

from .archive import Reader
from .batch import read_ranges
from .field import FieldReader
from .layout import need
from .progressive import field_ranges

__all__ = ["IntervalPlan", "table_windows", "field_windows"]


class IntervalPlan:
    """Plan half-open requests, preserving order, multiplicity and empty windows.

    The plan stores only coordinates. It may be reused on other immutable input
    arrays with the same number of logical elements. Every call reads its source
    afresh. Construct a separate plan when the requested intervals change.
    """

    __slots__ = ("_size", "_spans", "_scatter")

    def __init__(self, size, intervals):
        need(type(size) is int and size >= 0, "invalid logical size")
        entries = []
        for i, (start, stop) in enumerate(intervals):
            need(
                type(start) is int and type(stop) is int and 0 <= start <= stop <= size,
                "invalid range",
            )
            entries.append((start, stop, i))
        entries.sort()
        spans = []
        scatter = [None] * len(entries)
        empty = False
        for start, stop, i in entries:
            if start == stop:
                empty = True
                continue
            if not spans or start > spans[-1][1]:
                spans.append((start, stop))
            elif stop > spans[-1][1]:
                spans[-1] = (spans[-1][0], stop)
            origin = spans[-1][0]
            scatter[i] = (len(spans) - 1, start - origin, stop - origin)
        if empty:
            k = len(spans)
            spans.append((0, 0))
            scatter = [item if item is not None else (k, 0, 0) for item in scatter]
        self._size = size
        self._spans = tuple(spans)
        self._scatter = tuple(scatter)

    @property
    def size(self):
        return self._size

    @property
    def covered(self):
        """Number of distinct requested positions."""
        return sum(b - a for a, b in self._spans)

    def _split(self, values):
        return [values[i][a:b].copy() for i, a, b in self._scatter]

    def read(self, reader, key, *, native=False):
        """Return one independent array per requested interval of a logical table."""
        if not isinstance(reader, Reader):
            raise TypeError("expected Reader")
        need(math.prod(reader.layout.by[key][1]) == self._size, "different logical size")
        return self._split(read_ranges(reader, key, self._spans, native=native))

    def field(self, reader, *, layers=None):
        """Read unprojected field values including gains and protected entries."""
        if not isinstance(reader, FieldReader):
            raise TypeError("expected FieldReader")
        need(math.prod(reader.shape) == self._size, "different logical size")
        return self._split(field_ranges(reader, self._spans, layers=layers))


def table_windows(reader, key, intervals, *, native=False):
    """Construct and execute a single-use table plan."""
    if not isinstance(reader, Reader):
        raise TypeError("expected Reader")
    size = math.prod(reader.layout.by[key][1])
    return IntervalPlan(size, intervals).read(reader, key, native=native)


def field_windows(reader, intervals, *, layers=None):
    """Construct and execute a single-use unprojected field plan."""
    if not isinstance(reader, FieldReader):
        raise TypeError("expected FieldReader")
    return IntervalPlan(math.prod(reader.shape), intervals).field(reader, layers=layers)
