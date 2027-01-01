"""Optional batching around the original v0.3.0 Reader and writer.

No global cache, new archive fields, backend replacement, search policy or
model hooks. Scopes are one immutable reader or one explicit iterator.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import OrderedDict

import numpy as np

from . import _codec
from .archive import Reader, bf16_bits, dumps
from .layout import TARIFF, need, settings

__all__ = ["iter_budgets", "read_ranges"]


def read_ranges(reader, key, ranges, *, native=False):
    """Return a list of independent flat arrays for half-open [start, stop) pairs.

    A request may mix order, duplicates and overlapping ranges. Never add a
    packet in an unread hole. Coalescing still uses the original reader, so a
    region crossing runs or internal chunks can require several I/O calls.
    """
    if not isinstance(reader, Reader):
        raise TypeError("expected Reader or ArchiveReader")
    dt, shape, role = reader.layout.by[key]
    n = math.prod(shape)
    spans = [(a, b) for a, b in ranges]
    ordered = []
    empty = []
    for i, (lo, hi) in enumerate(spans):
        need(type(lo) is int and type(hi) is int and 0 <= lo <= hi <= n, "invalid range")
        if lo == hi:
            empty.append(i)
        else:
            ordered.append((lo, hi, i))
    result = [None] * len(spans)
    if empty:
        e = reader.read(key, 0, 0, native=native)
        for i in empty:
            result[i] = e.copy()
    if not ordered:
        return result

    # Decode a shared packet only once. Convert *only* requested values when
    # narrowing coded data, preserving the original failure domain.
    narrow = role and native and dt in ("F16", "BF16")
    runs = reader.runs[key]
    starts = [r.pos for r in runs]

    def boundary(pos, right):
        if not role:
            return pos + int(right)
        r = runs[bisect_right(starts, pos) - 1]
        unit = TARIFF[r.d][0]
        return r.pos + min(r.n, ((pos - r.pos) // unit + int(right)) * unit)

    ordered.sort()
    i = 0
    while i < len(ordered):
        first, end, _ = ordered[i]
        last = boundary(end - 1, True)
        j = i + 1
        while j < len(ordered):
            a, b, _ = ordered[j]
            if a > end and boundary(a, False) > last:
                break
            if b > end:
                end = b
                last = boundary(end - 1, True)
            j += 1
        buf = reader.read(key, first, end - first, native=native and (not narrow or j == i + 1))
        if j == i + 1:
            result[ordered[i][2]] = buf
        else:
            for a, b, index in ordered[i:j]:
                part = buf[a - first : b - first]
                if narrow:
                    with np.errstate(over="raise", invalid="raise"):
                        result[index] = bf16_bits(part) if dt == "BF16" else part.astype("<f2")
                else:
                    result[index] = part.copy()
        i = j
    return result


class _Requests:
    """Memoize exact *whole backend calls*, never split a floating-point batch."""

    def __init__(self, impl, profile, limit):
        self._impl = impl
        self._books = settings(profile)
        self._limit = limit
        self._items = OrderedDict()
        self._size = self._peak = self.calls = self.hits = self.evictions = 0
        self.avoided_input_bytes = 0

    def encode(self, data, d, books):
        need(books == self._books and isinstance(data, bytes), "unexpected encoder input")
        self.calls += 1
        key = d, data
        if key in self._items:
            self.hits += 1
            self.avoided_input_bytes += len(data)
            self._items.move_to_end(key)
            return self._items[key]
        out = self._impl.encode(data, d, books)
        size = len(data) + len(out)
        if size <= self._limit:
            while self._size + size > self._limit:
                (_, prev), val = self._items.popitem(last=False)
                self._size -= len(prev) + len(val)
                self.evictions += 1
            self._items[key] = out
            self._size += size
            self._peak = max(self._size, self._peak)
        return out

    def totals(self):
        return {
            "calls": self.calls,
            "hits": self.hits,
            "evictions": self.evictions,
            "avoided_input_bytes": self.avoided_input_bytes,
            "payload_bytes": self._size,
            "peak_payload_bytes": self._peak,
            "entries": len(self._items),
        }


def iter_budgets(
    state, limits, *, roles=None, profile="standard", backend=None, cache_bytes=8 << 20
):
    """Yield (archive_bytes, running_stats) for each (byte_cap, field_cap) pair.

    Use an unchanged array mapping, fixed backend and floating-point environment.
    Pass None for an absent cap. Only the default unweighted, nonadaptive writer
    is supported. The cache limit covers retained input + encoded byte payloads,
    excluding Python overhead, active allocations and delivered archives.
    Results are incremental; an invalid later limit raises at that item.
    """
    from .native import Native

    need(type(cache_bytes) is int and cache_bytes >= 0, "expected nonnegative cache_bytes")
    need(profile in ("standard", "qm41"), "expected a writable profile")
    if backend is not None and backend is not _codec and type(backend) is not Native:
        raise TypeError("use the original NumPy or Native encoder")
    impl = _codec if backend is None else backend
    cache = _Requests(impl, profile, cache_bytes)
    for byte_cap, field_cap in limits:
        out = dumps(
            state,
            roles=roles,
            profile=profile,
            backend=cache,
            cap=byte_cap,
            field_cap=field_cap,
        )
        yield out, cache.totals()
        del out  # do not retain the preceding archive during the next encode
