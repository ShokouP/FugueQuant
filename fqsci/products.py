"""Matrix products on the physical values of a scientific archive."""

from __future__ import annotations

import operator

import numpy as np

from ._coordinate_types import unambiguous
from ._frame import MAX_COUNT
from .query import run

__all__ = ["matmul"]


def _integer(value):
    if np.ma.isMaskedArray(value):
        raise TypeError("masked row indices are not supported")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("boolean row indices are not supported")
    return operator.index(value)


def _row(value, m):
    i = _integer(value)
    if not -m <= i < m:
        raise IndexError("row outside matrix")
    return i % m


def _rows(rows, m):
    if rows is None:
        return None
    if isinstance(rows, slice):
        parts = (rows.start, rows.stop, rows.step)
        key = slice(*(None if part is None else _integer(part) for part in parts))
        # Normalize with Python integers before SciPy narrows to its index dtype.
        # An oversized stride can select at most one row. For negative steps
        # a normalized stop of -1 means "before row 0", not the last row.
        start, stop, step = key.indices(m)
        if step < 0:
            if start <= stop:
                return slice(0, 0)
            return slice(start, None if stop == -1 else stop, max(step, -m))
        return slice(start, stop, min(step, m))
    if np.ma.isMaskedArray(rows):
        raise TypeError("masked row indices are not supported")
    if isinstance(rows, np.ndarray):
        if rows.ndim > 1 or rows.dtype.kind not in "iu":
            raise TypeError("expected a one-dimensional integer row index")
        index = np.asarray(rows).reshape(-1)
        # Test as Python integers before any cast, including for uint64.
        if index.size and (int(index.min()) < -m or int(index.max()) >= m):
            raise IndexError("row outside matrix")
        return index.astype(np.intp, copy=False) % m
    if isinstance(rows, (list, tuple, range)):
        # A bulk conversion would silently promote a mixed [0, True] to integers.
        return np.fromiter((_row(v, m) for v in rows), dtype=np.intp, count=len(rows))
    return np.array([_row(rows, m)], dtype=np.intp)


def _read(view, key):
    """Request one interval or the union of the selected rows' packets."""
    m, n = view.shape
    ptr = view.indptr
    reverse = False
    interval = None
    if key is None:
        interval = (0, m)
    elif isinstance(key, slice):
        span = range(*key.indices(m)) or range(0)
        reverse = span.step < 0 and ptr is None
        if reverse:
            span = span[::-1]
        if span.step == 1:
            interval = (span.start, span.stop)
        else:
            key = np.fromiter(span, dtype=np.intp, count=len(span))
    elif not key.size:
        interval = (0, 0)
    elif key[-1] - key[0] == key.size - 1 and np.all(np.diff(key) == 1):
        interval = (int(key[0]), int(key[-1]) + 1)

    if ptr is None:
        if interval is not None:
            lo, hi = interval
            block = view.window(lo * n, hi * n)().reshape(hi - lo, n)
        else:
            block = view.gather(key[:, None] * n + np.arange(n, dtype=np.intp))()
        return block[::-1] if reverse else block

    from scipy.sparse import csr_matrix

    if interval is not None:
        lo, hi = interval
        begin, end = int(ptr[lo]), int(ptr[hi])
        values = view.window(begin, end)()
        columns = view.indices[begin:end]
        offsets = ptr[lo : hi + 1] - begin
    else:
        # Map each output nonzero to its original storage coordinate.
        # Empty rows advance offsets by zero, repeated rows repeat their data.
        starts = ptr[key].astype(np.intp)
        sizes = ptr[key + 1] - starts
        offsets = np.empty(key.size + 1, dtype=np.intp)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        ids = np.arange(offsets[-1], dtype=np.intp)
        ids += np.repeat(starts - offsets[:-1], sizes)
        values = view.gather(ids)()
        columns = view.indices[ids]

    return csr_matrix((values, columns, offsets), shape=(len(offsets) - 1, n))


def _check_overflow(matrix, rhs, y):
    """Reject a nonfinite dot of finite operands, retaining source NaNs and masks."""
    ok = np.isfinite(np.ma.getdata(y))
    if np.ma.isMaskedArray(y):
        ok |= np.ma.getmaskarray(y)
    if ok.all():
        return
    if rhs.ndim == 1:
        rhs, ok = rhs[:, None], ok[:, None]
    for i in np.flatnonzero(~ok.all(axis=1)):
        if getattr(matrix, "format", None) == "csr":
            start, stop = matrix.indptr[i : i + 2]
            a = matrix.data[start:stop]
            columns = matrix.indices[start:stop]
        else:
            a = np.ma.filled(matrix[i], 0)
            columns = slice(None)
        if np.isfinite(a).all():
            for j in np.flatnonzero(~ok[i]):
                if np.isfinite(rhs[columns, j]).all():
                    raise FloatingPointError("nonfinite matrix product from finite operands")


def _product(shape, indptr, rows, rhs, select):
    if len(shape) != 2:
        raise ValueError("expected a two-dimensional physical field")
    m, n = shape
    if rhs.shape[0] != n:
        raise ValueError("right-hand side must have one entry per matrix column")
    key = _rows(rows, m)
    restore = None
    if isinstance(key, np.ndarray) and key.size * n > MAX_COUNT:
        # Repeated row requests can be far larger than the stored matrix.
        count = key.size * n if indptr is None else int(
            np.sum(indptr[key + 1] - indptr[key], dtype=np.int64)
        )
        if count > MAX_COUNT:
            key, restore = np.unique(key, return_inverse=True)
    matrix = select(key)
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.ma.dot(matrix, rhs) if np.ma.isMaskedArray(matrix) else matrix @ rhs
    _check_overflow(matrix, rhs, y)
    return y if restore is None else y[restore]


def _masked_operand(value):
    # Preserve the numeric dtype rule before promotion can hide boolean
    # entries, and reject masks in structural sequences such as deque.
    try:
        unambiguous(value)
    except TypeError:
        return True
    return False


def matmul(
    source, rhs, *, rows=None, backend=None, expected_sha256=None, validation="full", report=None
):
    """Multiply selected physical rows by a vector or a batch of columns.

    For a dense or CSR field with shape (m, n), rhs is an unmasked numeric
    array of shape (n,) or (n, k). The result has shape (s,) or (s, k) for
    s selected rows. A single integer keeps the row axis. Use None for all
    rows, a Python slice or a one-dimensional integer sequence. Negative
    indices, duplicates, arbitrary order and an empty selection are allowed.

    This is ordinary matrix multiplication, without conjugation. A masked
    field follows numpy.ma.dot, including its zero fill for arithmetic and
    its mask for all-missing rows. Missing observations are not measured
    zeros. No weights are renormalized. Unmasked nonfinite values follow
    NumPy or SciPy arithmetic, including zero times infinity. A nonfinite
    unmasked result from finite contributing operands raises FloatingPointError.
    Very large repeated selections can multiply distinct rows once and then
    restore order, so floating-point reductions can differ in their last bits.

    A path or bytes-like archive is fully decoded by default. Use 'selected'
    only for a previously verified immutable archive. It reads the descriptor
    and the needed numerical packets of plain fields. Transformed fields,
    masks and protected nonfinite values use the full physical reconstruction.
    expected_sha256 costs a full scan. A report dict receives the route and
    reason on success. No error from a damaged requested packet is suppressed.
    """
    if _masked_operand(rhs):
        raise TypeError("expected an unmasked, non-boolean numeric right-hand side")
    x = np.asarray(rhs)
    if x.dtype.kind not in "iufc":
        raise TypeError("expected a numeric right-hand side")
    if x.ndim not in (1, 2):
        raise ValueError("expected a vector or a batch of columns")

    def full(field):
        a = field.values
        return _product(
            a.shape, getattr(a, "indptr", None), rows, x, lambda key: a if key is None else a[key]
        )

    def local(view):
        return _product(view.shape, view.indptr, rows, x, lambda key: _read(view, key))

    return run(
        source, full, local, backend=backend, expected_sha256=expected_sha256,
        validation=validation, report=report,
    )
