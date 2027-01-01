"""Eager selected reads for archival fields, with coalesced packet decoding.

The low-level gather takes an open field view and returns an array. It does
not replace windows.gather's reusable bound object. The matmul entry point
preserves the validation, masking, dtype and overflow policy of products.
"""

from __future__ import annotations

import numpy as np
from fqsci import products
from fqsci._frame import GROUP
from fqsci.codec import DATA, _means
from fqsci.query import _coordinates, run
from fuguequant.layout import TARIFF

__all__ = ["gather", "matmul"]


def _single(view):
    if view.closed:
        raise ValueError("closed archive")
    runs = view._reader.runs[DATA]
    if len(runs) == 1 and view.n == view._count and view.mask is None:
        return runs[0]
    return None


def _decode(view, stream, used):
    """Return the packed FP64 plane and a physical-to-packed offset per packet."""
    unit, width, _ = TARIFF[stream.d]
    packets = np.flatnonzero(used)
    first, last = int(packets[0]), int(packets[-1])
    n = (packets.size - 1) * unit + min(unit, stream.n - last * unit)
    groups = unit // GROUP
    ng = (n + GROUP - 1) // GROUP
    reader = view._reader
    if packets.size == last - first + 1:
        raw = reader._read(stream.offset + first * width, packets.size * width)
        stats = slice(first * groups, first * groups + ng)
        skip = first * unit
    else:
        # Never include an untouched gap. Packet sizes are multiples of GROUP,
        # so packing cannot splice two normalization groups together.
        cuts = np.flatnonzero(np.diff(packets) != 1)
        left = first
        chunks = []
        for cut in cuts:
            right = int(packets[cut]) + 1
            chunks.append(reader._read(stream.offset + left * width, (right - left) * width))
            left = int(packets[cut + 1])
        chunks.append(reader._read(stream.offset + left * width, (last + 1 - left) * width))
        raw = b"".join(chunks)
        del chunks
        stats = (packets[:, None] * groups + np.arange(groups)).ravel()[:ng]
        skip = np.empty(used.size, np.intp)
        skip[packets] = (packets - np.arange(packets.size)) * unit

    # Limit backend workspace. Validate and decode each contacted packet once.
    # The last packet is decoded in full but contributes only its logical tail.
    z = np.empty(n, dtype="<f8")
    decode = reader._backend.decode
    stride = (65536 // unit) * unit
    for start in range(0, n, stride):
        end = min(n, start + stride)
        begin_byte = (start // unit) * width
        end_byte = ((end + unit - 1) // unit) * width
        z[start:end] = decode(raw[begin_byte:end_byte], stream.d, reader._books)[: end - start]

    mu, scale = view._mu[stats], view._scale[stats]
    with np.errstate(over="raise", invalid="raise"):
        avg = _means(z)
        q = n // GROUP
        full = z[: q * GROUP].reshape(q, GROUP)
        full -= avg[:q, None]
        full *= scale[:q, None]
        full += mu[:q, None]
        if q * GROUP != n:
            tail = z[q * GROUP :]
            tail -= avg[-1]
            tail *= scale[-1]
            tail += mu[-1]
    return z, skip


def _packed(pos, skip, unit):
    if isinstance(skip, int):
        return pos - skip
    return pos - skip[pos // unit]


def _finite(y):
    if not np.isfinite(y).all():
        raise ValueError("nonfinite coordinates on reconstruction")
    return y


def gather(view, indices):
    """Read coordinates of an open stored plane, including CSR storage offsets.

    Missing coordinates use the original view's rejection semantics. Apply
    query.run for automatic full reconstruction of physical transforms and
    masks. Negative and boolean coordinates are not accepted.
    """
    idx = _coordinates(indices)
    if idx.size and int(idx.max()) >= view._count:
        raise IndexError("sample outside field")
    stream = _single(view)
    if stream is None:
        return view.gather(idx)()
    if not idx.size:
        return np.empty(idx.shape, dtype=view.dtype)
    unit = TARIFF[stream.d][0]
    used = np.zeros((stream.n + unit - 1) // unit, dtype=bool)
    used[idx // unit] = True
    complex_field = view.dtype.kind == "c"
    if complex_field:
        used[(idx + view.n) // unit] = True
    z, skip = _decode(view, stream, used)
    with np.errstate(over="raise", invalid="raise"):
        real = z[_packed(idx, skip, unit)]
        if not complex_field:
            return _finite(np.asarray(real, dtype=view.dtype).reshape(idx.shape))
        out = np.empty(idx.shape, dtype=view.dtype)
        out.real[...] = real
        out.imag[...] = z[_packed(idx + view.n, skip, unit)]
    return _finite(out)


def _short_rows(view, stream, rows):
    """Select a short list of arbitrary rows without per-coefficient indices."""
    n = view.shape[1]
    ptr = view.indptr
    unit = TARIFF[stream.d][0]
    used = np.zeros((stream.n + unit - 1) // unit, dtype=bool)
    sparse = ptr is not None
    if sparse:
        from scipy.sparse import csr_matrix

        offsets = np.empty(len(rows) + 1, np.intp)
        offsets[0] = 0
        np.cumsum(ptr[rows + 1] - ptr[rows], dtype=np.intp, out=offsets[1:])
        out = np.empty(int(offsets[-1]), dtype=view.dtype)
        columns = np.empty(out.size, view.indices.dtype)
    else:
        out = np.empty(len(rows) * n, dtype=view.dtype)

    complex_field = view.dtype.kind == "c"
    spans = []
    for i, row in enumerate(rows.tolist()):
        if sparse:
            start, end = int(ptr[row]), int(ptr[row + 1])
            if start == end:
                continue
            dest = slice(int(offsets[i]), int(offsets[i + 1]))
            columns[dest] = view.indices[start:end]
        else:
            start, end = row * n, (row + 1) * n
            dest = slice(i * n, (i + 1) * n)
        spans.append((start, end - start, dest))
        used[start // unit : (end - 1) // unit + 1] = True
        if complex_field:
            used[(start + view.n) // unit : (end - 1 + view.n) // unit + 1] = True

    if spans:
        z, skip = _decode(view, stream, used)
        # Every packet between a row's endpoints is present. Only the row's
        # first compact address is needed, even when it crosses many packets.
        planes = ((out.real, 0), (out.imag, view.n)) if complex_field else ((out, 0),)
        with np.errstate(over="raise", invalid="raise"):
            for plane, delta in planes:
                for start, size, dest in spans:
                    p = _packed(start + delta, skip, unit)
                    plane[dest] = z[p : p + size]
        _finite(out)
    if sparse:
        return csr_matrix((out, columns, offsets), shape=(len(rows), n))
    return out.reshape(len(rows), n)


def read_rows(view, key):
    """Local callback for the already normalized key from products._product."""
    if key is None:
        return products._read(view, key)
    stream = _single(view)
    if stream is None:
        return products._read(view, key)
    reverse = False
    if isinstance(key, slice):
        span = range(*key.indices(view.shape[0]))
        if not span or span.step == 1 or len(span) > 64:
            return products._read(view, key)
        if span.step < 0 and view.indptr is None:
            if span.step == -1:
                return products._read(view, key)
            reverse = True
            span = span[::-1]
        rows = np.fromiter(span, dtype=np.intp, count=len(span))
    else:
        rows = key
        if len(rows) <= 1:
            return products._read(view, key)
    restore = None
    if len(rows) > 64:
        # Bound the Python row loop. Re-expand *before* multiplication to keep
        # the original reduction shape, including when row indices repeat.
        if np.unique(rows[:128]).size > 64:
            return products._read(view, key)
        rows, restore = np.unique(rows, return_inverse=True)
        if len(rows) > 64:
            return products._read(view, key)
    if rows[-1] - rows[0] == len(rows) - 1 and np.all(np.diff(rows) == 1):
        block = products._read(view, rows)
    else:
        block = _short_rows(view, stream, rows)
    if restore is not None:
        block = block[restore]
    return block[::-1] if reverse else block


def matmul(
    source, rhs, *, rows=None, backend=None, expected_sha256=None, validation="full", report=None
):
    """Same public semantics as fqsci.products.matmul. Only selected reads change."""
    if products._masked_operand(rhs):
        raise TypeError("expected an unmasked right-hand side")
    x = np.asarray(rhs)
    if x.dtype.kind not in "iufc":
        raise TypeError("expected a numeric right-hand side")
    if x.ndim not in (1, 2):
        raise ValueError("expected a vector or a batch of columns")

    def full(field):
        a = field.values
        return products._product(
            a.shape, getattr(a, "indptr", None), rows, x, lambda key: a if key is None else a[key]
        )

    def local(view):
        return products._product(view.shape, view.indptr, rows, x, lambda key: read_rows(view, key))

    return run(
        source, full, local, backend=backend, expected_sha256=expected_sha256,
        validation=validation, report=report,
    )
