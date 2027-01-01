"""Strict one-pass decoding for v0.3 standard, two-array science anchors.

Every role and physical charge of this exact directory is known. The parent
Reader still validates and decodes the entire contents of each run, in bounded
chunks. An unrelated directory is always handed back to the public decoder.
The selected-read helper below never accepts a view exposed to a callback.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from fuguequant.layout import Run, price

from ._frame import MAX_ARCHIVE
from ._window_reader import WindowReader
from .codec import DATA, META, _means, _repeat, _restore, reconstruct
from .scaled import loads, restore


def _final(field):
    return restore(field)


def _stream(r):
    """Match the original vector chunk boundaries, including the 1024-position tail."""
    original = r.runs[DATA]
    (raw,) = original
    tail = raw.n % 1024
    if not tail or raw.n < 1024:
        return r.tensor(DATA)
    main = raw.n - tail
    size, fields = price(raw.d, main)
    # These readers are private to one query. Retain no altered layout on exit.
    r.runs[DATA] = [
        Run(raw.d, 0, main, raw.offset, size, fields),
        Run(raw.d, main, tail, raw.offset + size, *price(raw.d, tail)),
    ]
    try:
        return r.tensor(DATA)
    finally:
        r.runs[DATA] = original


def checked_field(data, backend=None, expected_sha256=None):
    """Return (field, route). Always read, decode and hash the entire archive."""
    if not isinstance(data, bytes) or len(data) > MAX_ARCHIVE:
        raise ValueError("expected bounded archive bytes")
    digest = sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("archive digest mismatch")
    with WindowReader(data, backend=backend) as r:
        if r.short_header:
            # Reader.tensor uses Reader.read and checks the decoded count,
            # including the last, possibly padded packet. All values are
            # checked through the public codec and physical reconstruction.
            descriptor = r.tensor(META, native=True).tobytes()
            numerical = _stream(r)
            return _final(reconstruct(descriptor, numerical)), "single-pass"
    return loads(data, backend=backend), "official-layout"


def restore_view(view):
    """Restore a pristine, fully parsed standard view with missing values or a transform."""
    if not view.short_header or view.closed:
        raise ValueError("expected an open standard anchor")
    # The view has checked the descriptor, arrays, group counts, positive
    # scales and validity bits. Reuse these, but decode *all* physical packets
    # with the original bounded iterator, also for a scalar request.
    v = _stream(view._reader)
    if v.shape != (view._m,) or not np.isfinite(v).all():
        raise ValueError("invalid real component stream")
    y = v.astype("<f8")
    with np.errstate(over="raise", invalid="raise"):
        y -= _repeat(_means(y), view._m)
        y = y * _repeat(view._scale, view._m) + _repeat(view._mu, view._m)
        if view.dtype.kind == "c":
            z = np.empty(view.n, view.dtype)
            z.real, z.imag = y[: view.n], y[view.n :]
        else:
            z = y.astype(view.dtype)
    flags = view.bad if view.bad is not None else np.zeros(view._count, bool)
    parts = {"aux/" + k: value for k, value in view.aux.items()}
    if view._saved is not None:
        parts["saved"] = view._saved
    if view.indptr is not None:
        parts["ptr"], parts["col"] = view.indptr, view.indices
    return _final(_restore(z, view.meta, parts, flags, view.mask))
