"""Explicit scientific read policies for local v0.3.0 archives.

The default reads the full file, checking grid scales before public inversion.
The checked route hashes and validates every packet, decoding once on
standard anchors. Other layouts use the public implementation.
The selected route requires a previously checked, immutable input. It verifies
the directory, descriptor and the packets actually queried. An expected SHA-256
pins the complete byte stream, at the cost of a full scan. No policy
repairs a damaged archive. A fallback is for unsupported *valid* shapes or
representations only. Never reuse a handle or a digest from an earlier call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._checked import checked_field, restore_view
from ._coordinate_types import unambiguous
from ._frame import MAX_ARCHIVE
from .operators import TAG
from .scaled import loads
from .windows import open_field

__all__ = ["NeedFull", "run", "take"]


class NeedFull(Exception):
    """A valid field requires the reference operation on the full reconstruction."""


def _source(source):
    if isinstance(source, (bytes, bytearray, memoryview)):
        if memoryview(source).nbytes > MAX_ARCHIVE:
            raise ValueError("oversized scientific archive")
        return bytes(source)
    path = Path(source)
    if path.stat().st_size > MAX_ARCHIVE:
        raise ValueError("oversized scientific archive")
    return path


def _read(path):
    with path.open("rb") as fp:
        n = fp.seek(0, 2)
        if n > MAX_ARCHIVE:
            raise ValueError("oversized scientific archive")
        fp.seek(0)
        data = fp.read(n)
        if len(data) != n or fp.read(1):
            raise ValueError("changed scientific archive")
        return data


def run(source, full, local, *, backend=None, expected_sha256=None, validation="full", report=None):
    """Evaluate full(Field) or, on explicit request, local(open field view).

    Both callables must return eager results and implement the same operation.
    local may raise NeedFull(reason) for an unsupported representation.
    Other exceptions propagate. A selected read need not detect corruption in
    unselected packets. Use the default to validate numerical packets globally.
    A caller-owned dict receives routing information on success.
    """
    if not isinstance(validation, str) or validation not in ("full", "checked", "selected"):
        raise ValueError("validation must be 'full', 'checked' or 'selected'")
    if report is not None and not isinstance(report, dict):
        raise TypeError("report must be a dict")
    if not callable(full) or not callable(local):
        raise TypeError("expected full and local operations")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str):
            raise TypeError("expected_sha256 must be a string")
        expected_sha256 = expected_sha256.lower()
    src = _source(source)
    route = "full"
    reason = "requested"
    done = False
    if validation == "selected":
        if expected_sha256 is not None and not isinstance(src, bytes):
            src = _read(src)
        with open_field(src, backend=backend, expected_sha256=expected_sha256) as view:
            pristine = True
            if TAG in view.attrs:
                reason = "transform"
            elif view.mask is not None:
                reason = "mask"
            elif view.bad is not None and view.bad.any():
                reason = "nonfinite"
            else:
                pristine = False
                try:
                    result = local(view)
                except NeedFull as exc:
                    reason = str(exc) or "unsupported"
                else:
                    route, reason = "selected", "direct"
            if route == "full" and view.short_header and pristine:
                field = restore_view(view)
                done = True
            elif route == "full" and not isinstance(src, bytes):
                # If a path is replaced between calls, finish on the same handle.
                src = view._reader._read(0, view.size)
    if route == "full":
        if not done:
            data = src if isinstance(src, bytes) else _read(src)
            if validation == "checked":
                field, reason = checked_field(data, backend, expected_sha256)
            else:
                field = loads(data, backend=backend, expected_sha256=expected_sha256)
        result = full(field)
    if report is not None:
        report.update(
            validation=validation,
            route=route,
            reason=reason,
            digest_checked=expected_sha256 is not None,
        )
    return result


def _coordinates(indices):
    """Check before dtype promotion can turn embedded booleans into integers."""
    unambiguous(indices)
    idx = np.asarray(indices)
    if isinstance(indices, (list, tuple)) and not idx.size:
        idx = np.empty(idx.shape, np.intp)
    if idx.dtype.kind not in "iu":
        raise TypeError("integer sample indices required")
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) > np.iinfo(np.intp).max):
        raise IndexError("sample outside field")
    return idx.astype(np.intp, copy=False)


def take(source, indices, *, backend=None, expected_sha256=None, validation="full", report=None):
    """Return a flat gather, preserving order and the shape of the request.

    Index the physical field *after* any declared inverse transform, in C order.
    For a CSR field these are storage offsets into its data array. Negative
    indices, Boolean coordinates, and nonintegral entries are rejected.
    A plain empty list is allowed. A scalar index returns a zero-dimensional
    array. Missing values and masks are preserved by the reference route.
    """
    idx = _coordinates(indices)

    def check(n):
        if idx.size and int(idx.max()) >= n:
            raise IndexError("sample outside field")

    def full(field):
        a = field.values
        if getattr(a, "format", None) == "csr":
            a = a.data
        check(a.size)
        # Flattening the request first preserves a mask for scalar gathers.
        return a.reshape(-1)[idx.reshape(-1)].reshape(idx.shape)

    def local(view):
        check(view.n)
        from .coalesced import gather

        return gather(view, idx)

    return run(
        source,
        full,
        local,
        backend=backend,
        expected_sha256=expected_sha256,
        validation=validation,
        report=report,
    )
