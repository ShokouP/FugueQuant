"""Single entry points for ordinary and explicitly structured fields."""

from __future__ import annotations

from . import codec
from ._frame import Field
from .operators import TAG, inverse, transform


def prepare(field, *, mode="plain", spacing=None):
    """Return a prepared object with plan(level=...,cap=...) and dumps(...).

    A cap is an upper bound on the full FQ file. The default level without
    a cap is 32. Role 32 is used to anchor a mixed-rate budget by default.
    """
    if mode == "plain":
        if spacing is not None:
            raise ValueError("spacing is only used by dirichlet and orbital")
        if isinstance(field, Field) and TAG in (field.attrs or {}):
            raise ValueError("reserved descriptor tag")
        return codec.prepare(field)
    if mode not in ("dirichlet", "orbital") and spacing is not None:
        raise ValueError("spacing is only used by dirichlet and orbital")
    return codec.prepare(transform(field, mode, spacing=spacing))


def dumps(field, level=32, *, mode="plain", spacing=None, cap=None, backend=None):
    return prepare(field, mode=mode, spacing=spacing).dumps(
        level, cap=cap, backend=backend
    )


def loads(blob, *, expected_sha256=None, backend=None):
    encoded = codec.loads(blob, expected_sha256=expected_sha256, backend=backend)
    if TAG in encoded.attrs:
        return inverse(encoded)
    return encoded
