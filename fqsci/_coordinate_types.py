"""Validate coordinates and operands before NumPy can discard embedded masks."""

from __future__ import annotations

from array import array
from collections.abc import Mapping

import numpy as np


def _items(value, error):
    # A numeric array has an explicit dtype. Indexing an arbitrary length
    # sequence can instead hide a mixture of bool/int or masked scalars.
    if np.ma.isMaskedArray(value):
        raise error("masked coordinates or operands are ambiguous")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            raise error("boolean coordinates or operands are ambiguous")
        return None
    if isinstance(value, (bool, np.bool_)):
        raise error("boolean coordinates or operands are ambiguous")
    if isinstance(value, memoryview):
        if value.format.lstrip("@=<>!") == "?":
            raise error("boolean coordinates or operands are ambiguous")
        return None
    if isinstance(value, (int, float, complex, np.generic, range, str, bytes, bytearray, array)):
        return None
    # Covers deque, UserList and NumPy's structural sequence protocol.
    # Never advance a one-shot iterator. The final shape/dtype check rejects
    # generators and non-array mappings. Ignore scalar non-sequences.
    cls = type(value)
    if not hasattr(cls, "__getitem__") or not hasattr(cls, "__len__") or isinstance(value, Mapping):
        return None
    try:
        len(value)
    except TypeError:
        return None
    return iter(value)


def unambiguous(value, error=TypeError):
    """Check array-likes before promotion. Stable inputs are required during use."""
    it = _items(value, error)
    if it is None:
        return
    stack = [it]
    sentinel = object()
    while stack:
        item = next(stack[-1], sentinel)
        if item is sentinel:
            stack.pop()
            continue
        sub = _items(item, error)
        if sub is not None:
            if len(stack) >= 64:
                raise error("cyclic or excessively nested coordinates or operands")
            stack.append(sub)
