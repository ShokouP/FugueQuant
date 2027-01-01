"""Single-array and named-array adapters, using the standard FQ directory."""

from __future__ import annotations

from io import BytesIO

import numpy as np

from .archive import DTYPES, _arrays
from .layout import need

# A standalone FP64 signal has an explicit, portable FP32 storage view. A
# state dict instead keeps all FP64 tensors raw under their original names.
_F64_KEY = "array.f64"


class ArraySource:
    """Flat C-order slices. Strided inputs make a copy of at most one chunk."""

    def __init__(self, state):
        self.arrays = _arrays(state)
        self.specs = {k: (dt, a.shape) for k, (dt, a) in self.arrays.items()}

    def read(self, name, start, count):
        dt, a = self.arrays[name]
        need(
            type(start) is int and type(count) is int and 0 <= start <= start + count <= a.size,
            "invalid array range",
        )
        x = (a.reshape(-1) if a.flags.c_contiguous else a.flat)[start : start + count]
        with np.errstate(over="raise", invalid="raise"):
            return x.astype(DTYPES[dt], copy=False)


class SignalSource(ArraySource):
    """A standalone array uses roles independent of its rank or name."""

    def __init__(self, array):
        need(
            isinstance(array, np.ndarray)
            and (array.dtype.kind == "f" or array.dtype.name == "bfloat16"),
            "expected a nonempty float16, float32, float64 or bfloat16 NumPy array",
        )
        # The layout supports raw FP64 and coded FP32. Use the marked FP32
        # representation for full-size FP64 signals, without a whole-array cast.
        key = (
            _F64_KEY
            if array.dtype.kind == "f" and array.itemsize == 8 and array.size >= 1024
            else "array"
        )
        super().__init__({key: array})
        self.original_bytes = array.nbytes
        if key == _F64_KEY:
            self.arrays[key] = ("F32", array)
            self.specs[key] = ("F32", array.shape)
        self.default_roles = {key: 32 if array.size >= 1024 else 0}

    def configure(self, roles):
        """A raw override always stores original FP64 bytes, with no cast."""
        if _F64_KEY in self.arrays:
            if "array" in roles and roles["array"] == 0:
                key = "array"
            else:
                key = _F64_KEY
            if roles.get(key) == 0:
                a = self.arrays[_F64_KEY][1]
                self.arrays = {key: ("F64", a)}
                self.specs = {key: ("F64", a.shape)}
                self.default_roles = {key: 0}


def encode(array, budget=None, *, field_cap=None, backend=None):
    """Return one standard .fq archive as bytes, including its full directory.

    For file output use fq.compress(array, budget=..., output=...).
    Uses a lossy FP32/BF16 path for float64 signals of 1,024 or more values.
    """
    from .core import write_archive
    from .sdk import _make_plan

    source = SignalSource(array)
    p = _make_plan(source, budget=budget, field_cap=field_cap)
    buf = BytesIO()
    write_archive(source, p, buf, backend=backend)
    return buf.getvalue()


def decode(source, *, expected_sha256=None, backend=None, **kwargs):
    """Decode a single-array archive. BF16 returns expanded FP32 values."""
    from .io import open as open_archive

    with open_archive(source, expected_sha256=expected_sha256, backend=backend, **kwargs) as r:
        need(len(r.layout.by) == 1, "expected one tensor, use fq.unpack for a mapping")
        key = next(iter(r))
        dt, _, role = r.layout.by[key]
        a = r.tensor(key, native=dt != "BF16")
        if key == _F64_KEY and dt == "F32" and role and a.size >= 1024:
            return a.astype(np.float64)
        return a
