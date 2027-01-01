"""Bounded-memory encoder for the portable FugueQuant wire format.

Inputs expose their metadata first and implement read(name, start, count).
All positions are scalar indices in C order. No model graph is evaluated.
"""

from __future__ import annotations

import math
import os
from hashlib import sha256
from pathlib import Path
from typing import Protocol

import numpy as np

from . import _codec
from .archive import _CHUNK, DTYPES, _finite, bf16_bits
from .layout import RAW, TARIFF, need, settings


class TensorSource(Protocol):
    specs: dict[str, tuple[str, tuple[int, ...]]]

    def read(self, name: str, start: int, count: int) -> np.ndarray:
        """Return a flat source slice. BF16 uses little-endian uint16 bits."""


def source_bytes(specs):
    return sum(math.prod(shape) * RAW[dt] for dt, shape in specs.values())


def check_fp16(values):
    """A finite reconstructed FP32 packet can still overflow its native dtype."""
    with np.errstate(over="ignore", invalid="ignore"):
        fits = np.isfinite(values.astype("<f2")).all()
    need(fits, "reconstruction overflows FP16; use FP32 or store this tensor raw")


def write_archive(source: TensorSource, plan, stream, *, backend=None):
    """Write the exact planned step. No allocation depends on any data value."""
    need(
        plan.feasible,
        f"infeasible budget: need {plan.minimum_bytes} bytes, "
        f"{plan.minimum_fields} fields at minimum",
    )
    layout = plan.layout
    need(layout.profile != "nano", "Nano is a read-only profile")
    need(
        source.specs == {k: (d, s) for k, (d, s, _) in layout.by.items()},
        "source metadata changed after planning",
    )
    receipt = plan.receipt()
    digest = sha256()
    encoder = backend if backend is not None else _codec
    books = settings(layout.profile)

    def emit(payload):
        need(stream.write(payload) == len(payload), "short write")
        digest.update(payload)

    emit(layout.header(plan.step))
    for key, parts in layout.runs(plan.step).items():
        dtype = layout.by[key][0]
        for run in parts:
            need(stream.tell() == run.offset, "incorrect run offset")
            for i in range(0, run.n, _CHUNK):
                count = min(_CHUNK, run.n - i)
                values = source.read(key, run.pos + i, count)
                need(
                    isinstance(values, np.ndarray)
                    and values.shape == (count,)
                    and values.dtype == np.dtype(DTYPES[dtype]),
                    f"{key}: bad source slice",
                )
                _finite(values, dtype)
                if not run.d:
                    emit(values.tobytes())
                    continue
                bits = values if dtype == "BF16" else bf16_bits(values)
                unit = TARIFF[run.d][0]
                if count % unit:
                    bits = np.pad(bits, (0, -count % unit))
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    payload = encoder.encode(bits.tobytes(), run.d, books)
                need(len(payload) == bits.size // unit * TARIFF[run.d][1], "bad packet length")
                if dtype == "F16":
                    check_fp16(_codec.decode(payload, run.d, books)[:count])
                emit(payload)
            need(stream.tell() == run.offset + run.size, "incorrect run length")
    need(stream.tell() == plan.actual_bytes, "archive length differs from plan")
    if hasattr(source, "check_stamps"):
        source.check_stamps()
    receipt["sha256"] = digest.hexdigest()
    return receipt


def write_file(source: TensorSource, plan, output, *, backend=None):
    """Exclusively create an archive. Remove our own partial output on errors."""
    path = Path(output)
    f = path.open("xb")
    try:
        with f:
            receipt = write_archive(source, plan, f, backend=backend)
            f.flush()
            os.fsync(f.fileno())
            need(os.fstat(f.fileno()).st_size == receipt["bytes"], "wrong on-disk length")
        return receipt
    except BaseException:
        path.unlink(missing_ok=True)
        raise
