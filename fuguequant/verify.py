"""Cross-check charges independently of Layout.price, and verify payloads."""

from __future__ import annotations

import math
from hashlib import sha256

import numpy as np

from . import _codec
from .archive import _CHUNK, DTYPES, _finite
from .core import check_fp16
from .io import _digest
from .io import open as open_archive
from .layout import need

# Wire-format constants from docs/FORMAT.md, not derived from the planner.
# Each vector word costs 16 bytes, and each packet has a 2-byte gain.
_PACKETS = {16: (256, 16), 32: (256, 8), 64: (1024, 16), 128: (128, 1)}


def _audit(reader, *, decode=False, expected_sha256=None):
    header = reader.layout.header(reader.step)
    digest = sha256(header)
    offset = fields = len(header)
    ledger = {"header": offset, "raw": 0, "code": 0, "scales": 0}
    packets = 0
    for key, (dt, shape, role) in reader.layout.by.items():
        position = 0
        for part in reader.runs[key]:
            need(
                part.n > 0 and part.offset == offset and position == part.pos,
                f"{key}: overlapping or missing run",
            )
            need(bool(part.d) == bool(role), f"{key}: inconsistent coding policy")
            if part.d:
                unit, words = _PACKETS[part.d]
                width = 16 * words + 2
            else:
                unit, words, width = 1, 0, np.dtype(DTYPES[dt]).itemsize
            count = (part.n + unit - 1) // unit
            size = count * width
            need((size, count * (words + 1)) == (part.size, part.fields), f"{key}: wrong charge")
            if part.d:
                packets += count
                ledger["code"] += 16 * words * count
                ledger["scales"] += 2 * count
            else:
                ledger["raw"] += size
            if decode:
                stride = _CHUNK // unit
                for i in range(0, count, stride):
                    take = min(stride, count - i)
                    data = reader._read(offset + i * width, take * width)
                    digest.update(data)
                    if part.d:
                        x = _codec.decode(data, part.d, reader._books)
                        need(
                            x.size == unit * take and np.isfinite(x).all(),
                            f"{key}: invalid packet reconstruction",
                        )
                        if dt == "F16":
                            check_fp16(x[: part.n - i * unit])
                    else:
                        _finite(np.frombuffer(data, DTYPES[dt]), dt)
            offset += size
            fields += count * (words + 1)
            position += part.n
        need(position == math.prod(shape), f"{key}: incorrect number of positions")
    data = reader.plan.receipt()
    need(
        sum(ledger.values()) == offset == reader.size == data["bytes"]
        and data["split"] == ledger
        and data["fields"] == fields,
        "byte or field ledger mismatch",
    )
    data.update(ledger_checked=True, packets=packets, verified=decode)
    if decode:
        data["sha256"] = digest.hexdigest()
        if expected_sha256 is not None:
            need(data["sha256"] == expected_sha256, "SHA-256 mismatch")
    if reader.commit:
        data["commit"] = reader.commit
    if reader.http:
        data["http"] = reader.http
    return data


def inspect(source, *, verbose=False, **kwargs):
    """Check file layout and the byte ledger. No packet decoding."""
    with open_archive(source, **kwargs) as reader:
        data = _audit(reader)
        if verbose:
            data["arrays"] = {
                k: {
                    "dtype": dt,
                    "shape": shape,
                    "role": role,
                    "runs": [run._asdict() for run in reader.runs[k]],
                }
                for k, (dt, shape, role) in reader.layout.by.items()
            }
        return data


def verify(source, *, expected_sha256=None, **kwargs):
    """Decode every packet on CPU and hash in one pass. Optionally compare a trusted digest."""
    expected = None if expected_sha256 is None else _digest(expected_sha256)
    with open_archive(source, **kwargs) as reader:
        return _audit(reader, decode=True, expected_sha256=expected)
