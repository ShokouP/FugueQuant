"""Lossless descriptor. No pickle, executable input or dependency on a source file."""

from __future__ import annotations

import json
import math
import struct
import zlib
from dataclasses import dataclass

import numpy as np

GROUP = 128
MAX_COUNT = 2_097_152
MAX_SIDE = 32 << 20
MAX_JSON = 1 << 20
MAX_ARCHIVE = 64 << 20
MAGIC = b"FQSCI1\0\0"
DTYPES = {"<f4", "<f8", "<c8", "<c16"}
AUX_TYPES = {
    "|u1",
    "|i1",
    "|b1",
    "<i2",
    "<i4",
    "<i8",
    "<u2",
    "<u4",
    "<u8",
    "<f4",
    "<f8",
}


@dataclass(frozen=True)
class Field:
    """One array. attrs are JSON data. aux contains exact typed axes or headers."""

    values: object
    attrs: dict | None = None
    aux: dict | None = None


def checked_shape(shape, limit=MAX_COUNT):
    if not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 10:
        raise ValueError("expected 1 to 10 axes")
    if (
        any(type(i) is not int or i < 1 or i > limit for i in shape)
        or math.prod(shape) > limit
    ):
        raise ValueError("shape outside science profile")
    return tuple(shape)


def _encode(d):
    return json.dumps(
        d, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf8")


def _strict(d):
    if type(d) is not dict or _decode(_encode(d)) != d:
        raise ValueError("attributes must round-trip as a JSON object")
    return d


def _bad(x):
    raise ValueError("invalid numeric constant")


def _unique(kvs):
    d = dict(kvs)
    if len(d) != len(kvs):
        raise ValueError("duplicate key")
    return d


def _decode(raw):
    return json.loads(
        raw.decode("utf8"), parse_constant=_bad, object_pairs_hook=_unique
    )


def sidecar(meta, pieces):
    """Encode a bounded typed buffer and a manifest as a single compressed side tensor."""
    records, buffers, size = [], [], 0
    _strict(meta["attrs"])
    if len(pieces) > 96:
        raise ValueError("too many auxiliary arrays")
    for key, arr in sorted(pieces.items()):
        if not isinstance(key, str) or not key or len(key) > 256:
            raise ValueError("invalid auxiliary name")
        a = np.asarray(arr)
        dtype = a.dtype.newbyteorder("<")
        if dtype.str not in AUX_TYPES or np.ma.isMaskedArray(arr):
            raise TypeError("aux must be non-masked fixed-size numeric arrays")
        checked_shape(a.shape, MAX_SIDE)
        size += a.nbytes
        if size > MAX_SIDE:
            raise ValueError("auxiliary arrays too large")
        records.append([key, dtype.str, list(a.shape)])
        buffers.append(a.astype(dtype, copy=False).tobytes(order="C"))
    document = _encode([meta, records])
    if len(document) > MAX_JSON:
        raise ValueError("JSON metadata too large")
    raw = struct.pack("<I", len(document)) + document + b"".join(buffers)
    if len(raw) > MAX_SIDE:
        raise ValueError("side data too large")
    return MAGIC + struct.pack("<I", len(raw)) + zlib.compress(raw, 6)


def parse_sidecar(blob):
    if len(blob) < 13 or not blob.startswith(MAGIC) or len(blob) > MAX_ARCHIVE:
        raise ValueError("invalid descriptor")
    (size,) = struct.unpack_from("<I", blob, 8)
    if not 4 <= size <= MAX_SIDE:
        raise ValueError("invalid descriptor size")
    inflater = zlib.decompressobj()
    raw = inflater.decompress(blob[12:], size + 1)
    if (
        not inflater.eof
        or inflater.unused_data
        or inflater.unconsumed_tail
        or len(raw) != size
    ):
        raise ValueError("invalid deflate payload or length")
    (n,) = struct.unpack_from("<I", raw)
    if n > MAX_JSON or n + 4 > size:
        raise ValueError("invalid manifest length")
    meta, records = _decode(raw[4 : 4 + n])
    if not isinstance(meta, dict) or not isinstance(records, list) or len(records) > 96:
        raise ValueError("invalid manifest")
    if set(meta) != {"shape", "kind", "dtype", "count", "attrs", "use_mask", "group"}:
        raise ValueError("unsupported manifest keys")
    _strict(meta["attrs"])
    if meta["dtype"] not in DTYPES or meta["kind"] not in ("dense", "csr"):
        raise ValueError("unsupported storage")
    if (
        type(meta["use_mask"]) is not bool
        or type(meta["group"]) is not int
        or meta["group"] != GROUP
    ):
        raise ValueError("invalid manifest settings")
    checked_shape(meta["shape"], MAX_COUNT**2 if meta["kind"] == "csr" else MAX_COUNT)
    if type(meta["count"]) is not int or not 1 <= meta["count"] <= MAX_COUNT:
        raise ValueError("invalid sample size")
    if meta["kind"] == "dense" and math.prod(meta["shape"]) != meta["count"]:
        raise ValueError("shape differs from length")
    if meta["kind"] == "csr" and (
        len(meta["shape"]) != 2 or max(meta["shape"]) > MAX_COUNT or meta["use_mask"]
    ):
        raise ValueError("invalid sparse dimensions")
    offset = 4 + n
    arrays = {}
    for name, dtype, dims in records:
        if (
            not isinstance(name, str)
            or not name
            or len(name) > 256
            or name in arrays
            or dtype not in AUX_TYPES
        ):
            raise ValueError("invalid auxiliary definition")
        shape = checked_shape(dims, MAX_SIDE)
        count = math.prod(shape)
        stop = offset + count * np.dtype(dtype).itemsize
        if stop > len(raw):
            raise ValueError("truncated auxiliary buffer")
        arrays[name] = (
            np.frombuffer(raw, dtype, count=count, offset=offset).reshape(shape).copy()
        )
        offset = stop
    if offset != size:
        raise ValueError("trailing descriptor bytes")
    return meta, arrays


def extract(arrays, key, dtype, shape):
    if key not in arrays:
        raise ValueError("missing " + key)
    a = arrays.pop(key)
    if a.dtype.str != dtype or a.shape != shape:
        raise ValueError("unexpected dtype or shape for " + key)
    return a


def unbits(arrays, name, count):
    mask = extract(arrays, name, "|u1", ((count + 7) // 8,))
    flags = np.unpackbits(mask, bitorder="little")
    if np.any(flags[count:]):
        raise ValueError("noncanonical bit padding")
    return flags[:count].astype(bool)
