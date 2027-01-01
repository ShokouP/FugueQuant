"""Opt-in private GGUF wire types for the pinned, patched CPU backend only."""

from __future__ import annotations

import math
import struct
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

from . import _codec
from .archive import _CHUNK, Reader, _finite
from .gguf import GgufSource, _mapping, atomic_output, build_header
from .io import _digest
from .io import open as open_fq
from .layout import TARIFF, need

TYPE_IDS = {16: 144, 32: 145, 64: 146, 128: 147}
FORMAT = b"fq-packet-v1"


def _select(reader, template, inverse, fallback):
    tensors, native, expanded = {}, {}, []
    for name, (kind, shape, _, size) in template.records.items():
        key = inverse[name]
        runs = reader.runs[key]
        d = runs[0].d
        if d:
            unit, cost, _ = TARIFF[d]
            usable = (
                len(shape) >= 2
                and shape[-1] % unit == 0
                and all(r.d == d and r.n % unit == 0 for r in runs)
            )
            if usable:
                size = math.prod(shape) // unit * cost
                need(size == sum(r.size for r in runs), "packet extent mismatch")
                native[name] = d
                kind = TYPE_IDS[d]
            else:
                need(fallback == "float", f"{key}: mixed tiers, vector or unaligned GGUF rows")
                expanded.append(name)
        tensors[name] = (kind, shape, size)
    need(native, "no packet-compatible tensor; use the standard GGUF exporter")
    return tensors, native, expanded


def export(
    source,
    template,
    output,
    *,
    names=None,
    expected_sha256=None,
    fallback="error",
    **reader_options,
):
    """Reframe homogeneous FQ packets for a private GGML ABI-1 backend.

    A verified matching floating GGUF supplies architecture metadata and the
    tensor directory. No model-specific key remapping or transposition is
    inferred. Only fallback='float' may expand an ineligible coded tensor.
    """
    need(fallback in ("error", "float"), "expected error or float fallback")
    dest = Path(output)
    need(dest.suffix.lower() == ".gguf", "expected a .gguf output path")
    existing = isinstance(source, Reader)
    if existing:
        need(not reader_options, "set options when opening the FQ reader")
        if expected_sha256 is not None:
            need(source.sha256() == _digest(expected_sha256), "SHA-256 mismatch")
    ctx = (
        nullcontext(source)
        if existing
        else open_fq(source, expected_sha256=expected_sha256, **reader_options)
    )
    with GgufSource(template) as original, ctx as reader:
        inverse = _mapping(reader, original, names)
        tensors, native, expanded = _select(reader, original, inverse, fallback)
        meta = original.metadata.copy()
        need(not any(k.startswith("fuguequant.") for k in meta), "reserved FQ metadata")
        meta.pop("general.file_type", None)
        meta.pop("general.quantization_version", None)
        meta["fuguequant.abi"] = (4, struct.pack("<I", 1))
        meta["fuguequant.format"] = (8, struct.pack("<Q", len(FORMAT)) + FORMAT)
        header, offsets, total = build_header(meta, tensors)
        digest = sha256()
        with atomic_output(dest) as f:

            def emit(block):
                need(f.write(block) == len(block), "short private GGUF write")
                digest.update(block)

            emit(header)
            for name, (_, shape, size) in tensors.items():
                key = inverse[name]
                need(f.tell() == offsets[name], "wrong private tensor start")
                if name in native:
                    d = native[name]
                    chunk = TARIFF[d][1] * 256
                    for r in reader.runs[key]:
                        for cursor in range(0, r.size, chunk):
                            data = reader._read(r.offset + cursor, min(chunk, r.size - cursor))
                            _codec.validate(data, d, reader._books[str(d)])
                            emit(data)
                else:
                    n = math.prod(shape)
                    for cursor in range(0, n, _CHUNK):
                        a = reader.read(key, cursor, min(n - cursor, _CHUNK), native=True)
                        _finite(a, original.specs[name][0])
                        emit(memoryview(a).cast("B"))
                need(f.tell() == offsets[name] + size, "wrong private tensor length")
                emit(bytes(-size % original.alignment))
            need(f.tell() == total, "incorrect private GGUF length")
            original.check_stamps()
    payload = sum(t[2] for t in tensors.values())
    return {
        "output": str(dest),
        "sha256": digest.hexdigest(),
        "bytes": total,
        "tensors": len(tensors),
        "header_bytes": len(header),
        "payload_bytes": payload,
        "padding_bytes": total - len(header) - payload,
        "native_bytes": sum(tensors[k][2] for k in native),
        "native_tiers": native,
        "float_fallbacks": expanded,
        "private_format": FORMAT.decode("ascii"),
        "abi": 1,
    }
