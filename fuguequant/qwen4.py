"""Streaming QM41 tools for the Qwen4-35B-A3B text weights.

No model code, pickle, data collection or network calls. The separate original
vision towers are outside the QM41 text payload. See docs/QWEN4.md.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
from contextlib import ExitStack
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from . import Layout, Reader, _codec
from .archive import _CHUNK, bf16_bits
from .layout import RAW, TARIFF, need, settings

SOURCE = json.loads(files(__package__).joinpath("qwen4_sources.json").read_bytes())
LAST = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"
LOGICAL = (1249530, 128)
STORED = (1250028, 128)


def _role(key, shape):
    if ".mlp.experts." in key:
        return 64
    if ".ngram_embedding.shard_" in key:
        return 128
    if len(shape) != 2 or min(shape) <= 4:
        return 0
    if key.endswith(
        (
            ".mlp.gate.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".ple.key_proj.weight",
            ".ple.value_proj.weight",
            ".linear_attn.in_proj_a.weight",
            ".linear_attn.in_proj_b.weight",
        )
    ):
        return 16
    return 32


def _pin(layout):
    need(
        layout.profile == "qm41"
        and sha256(layout.header(layout.anchor)).hexdigest() == SOURCE["anchor_header_sha256"],
        "expected the Qwen4-35B-A3B text directory",
    )


def _hash(path):
    h = sha256()
    with path.open("rb") as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def _distinct(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, "duplicate key")
        result[k] = v
    return result


def _header(path):
    with path.open("rb") as f:
        size = f.read(8)
        need(len(size) == 8, "truncated shard")
        n = struct.unpack("<Q", size)[0]
        need(0 < n <= 64 << 20, "bad safetensors header length")
        raw = f.read(n)
        need(len(raw) == n, "truncated safetensors header")
    entries = json.loads(raw.decode("utf8"), object_pairs_hook=_distinct)
    entries.pop("__metadata__", None)
    length = path.stat().st_size
    data = {}
    for key, item in entries.items():
        a, b = item["data_offsets"]
        dt, shape = item["dtype"], item["shape"]
        need(dt in RAW and all(type(i) is int and i > 0 for i in shape), "unexpected tensor")
        need(
            type(a) is int
            and type(b) is int
            and 0 <= a < b <= length - n - 8
            and b - a == math.prod(shape) * RAW[dt],
            "invalid source span",
        )
        data[key] = (dt, tuple(shape), 8 + n + a, b - a)
    return data


class Source:
    """Pinned public shard inventory. Header-only planning, full SHA check before packing."""

    def __init__(self, root):
        root = Path(root)
        index = (root / "model.safetensors.index.json").read_bytes()
        need(sha256(index).hexdigest() == SOURCE["index_sha256"], "wrong source index")
        refs = json.loads(index)["weight_map"]
        self.stamps = {}
        self.entries = {}
        self.vision = {}
        specs = {}
        roles = {}
        found = set()
        for name in sorted(SOURCE["weights"]):
            path = root / name
            self.stamps[path] = _stamp(path)
            for k, (dt, shape, offset, length) in _header(path).items():
                need(k not in found and refs.get(k) == name, "incorrect tensor shard")
                found.add(k)
                if k.startswith("model.visual."):
                    self.vision[k] = (path, offset, length, dt, shape)
                    continue
                if k == LAST:
                    need(shape == STORED, "unexpected final phrase table")
                    shape = LOGICAL
                specs[k] = (dt, shape)
                roles[k] = _role(k, shape)
                self.entries[k] = (path, offset, math.prod(shape) * RAW[dt])
        need(found == set(refs) and len(self.vision) == 333, "unexpected source inventory")
        self.layout = Layout.from_specs(specs, roles=roles, profile="qm41")
        _pin(self.layout)

    def verify(self, vision_only=False):
        needed = {v[0] for v in self.vision.values()} if vision_only else set(self.stamps)
        for path in sorted(needed):
            need(_hash(path) == SOURCE["weights"][path.name], f"wrong source digest: {path.name}")
        self.check_stamps()

    def check_stamps(self):
        need(all(_stamp(p) == stamp for p, stamp in self.stamps.items()), "source files changed")


def _stamp(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns, st.st_ino


def _extent(handle, length):
    data = handle.read(length)
    need(len(data) == length, "short source read")
    return data


def _room(directory, amount):
    need(
        shutil.disk_usage(directory).free >= amount + (64 << 20),
        f"need room for {amount:,} output bytes and at least 64 MiB spare",
    )


def pack_source(src, target, *, cap=None, backend=None):
    """Stream the pinned source checkpoint into one new archive."""
    q = src.layout
    rec = q.receipt(cap)
    target = Path(target)
    need(not target.exists(), "output already exists")
    _room(target.parent, rec["bytes"])
    src.verify()
    books = settings("qm41")
    writer = backend or _codec
    digest = sha256()
    out = target.open("xb")
    try:
        with out, ExitStack() as stack:
            handles = {p: stack.enter_context(p.open("rb")) for p in src.stamps}

            def emit(blob):
                need(out.write(blob) == len(blob), "short archive write")
                digest.update(blob)

            emit(q.header(rec["step"]))
            for key, runs in q.runs(rec["step"]).items():
                path, offset, length = src.entries[key]
                f = handles[path]
                f.seek(offset)
                dt, _, _ = q.by[key]
                for run in runs:
                    need(out.tell() == run.offset, "archive offset mismatch")
                    if run.d:
                        need(run.n % TARIFF[run.d][0] == 0, "unaligned packet run")
                    for pos in range(0, run.n, _CHUNK):
                        n = min(_CHUNK, run.n - pos)
                        raw = _extent(f, n * RAW[dt])
                        emit(writer.encode(raw, run.d, books) if run.d else raw)
                need(f.tell() == offset + length, "source offset mismatch")
            need(out.tell() == rec["bytes"], "size mismatch")
            src.check_stamps()
        return dict(rec, sha256=digest.hexdigest())
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _native_chunks(reader, key):
    _dt, shape, d = reader.layout.by[key]
    for x in reader._chunks(key, 0, math.prod(shape)):
        yield (bf16_bits(x) if d else x).tobytes()


def _physical_shape(key, shape):
    if key == LAST:
        need(tuple(shape) == LOGICAL, "unexpected final phrase table")
        return STORED
    return shape


def _shards(entries, limit):
    group = []
    size = 0
    for k in sorted(entries):
        dt, shape = entries[k]
        n = math.prod(shape) * RAW[dt]
        if group and size + n > limit:
            yield group
            group = []
            size = 0
        size += n
        group.append((k, dt, shape, n))
    if group:
        yield group


def _save_shard(path, group, blocks):
    header = {"__metadata__": {"format": "pt"}}
    off = 0
    for k, dt, shape, n in group:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for key, _, _, size in group:
            start = f.tell()
            for block in blocks(key):
                need(f.write(block) == len(block), "short output write")
            need(f.tell() == start + size, "tensor reconstruction size mismatch")
    check = _header(path)
    need(list(check) == [row[0] for row in group], "shard key mismatch")
    for key, dt, shape, n in group:
        need(check[key][:2] == (dt, tuple(shape)) and check[key][3] == n, "bad restored shard")


def restore(reader, dest, *, keys=None, vision_source=None, limit=4_000_000_000):
    """Write new safetensors shards and an index. Never copy or run upstream code.

    The final table is padded with 498 unused zero rows for the original tensor
    shape. A partial extraction includes just the requested text tensors.
    """
    _pin(reader.layout)
    return _restore(reader, dest, keys=keys, vision_source=vision_source, limit=limit)


def _restore(reader, dest, *, keys=None, vision_source=None, limit=4_000_000_000):
    need(reader.layout.profile in ("qm41", "nano"), "expected a supported streaming layout")
    need(vision_source is None or reader.layout.profile == "qm41", "vision is already included")
    need(type(limit) is int and limit > 0, "invalid shard size")
    dest = Path(dest)
    need(not dest.exists(), "choose a new directory")
    entries = {}
    chosen = list(reader.keys()) if keys is None else list(keys)
    need(
        chosen and len(chosen) == len(set(chosen)) and set(chosen) <= reader.layout.by.keys(),
        "empty, duplicate or unknown tensor selection",
    )
    for key in chosen:
        dt, shape, _ = reader.layout.by[key]
        entries[key] = (dt, _physical_shape(key, shape))
    if vision_source is not None:
        need(keys is None, "cannot combine partial extraction with vision")
        vision_source.verify(vision_only=True)
        for key, (_, _, _, dt, shape) in vision_source.vision.items():
            entries[key] = (dt, shape)
    shards = list(_shards(entries, limit))
    total = sum(x[3] for g in shards for x in g)
    _room(dest.parent, total)
    dest.mkdir()

    def blocks(key):
        if key in reader.layout.by:
            yield from _native_chunks(reader, key)
            if key == LAST:
                yield bytes((STORED[0] - LOGICAL[0]) * 128 * 2)
        else:
            path, offset, length, _, _ = vision_source.vision[key]
            with path.open("rb") as f:
                f.seek(offset)
                while length:
                    b = _extent(f, min(length, 4 << 20))
                    length -= len(b)
                    yield b

    index = {}
    for i, group in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        _save_shard(dest / name, group, blocks)
        index.update((k, name) for k, *_ in group)
    if vision_source is not None:
        vision_source.check_stamps()
    record = {"metadata": {"total_size": total}, "weight_map": index}
    with (dest / "model.safetensors.index.json").open("x", encoding="utf8") as f:
        json.dump(record, f, sort_keys=True, indent=2)
    return {
        "tensors": len(entries),
        "shards": len(shards),
        "payload_bytes": total,
        "includes_vision": vision_source is not None
        or any(k.startswith("vision_encoder.") for k in entries),
        "partial": keys is not None,
    }


def main(argv=None):
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for cmd in ("plan", "pack", "verify", "restore"):
        p = sub.add_parser(cmd)
        p.add_argument(
            "input",
            type=Path,
            help="local original shard directory" if cmd in ("plan", "pack") else "QM41 file",
        )
        if cmd in ("pack", "restore"):
            p.add_argument("output", type=Path)
        if cmd in ("plan", "pack"):
            p.add_argument("--bytes", dest="cap", type=int)
        if cmd in ("verify", "restore"):
            p.add_argument("--sha256", help="trusted file digest")
        if cmd == "restore":
            g = p.add_mutually_exclusive_group()
            g.add_argument("--key", action="append", help="extract one tensor, repeatable")
            g.add_argument(
                "--vision-from", type=Path, help="original local source for optional visual tensors"
            )
        if cmd != "plan":
            p.add_argument("--library", type=Path, help="explicit, trusted local CPU library")
    a = root.parse_args(argv)
    try:
        backend = None
        if getattr(a, "library", None):
            from .native import Native

            backend = Native(a.library)
        if a.command in ("plan", "pack"):
            base = Source(a.input)
            if a.command == "plan":
                result = base.layout.receipt(a.cap)
            else:
                result = pack_source(base, a.output, cap=a.cap, backend=backend)
        else:
            with Reader(a.input, expected_sha256=a.sha256, backend=backend) as reader:
                _pin(reader.layout)
                if a.command == "verify":
                    result = reader.verify()
                else:
                    source = Source(a.vision_from) if a.vision_from else None
                    result = restore(reader, a.output, keys=a.key, vision_source=source)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ValueError, ArithmeticError, OSError, KeyError) as exc:
        print(f"fq-qwen4: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
