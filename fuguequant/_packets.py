"""Immutable selections over a verified FQ file. All edits go to a fresh destination."""

from __future__ import annotations

import os
import struct
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ._neighbors import _index, _move, _selection_batches, decode_packets
from .archive import Reader
from .layout import TARIFF, need

_CHUNK = 1024 * 1024
_KEY = object()


def _real(x, name):
    a = np.asarray(x)
    need(a.dtype.kind in "fiu", f"{name}: expected a real array")
    arr = a.astype(np.float64, copy=False)
    need(np.isfinite(arr).all(), f"{name}: expected finite values")
    return arr


def _frozen(x):
    a = np.ascontiguousarray(x)
    return np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Packet:
    """start counts positions in one tensor, pos in the selected vector, offset in file bytes."""

    key: str
    index: int
    shape: tuple
    dtype: str
    d: int
    start: int
    count: int
    pos: int
    offset: int
    original: bytes = field(repr=False)
    data: bytes = field(repr=False)

    @property
    def gain(self):
        return struct.unpack_from("<e", self.data, len(self.data) - 2)[0]

    @property
    def gain_offset(self):
        return self.offset + len(self.data) - 2

    @property
    def positions(self):
        return slice(self.pos, self.pos + self.count)

    @property
    def tensor_positions(self):
        return slice(self.start, self.start + self.count)

    @property
    def words(self):
        """Number of words affecting at least one visible position, including a d16 partner."""
        return (
            (self.count + 31) // 32 * (32 // self.d)
            if self.d < 64
            else (self.count + self.d - 1) // self.d
        )


def _locate(reader, key, ids, pos, limit):
    need(isinstance(key, str) and key in reader.layout.by, "unknown tensor")
    dtype, shape, role = reader.layout.by[key]
    need(role != 0, f"{key}: raw tensors have no gain")
    runs = reader.runs[key]
    boundaries = [0]
    for r in runs:
        width = TARIFF[r.d][1]
        need(r.size % width == 0, "invalid packet run")
        boundaries.append(boundaries[-1] + r.size // width)
    selected = range(boundaries[-1]) if ids is None else ids
    need(
        not isinstance(selected, (set, frozenset, Mapping, str, bytes)),
        "use ordered packet indices",
    )
    try:
        selected = iter(selected)
    except TypeError as exc:
        raise ValueError("use ordered packet indices or None") from exc
    seen = set()
    for i in selected:
        i = _index(i, boundaries[-1])
        need(i not in seen, "repeated packet")
        seen.add(i)
        run_id = bisect_right(boundaries, i) - 1
        r = runs[run_id]
        j = i - boundaries[run_id]
        span, width, _ = TARIFF[r.d]
        start = r.pos + j * span
        n = min(span, r.n - j * span)
        need(0 < n and pos + n <= limit, "selected position limit exceeded")
        offset = r.offset + j * width
        data = reader._read(offset, width)
        yield Packet(key, i, shape, dtype, r.d, start, n, pos, offset, data, data)
        pos += n
    need(seen, f"{key}: empty selection")


class Selection:
    """A persistent proposal tied to the exact source digest, with no in-place write API."""

    __slots__ = ("_digest", "_header", "_packets", "_size", "_src")

    def __init__(self, source, digest, header, size, packets, *, _key=None):
        if _key is not _KEY:
            raise TypeError("use refine.select")
        self._src = source
        self._digest = digest
        self._header = header
        self._size = size
        self._packets = tuple(packets)

    @property
    def packets(self):
        return self._packets

    @property
    def source_sha256(self):
        return self._digest

    @property
    def size(self):
        return self._size

    @property
    def count(self):
        return self.packets[-1].pos + self.packets[-1].count

    @property
    def gains(self):
        return np.array([p.gain for p in self.packets], dtype=np.float64)

    def decode(self, *, unit_gain=False):
        """Return selected visible positions in order, promoted from the standard FP32 decode."""
        need(type(unit_gain) is bool, "unit_gain must be boolean")
        out = np.empty(self.count, "f8")
        buckets = {}
        for p in self.packets:
            buckets.setdefault(p.d, []).append(p)
        for d, same in buckets.items():
            for first in range(0, len(same), 128):
                batch = same[first : first + 128]
                x = decode_packets(b"".join(p.data for p in batch), d, unit_gain=unit_gain)
                for p, row in zip(batch, x, strict=True):
                    visible = row[: p.count]
                    if p.dtype == "F16" and not unit_gain:
                        with np.errstate(over="ignore"):
                            need(np.isfinite(visible.astype("<f2")).all(), "F16 readback overflow")
                    out[p.positions] = visible
        return out

    def take(self, arrays):
        """Gather in selection order from a mapping of full-shaped real tensors.

        Values are physical numbers. Expand uint16 BF16 with bf16_float before
        calling. Integer arrays are treated as numerical values, never bitcast.
        """
        need(isinstance(arrays, Mapping), "expected named arrays")
        out = np.empty(self.count, "f8")
        flat = {}
        for p in self.packets:
            if p.key not in flat:
                a = np.asarray(arrays[p.key])
                need(
                    a.shape == p.shape and a.dtype.kind in "fiu", f"{p.key}: shape or type mismatch"
                )
                flat[p.key] = a.reshape(-1)
            out[p.positions] = flat[p.key][p.tensor_positions]
        need(np.isfinite(out).all(), "nonfinite selected value")
        return out

    def scatter(self, arrays, values=None):
        """Make independent FP64 copies of the affected arrays and insert the selected values."""
        need(isinstance(arrays, Mapping), "expected named arrays")
        y = self.decode() if values is None else _real(values, "values")
        need(y.shape == (self.count,), "invalid selected vector")
        out = {}
        for p in self.packets:
            if p.key not in out:
                a = _real(arrays[p.key], p.key)
                need(a.shape == p.shape, f"{p.key}: shape mismatch")
                out[p.key] = a.copy(order="C")
            out[p.key].reshape(-1)[p.tensor_positions] = y[p.positions]
        return out

    def neighbors(self, packet, word, *, unit_gain=False):
        """Query a word using a packet number in this selection, not its original tensor."""
        i = _index(packet, len(self.packets))
        p = self.packets[i]
        return _move(p, i, p.data, word, unit_gain=unit_gain)

    def neighbor_batches(self, *, batch_words=16, unit_gain=False):
        """Batch this view's short words in selection order. Long words are skipped.

        Every batch has one value of d. Moves index this view's flattened
        vector. All deltas in one call refer to the same unmodified view.
        """
        return _selection_batches(self.packets, batch_words, unit_gain)

    def _updated(self, payloads):
        updated = []
        for p, raw in zip(self.packets, payloads, strict=True):
            need(type(raw) is bytes and len(raw) == len(p.data), "packet size changed")
            need(p.d < 64 or p.data[:-2] == raw[:-2], "long codeword changed")
            updated.append(p if raw == p.data else replace(p, data=raw))
        return Selection(self._src, self._digest, self._header, self.size, updated, _key=_KEY)

    def with_gains(self, gains):
        """Propose literal per-packet gains. No objective is implied by this setter."""
        g = _real(gains, "gains")
        need(
            g.shape == (len(self.packets),) and np.all((g >= 0) & (g <= 65504)),
            "invalid gain proposal",
        )
        fp = g.astype("<f2").tobytes()
        proposal = self._updated(
            p.data[:-2] + fp[2 * i : 2 * i + 2] for i, p in enumerate(self.packets)
        )
        proposal.decode()
        return proposal

    def _emit(self, stream, gains_only):
        need(type(gains_only) is bool, "gains_only must be boolean")
        by_offset = sorted(self.packets, key=lambda p: p.offset)
        before, after = sha256(), sha256()
        changes = []
        nchanged = 0
        with BytesIO(self._src) if isinstance(self._src, bytes) else self._src.open("rb") as f:

            def emit(x):
                after.update(x)
                if stream is not None:
                    need(stream.write(x) == len(x), "incomplete output")

            def copy_to(offset):
                left = offset - f.tell()
                need(left >= 0, "overlapping packet offsets")
                while left:
                    b = f.read(min(left, _CHUNK))
                    need(b, "truncated input")
                    before.update(b)
                    emit(b)
                    left -= len(b)

            for p in by_offset:
                need(p.offset >= self._header, "attempt to touch header")
                copy_to(p.offset)
                original = f.read(len(p.original))
                need(
                    original == p.original and len(p.data) == len(original), "source packet changed"
                )
                before.update(original)
                if original != p.data:
                    word_changes = [
                        j // 16
                        for j in range(0, len(original) - 2, 16)
                        if original[j : j + 16] != p.data[j : j + 16]
                    ]
                    need(
                        not word_changes or (not gains_only and p.d < 64), "codeword outside policy"
                    )
                    need(
                        not word_changes or word_changes[-1] < p.words,
                        "unused padding word changed",
                    )
                    changes.append(
                        {
                            "key": p.key,
                            "index": p.index,
                            "d": p.d,
                            "offset": p.offset,
                            "gain_offset": p.gain_offset,
                            "words": word_changes,
                            "gain": original[-2:] != p.data[-2:],
                        }
                    )
                    nchanged += sum(a != b for a, b in zip(original, p.data, strict=True))
                emit(p.data)
            copy_to(self.size)
            need(
                not f.read(1) and before.hexdigest() == self.source_sha256, "source archive changed"
            )
        return {
            "bytes": self.size,
            "header_bytes": self._header,
            "source_sha256": self.source_sha256,
            "sha256": after.hexdigest(),
            "selected_packets": len(self.packets),
            "changed_packets": len(changes),
            "changed_bytes": nchanged,
            "changes": changes,
        }

    def receipt(self, *, gains_only=False):
        """Verify unchanged input and return an audit relative to the original, not the last round."""
        return self._emit(None, gains_only)

    def dumps(self, *, gains_only=False):
        """Materialize the complete modified archive in memory."""
        sink = BytesIO()
        self._emit(sink, gains_only)
        return sink.getvalue()

    def write(self, path, *, gains_only=False):
        """Write a new file in bounded chunks. Never overwrite an existing path."""
        target = Path(path)
        stream = target.open("xb")
        try:
            with stream:
                report = self._emit(stream, gains_only)
                stream.flush()
                os.fsync(stream.fileno())
            with Reader(target, expected_sha256=report["sha256"]) as check:
                need(
                    check.size == self.size and check.layout.header_length == self._header,
                    "output size or directory mismatch",
                )
            return report
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def select(source, packets, *, expected_sha256=None, max_positions=8_388_608):
    """Select physical packets by tensor and zero-based index; None selects all in a tensor.

    Selection order follows the mapping, then each ordered list of indices.
    Validate the source before use. File-backed selections retain only selected
    packets and check the source again on output.
    """
    need(isinstance(packets, Mapping) and packets, "expected a nonempty selection")
    need(type(max_positions) is int and max_positions > 0, "invalid selected position limit")
    if isinstance(source, (bytearray, memoryview)):
        source = bytes(source)
    if not isinstance(source, bytes):
        source = Path(source).resolve(strict=True)
    pos = 0
    chosen = []
    with Reader(source) as r:
        if expected_sha256 is not None:
            need(
                isinstance(expected_sha256, str) and r.sha256() == expected_sha256.lower(),
                "SHA-256 mismatch",
            )
        for key, ids in packets.items():
            for p in _locate(r, key, ids, pos, max_positions):
                chosen.append(p)
                pos += p.count
        verified = r.verify()
        if expected_sha256 is not None:
            need(verified["sha256"] == expected_sha256.lower(), "source changed on selection")
        view = Selection(
            source, verified["sha256"], r.layout.header_length, r.size, chosen, _key=_KEY
        )
    view.decode()
    return view


def verify_changes(
    before,
    after,
    packets,
    *,
    policy="gains",
    expected_sha256=None,
    expected_output_sha256=None,
    max_positions=8_388_608,
):
    """Audit an external edit by comparing every file byte against an allowlist.

    Default: only the two FP16 gain bytes of selected packets may differ.
    'words' allows only visible short words and 'both' allows both. The
    check establishes location and format validity, not a search history
    or a scientific claim. It requires no targets or user code.
    """
    need(policy in ("gains", "words", "both"), "invalid change policy")
    original = select(before, packets, expected_sha256=expected_sha256, max_positions=max_positions)
    with Reader(after, expected_sha256=expected_output_sha256) as reader:
        need(reader.size == original.size, "archive size changed")
        candidate = original._updated(reader._read(p.offset, len(p.data)) for p in original.packets)
        if policy == "words":
            need(all(p.original[-2:] == p.data[-2:] for p in candidate.packets), "gain changed")
        candidate.decode()

        class Compare:
            pos = 0

            def write(self, data):
                need(reader._read(self.pos, len(data)) == data, "bytes outside selection changed")
                self.pos += len(data)
                return len(data)

        sink = Compare()
        result = candidate._emit(sink, gains_only=policy == "gains")
        need(sink.pos == reader.size, "incomplete comparison")
        if expected_output_sha256 is not None:
            need(
                result["sha256"] == expected_output_sha256.lower(), "output changed on verification"
            )
        return result
