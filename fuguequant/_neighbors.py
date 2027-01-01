"""Canonical short words and local readback in the array's own coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np

from . import _codec
from .layout import TARIFF, need, settings

_BOOKS = settings("qm41")


def _index(i, length):
    need(not isinstance(i, (bool, np.bool_)), "expected an integer index")
    try:
        k = index(i)
    except TypeError as err:
        raise ValueError("expected an integer index") from err
    need(0 <= k < length, "index out of range")
    return k


def _bytes(data):
    try:
        view = memoryview(data)
    except TypeError as err:
        raise ValueError("expected a byte buffer") from err
    need(view.itemsize == 1 and view.c_contiguous, "expected contiguous bytes")
    return data if isinstance(data, bytes) else view.tobytes()


def _short(d):
    need(type(d) is int and d in (16, 32), "expected d=16 or d=32")
    return _BOOKS[str(d)]


def lift_neighbors(words, d):
    """Return (n, 1+2*d, 16) bytes. Row zero is the source, then -1,+1 per coordinate.

    Supply a buffer of n little-endian 128-bit words without gains. Integer
    operations keep all bits of the signed continuants and the modulus.
    """
    info = _short(d)
    raw = _bytes(words)
    need(0 < len(raw) <= 4096 * 16 and len(raw) % 16 == 0, "expected 1..4096 whole words")
    q, _, _, coeff = _codec.coefficients(tuple(info["a"]))
    need(int(info["q"]) == q, "codebook modulus")
    steps = [0] + [step for r in coeff for step in (-r, r)]
    out = bytearray()
    for pos in range(0, len(raw), 16):
        h = int.from_bytes(raw[pos : pos + 16], "little")
        need(h < q, "short code outside modulus")
        for step in steps:
            out.extend(((h + step) % q).to_bytes(16, "little"))
    return np.frombuffer(bytes(out), "u1").reshape(-1, len(steps), 16)


def decode_packets(payload, d, *, unit_gain=False):
    """Decode whole packets to FP32 rows, optionally replacing each gain by 1.

    Unit-gain readback runs the original decoder even for a stored zero.
    These rows include the logical tail padding, if any.
    """
    need(type(d) is int and d in TARIFF, "invalid packet dimension")
    need(type(unit_gain) is bool, "unit_gain must be boolean")
    raw = _bytes(payload)
    span, width, _ = TARIFF[d]
    need(len(raw) > 0 and len(raw) % width == 0, "expected whole packets")
    if unit_gain:
        _codec.validate(raw, d, _BOOKS[str(d)])
        a = np.frombuffer(raw, "u1").reshape(-1, width).copy()
        a[:, -2:] = (0, 60)  # 1.0, little-endian binary16
        raw = a.tobytes()
    return _codec.decode(raw, d, _BOOKS).reshape(-1, span)


@dataclass(frozen=True, slots=True, eq=False)
class Move:
    """One word's candidates, including the incumbent, in a common 32-lane window.

    codes[k] holds the 16 bytes, values[k] the exact FP32 decoder result
    promoted to FP64. delta[k] is values[k] - values[0]. Only this interval
    of the original decoded array can change.
    """

    packet: int
    word: int
    d: int
    start: int
    gain: float
    codes: np.ndarray
    values: np.ndarray
    delta: np.ndarray

    @property
    def positions(self):
        return slice(self.start, self.start + self.values.shape[1])

    def code(self, k):
        return self.codes[_index(k, len(self.codes))].tobytes()


def _moves(raw_words, d, gains, packets, words, starts, counts):
    """Vectorize over words and trials. A d16 step also needs its Walsh partner."""
    per_block = 32 // d
    lane = words % per_block
    block = (words // per_block) * per_block
    base = raw_words[np.arange(len(words))[:, None], block[:, None] + np.arange(per_block)]
    choices = lift_neighbors(base[np.arange(len(words)), lane], d)
    k = choices.shape[1]
    expanded = np.repeat(base[:, None, :, :], k, axis=1)
    expanded[np.arange(len(words)), :, lane, :] = choices
    z = _codec.lookup_lift(expanded.reshape(-1, 16), _BOOKS[str(d)]).reshape(-1, k, 32)
    # Apply the gain before Walsh, as in _codec.decode. Moving the gain
    # outside the transform would be mathematically but not bitwise equivalent.
    y = _codec.signed(_codec.walsh(z * gains[:, None, None]) * _codec.INV)
    need(np.isfinite(y).all(), "nonfinite neighborhood")
    y = y.astype(np.float64)
    diff = y - y[:, :1]
    y.flags.writeable = diff.flags.writeable = False
    return tuple(
        Move(int(p), int(word), d, int(start), float(g), choices[i], y[i, :, :n], diff[i, :, :n])
        for i, (p, word, start, g, n) in enumerate(
            zip(packets, words, starts, gains, counts, strict=True)
        )
    )


def neighbor_batches(payload, d, *, unit_gain=False, batch_words=16, visible=None):
    """Yield tuples of at most batch_words Move objects, in packet/word order.

    Indices and starts are zero-based in this contiguous packet buffer.
    visible, when given, removes padding from only the final packet.
    Includes both d16 words when even one position of the 32-lane block is visible.
    No candidate can depend on another packet in this function. After accepting
    a move, refresh the moves of that block or use refine.sweep.
    """
    info = _short(d)
    need(type(unit_gain) is bool, "unit_gain must be boolean")
    need(type(batch_words) is int and 1 <= batch_words <= 256, "expected batch_words in 1..256")
    data = _bytes(payload)
    span, width, _ = TARIFF[d]
    need(0 < len(data) and len(data) % width == 0, "expected whole packets")
    raw, gains = _codec.validate(data, d, info)
    gains = gains.ravel()
    if unit_gain:
        gains.fill(1)
    total = len(gains) * span
    if visible is None:
        visible = total
    need(type(visible) is int and total - span < visible <= total, "invalid visible length")
    raw = raw.reshape(len(gains), -1, 16)
    per_packet = span // d
    end = ((visible + 31) // 32) * (32 // d)
    for first in range(0, end, batch_words):
        ids = np.arange(first, min(end, first + batch_words))
        p, words = np.divmod(ids, per_packet)
        starts = ids * d // 32 * 32
        yield _moves(raw[p], d, gains[p], p, words, starts, np.minimum(32, visible - starts))


def _move(packet, packet_id, payload, word, *, unit_gain=False):
    d = packet.d
    _short(d)
    need(type(unit_gain) is bool, "unit_gain must be boolean")
    word = _index(word, ((packet.count + 31) // 32) * (32 // d))
    start = (word * d // 32) * 32
    raw = np.frombuffer(payload, "u1", count=len(payload) - 2).reshape(1, -1, 16)
    gains = np.frombuffer(payload, "<f2", count=1, offset=len(payload) - 2).astype("f4")
    if unit_gain:
        gains.fill(1)
    return _moves(
        raw,
        d,
        gains,
        [packet_id],
        np.array([word]),
        [packet.pos + start],
        [min(32, packet.count - start)],
    )[0]


def _selection_batches(packets, batch_words, unit_gain):
    need(type(unit_gain) is bool, "unit_gain must be boolean")
    need(type(batch_words) is int and 1 <= batch_words <= 256, "expected batch_words in 1..256")

    def materialize(chunk, d):
        packet_ids, words = np.array(chunk, dtype=np.intp).T
        selected = [packets[i] for i in packet_ids]
        raw = np.stack([np.frombuffer(p.data, "u1", count=len(p.data) - 2) for p in selected])
        gains = np.array([1.0 if unit_gain else p.gain for p in selected], dtype="f4")
        local = (words * d // 32) * 32
        starts = local + np.array([p.pos for p in selected])
        counts = np.minimum(32, np.array([p.count for p in selected]) - local)
        return _moves(raw.reshape(len(words), -1, 16), d, gains, packet_ids, words, starts, counts)

    chunk = []
    d = None
    for i, p in enumerate(packets):
        if p.d >= 64:
            continue
        if chunk and d != p.d:
            yield materialize(chunk, d)
            chunk.clear()
        d = p.d
        for j in range(p.words):
            chunk.append((i, j))
            if len(chunk) == batch_words:
                yield materialize(chunk, d)
                chunk.clear()
    if chunk:
        yield materialize(chunk, d)
