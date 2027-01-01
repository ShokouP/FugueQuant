"""FugueQuant packet transforms for little-endian BF16 input, implemented in NumPy."""

import math
from functools import lru_cache

import numpy as np

from .layout import TARIFF, need

F = np.float32
INV = F(1 / math.sqrt(32))
SIGN = np.array([1 - 2 * ((0x3A7DF192 >> j) & 1) for j in range(32)], dtype="f4")


class ScaleError(ValueError):
    """A proposed scale cannot be represented by a finite packet."""


def walsh(x):
    z = x.copy(order="C")
    for k in (1, 2, 4, 8, 16):
        a = z.reshape(-1, 2, k)
        u = a[:, 0].copy()
        a[:, 0] += a[:, 1]
        a[:, 1] = u - a[:, 1]
    return z


def signed(x):
    return (x.reshape(-1, 32) * SIGN).reshape(x.shape)


def total(x):
    return np.cumsum(x, axis=-1, dtype=F)[..., -1]


def fma(x, y, s):
    # Higher precision intermediate to mimic fused float32 operations on the checked inputs.
    # This is a numerical reference, not a universal proof of correctly rounded FMA.
    return (np.asarray(x, "<f8") * y + s).astype(F)


def dot(x, y):
    s = F(0)
    for i in range(x.shape[1]):
        s = fma(x[:, i], y[:, i], s)
    return s


def amplitude(xz, zz, norm, span, preserve):
    den = np.maximum(F(1e-18), zz)
    w = F(preserve)
    gain = (F(1) - w) * np.maximum(F(0), xz) / den + w * np.sqrt(F(span) / den)
    g = np.where(zz < F(1e-18), 0, norm * gain).astype("<f2").astype(F)
    return g, g * fma(g, zz, -F(2) * norm * xz)


def fields(words, gains):
    if not np.isfinite(gains).all():
        raise ScaleError("invalid gain")
    return np.concatenate(
        [words.reshape(len(gains), -1), gains.astype("<f2").view("u1").reshape(-1, 2)], axis=1
    ).tobytes()


def continuants(a):
    ds = [1]
    prev = 0
    for h in a:
        ds.append(int(h) * ds[-1] + prev)
        prev = ds[-2]
    return ds


@lru_cache(None)
def coefficients(a):
    left = continuants(a)
    right = continuants(a[::-1])[::-1]
    q = left[-1]
    b = np.array([left[i] / left[i + 1] for i in range(len(a))], "f4")
    diag = np.array([left[i] * right[i + 1] / q for i in range(len(a))], "f4")
    r = [(-1) ** i * right[i + 1] for i in range(len(a))]
    return q, b, diag, r


def solve(n, b):
    z = np.empty_like(n)
    v = F(0)
    for t, g in enumerate(b):
        v = z[:, t] = (n[:, t] + v) * g
    for t in range(len(b) - 2, -1, -1):
        z[:, t] = fma(-b[t], z[:, t + 1], z[:, t])
    return z


def lift(h, norm, info):
    a = tuple(info["a"])
    q, b, diag, r = coefficients(a)
    need(int(info["q"]) == q, "continuant")
    alpha, beta, preserve = map(F, info["chart"])
    target = h.reshape(-1, len(a))
    best_cost = np.full(len(h), F(1.0e20))
    best = np.zeros_like(target)
    gain = np.zeros_like(norm)
    for mu in (F(1), F(1) - F(0.072), F(1) + F(0.072), F(1) - F(0.144)):
        step = alpha * mu
        w = target * (F(1) / step)
        y = np.clip(w, F(-0.46), F(0.46))
        for _ in range(4):
            z = beta * y * y
            y = fma(F(2) * y, z, w) / fma(F(3), z, F(1))
        bound = fma(-F(0.38), diag, F(0.499))
        x = np.clip(y, -bound, bound)
        v = x * np.asarray(a, "f4")
        v[:, :-1] += x[:, 1:]
        v[:, 1:] -= x[:, :-1]
        n = np.rint(v)
        local = np.full(len(n), F(1.0e25))
        chosen = np.zeros_like(n)
        ax = np.zeros_like(local)
        az = np.zeros_like(local)
        for it in range(3):
            z = solve(n, b)
            v = z - np.rint(z)
            p = fma(beta * v * v, v, v)
            xp = dot(target, p)
            pp = dot(p, p)
            loss = fma(step, pp, -F(2) * xp)
            take = loss < local
            chosen[take] = n[take]
            local[take] = loss[take]
            ax[take] = xp[take]
            az[take] = pp[take]
            if it == 2:
                break
            lo = np.ceil((F(-0.499999) - z) * (F(1) / diag))
            hi = np.floor((F(0.499999) - z) * (F(1) / diag))
            dn = np.maximum(lo, np.minimum(hi, np.rint((y - z) * (F(1) / diag))))
            if it == 1:
                dn[:, ::2] = 0
            n += dn
        g, cost = amplitude(
            total(ax.reshape(len(h), -1)), total(az.reshape(len(h), -1)), norm, h.shape[1], preserve
        )
        take = cost < best_cost
        best_cost[take] = cost[take]
        gain[take] = g[take]
        best[np.repeat(take, info["c"])] = chosen[np.repeat(take, info["c"])]
    coeff = best.astype(np.int32).tolist()
    need(max(max(map(abs, row)) for row in coeff) <= 4096, "lift out of range")
    raw = b"".join(
        (sum(x * y for x, y in zip(row, r, strict=True)) % q).to_bytes(16, "little")
        for row in coeff
    )
    return fields(np.frombuffer(raw, "u1"), gain)


def lookup_ring(words, d, table):
    rate = 128 // d
    bits = np.unpackbits(words.reshape(-1, 16), axis=1, bitorder="little")[:, :127]
    need(not bits.all(1).any(), "reserved orbit word")
    w = np.concatenate([bits[:, -4:], bits, np.zeros_like(bits[:, :1])], axis=1)
    ids = np.arange(d) * rate
    edges = sum(w[:, ids + i] << i for i in range(rate + 4))
    edges[:, -1] += 16 << rate
    return table[edges]


def ring(h, norm, d, info):
    x = h.reshape(-1, d)
    a = np.asarray(info["table"], "<f4")
    scaled = a * F(info["gamma"])
    rate = 128 // d
    # Sixteen possible boundary states. A first pass defines the seam. The second returns to it.
    path = np.empty((d, len(x), 16), dtype="u1")
    f = np.zeros((len(x), 16), "f4")
    rows = np.arange(len(x))
    edges = [np.arange(16 << r, dtype="u1").reshape(16, -1) for r in (rate, rate - 1)]
    for trial in (0, 1):
        for i in range(d):
            last = int(i == d - 1)
            e = edges[last]
            err = x[:, i, None, None] - scaled[e + last * (16 << rate)]
            cost = fma(err, err, f[:, e & 15])
            if trial:
                path[i] = np.argmin(cost, axis=-1).astype("u1") + e[:, 0]
            f = cost.min(axis=-1)
        if not trial:
            end = np.argmin(f, axis=1)
            f.fill(F(1e20))
            f[rows, end] = 0
    bits = np.zeros((len(x), 128), dtype="u1")
    state = end
    for t in range(d - 1, -1, -1):
        e = path[t, rows, state]
        for j in range(rate - int(t == d - 1)):
            bits[:, t * rate + j] = (e >> (4 + j)) & 1
        state = e & 15
    need(np.array_equal(end, state), "open orbit")
    bits[bits[:, :127].all(1), 0] = 0
    words = np.packbits(bits, axis=1, bitorder="little")
    y = lookup_ring(words, d, a).reshape(h.shape)
    gain, _ = amplitude(dot(h, y), dot(y, y), norm, h.shape[1], info["preserve"])
    return fields(words, gain)


def encode(data, d, settings):
    """Encode 1 to 4096 whole gain blocks of little-endian BF16 bits."""
    return _encode_scaled(data, d, settings, 1.0)


def _encode_scaled(data, d, settings, multiplier):
    need(type(d) is int and d in TARIFF, "expected a coding dimension")
    info = settings[str(d)]
    # Only the encoder's trial scale changes. The stored books, alphabet,
    # gain format and decoder are the same for every candidate.
    if multiplier != 1.0:
        if d < 64:
            alpha, beta, preserve = info["chart"]
            info = dict(info, chart=(F(alpha) * F(multiplier), beta, preserve))
        else:
            info = dict(info, gamma=F(info["gamma"]) * F(multiplier))
    group = TARIFF[d][0]
    x = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4").reshape(-1, group)
    need(np.isfinite(x).all() and 0 < len(x) <= 4096, "invalid sample")
    norm = np.sqrt(np.maximum(F(1.0e-32), total(x * x) * F(1 / group)))
    need(np.isfinite(norm).all(), "source RMS overflow")
    h = walsh(signed(x)) * (INV / norm[:, None])
    return lift(h, norm, info) if d < 64 else ring(h, norm, d, info)


@lru_cache(None)
def digit_table(a):
    # Integer arithmetic for the exact per-byte rounded 32-bit lookup used by the native reader.
    q = continuants(a)[-1]
    p = 0
    g = 1
    basis = []
    for h in a:
        basis.append(g % q)
        p, g = g, p - g * h
    lut = np.empty((16, 256, len(a)), "<u4")
    for j in range(16):
        for t, v in enumerate(basis):
            w = (v << (8 * j)) % q
            lut[j, :, t] = [(((i * w % q) << 32) + q // 2) // q & 0xFFFFFFFF for i in range(256)]
    return lut, basis, q


def lookup_lift(words, info):
    lut, basis, q = digit_table(tuple(info["a"]))
    values = np.zeros((len(words), len(basis)), dtype="<u4")
    for j in range(16):
        values += lut[j, words[:, j]]
    v = values.view("<i4").astype(F) * F(2**-32)
    for i, t in np.argwhere(np.abs(values.astype("i8") - 2**31) < 10):
        h = int.from_bytes(words[i].tobytes(), "little")
        v[i, t] = F(-0.5 if 2 * (h * basis[t] % q) > q else 0.5)
    beta = F(info["chart"][1])
    return ((beta * v).astype("f8") * (v * v).astype("f8") + v).astype(F)


def validate(packet, d, info):
    """Reject out-of-domain words, nonfinite gains and reserved orbits."""
    need(type(d) is int and d in TARIFF and len(packet) > 0, "invalid packet")
    matrix = np.frombuffer(packet, "u1").reshape(-1, TARIFF[d][1])
    gain = matrix[:, -2:].copy().view("<f2").astype("f4")
    need(np.isfinite(gain).all() and (gain >= 0).all(), "bad scale")
    words = matrix[:, :-2].copy().reshape(-1, 16)
    if d < 64:
        # Compare little-endian 128-bit words without truncating to uint64.
        q = int(info["q"])
        lo, hi = np.frombuffer(q.to_bytes(16, "little"), "<u8")
        a, b = words.view("<u8").reshape(-1, 2).T
        need(((b < hi) | ((b == hi) & (a < lo))).all(), "short code outside modulus")
    else:
        need((words[:, 15] < 128).all(), "reserved high bit")
        need(
            not ((words[:, :15] == 255).all(axis=1) & (words[:, 15] == 127)).any(),
            "reserved orbit word",
        )
    return words, gain


def _chart(words, gain, d, info):
    """Reconstruct validated codewords before the inverse rotation."""
    if d < 64:
        y = lookup_lift(words, info)
    else:
        y = lookup_ring(words, d, np.asarray(info["table"], "<f4"))
    return y.reshape(len(gain), -1) * gain


def decode(packet, d, settings):
    """Decode one or more complete packets into a flat FP32 array."""
    info = settings[str(d)]
    words, gain = validate(packet, d, info)
    z = _chart(words, gain, d, info)
    result = signed(walsh(z) * INV).ravel()
    need(np.isfinite(result).all(), "nonfinite reconstruction")
    return result
