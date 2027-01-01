"""Encoder-only choices. All candidates are legal v0.2 packets."""

from __future__ import annotations

import numpy as np

from . import _codec
from .layout import TARIFF, need


def broadcast_weights(weights, shape):
    """Return a view. Even a column vector need not be tiled to matrix size."""
    a = np.asarray(weights)
    need(a.dtype.kind in "fiu", "weights must be real")
    for i in range(0, a.size, 65536):
        chunk = a.flat[i : i + 65536]
        need(np.isfinite(chunk).all() and (chunk >= 0).all(), "invalid error weights")
    return np.broadcast_to(a, shape)


def _concentration(x, visible):
    # x has one row per packet. Work in FP64, including the energy squares.
    # For an incomplete group integrate its actual length. Treating the
    # zero extension as measured samples would trigger search on a flat tail.
    sizes = np.minimum(32, visible - np.arange(0, visible, 32))
    energy = np.sum(x.reshape(len(x), -1, 32) ** 2, axis=2)[:, : len(sizes)]
    denom = energy.sum(axis=1) ** 2
    return np.divide(
        visible * np.sum(energy**2 / sizes, axis=1),
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )


def _rescale_rows(x, y):
    """Compare squared errors in common power-of-two units for extreme fields."""
    # Ordinary inputs stay on their existing rounding path. Shared factors
    # cancel both in a packet ranking and in a least-squares gain ratio.
    peak = np.maximum(np.abs(x).max(axis=1), np.abs(y).max(axis=1))
    _, exponent = np.frexp(peak)
    if not np.any(np.abs(exponent) > 400):
        return x, y
    shift = np.where(np.abs(exponent) > 400, -exponent, 0)[:, None]
    return np.ldexp(x, shift), np.ldexp(y, shift)


def _relative_weights(w):
    if w is None:
        return None
    _, exponent = np.frexp(w.max(axis=1))
    if not np.any(np.abs(exponent) > 128):
        return w
    shift = np.where(np.abs(exponent) > 128, -exponent, 0)[:, None]
    return np.ldexp(w, shift)


def _cost(x, y, weights, metric):
    if metric is None:
        loss = (x - y) ** 2
    else:
        loss = np.asarray(metric(x.copy(), y.copy()))
        need(loss.dtype.kind in "fiu", "metric must return real costs")
        need(
            loss.shape == x.shape or (weights is None and loss.shape == (len(x),)),
            "expected per-position costs or unweighted per-packet costs",
        )
        loss = loss.astype(np.float64, copy=False)
        need(np.isfinite(loss).all() and (loss >= 0).all(), "invalid metric costs")
        if loss.ndim == 1:
            return loss
    if weights is not None:
        loss = loss * weights
    score = loss.sum(axis=1)
    need(np.isfinite(score).all(), "nonfinite packet score")
    return score


def _refit(pack, y, target, weights):
    """Refit the *stored* gain for fixed indices, using the decoded direction."""
    gain = pack[:, -2:].copy().view("<f2").ravel().astype(np.float64)
    target, y = _rescale_rows(target, y)
    u = y if weights is None else weights * y
    den = np.sum(u * y, axis=1)
    num = np.sum(u * target, axis=1)
    scale = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    new = np.clip(gain * scale, 0, 65504).astype("<f2")
    candidate = pack.copy()
    candidate[:, -2:] = new.view("u1").reshape(-1, 2)
    return candidate


def encode(
    x,
    dt,
    d,
    books,
    backend,
    *,
    adaptive=False,
    weights=None,
    metric=None,
    stats=None,
    physical=None,
):
    """Encode a flat, unpadded tile. Re-rank only by visible decoded positions."""
    from .archive import bf16_bits, bf16_float

    need(type(adaptive) is bool, "adaptive must be a boolean")
    need(metric is None or callable(metric), "metric must be callable")
    impl = backend or _codec
    span, width, _ = TARIFF[d]
    bits = x.astype("<u2", copy=False) if dt == "BF16" else bf16_bits(x)
    tail = x.size % span
    if tail:
        bits = np.pad(bits, (0, span - tail))
    bits = bits.reshape(-1, span)
    base = impl.encode(bits.tobytes(), d, books)
    if not adaptive and weights is None and metric is None:
        return base

    # Handle the last packet separately so padding is invisible to the caller's
    # loss, gain fit and norm check. No candidate can affect a different packet.
    packed = np.frombuffer(base, "u1").reshape(-1, width).copy()
    target = bf16_float(x) if dt == "BF16" else x
    if physical is not None:
        target, scale = physical
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
    full = len(bits) - int(bool(tail))
    for sl, n in ((slice(0, full), span), (slice(full, None), tail)):
        if not n or sl.stop == 0:
            continue
        start = sl.start * span
        stop = start + len(bits[sl]) * n
        visible = target[start:stop].astype(np.float64).reshape(-1, n)
        w = None if weights is None else weights[start:stop].reshape(-1, n)
        units = None if physical is None else scale[start:stop].reshape(-1, n)
        _choose(
            impl,
            d,
            books,
            bits[sl],
            packed[sl],
            visible,
            adaptive,
            w,
            metric,
            stats,
            units,
            require_fp16=(dt == "F16"),
        )
    return packed.tobytes()


def _choose(
    impl,
    d,
    books,
    bits,
    packed,
    target,
    adaptive,
    weights,
    metric,
    stats,
    units,
    *,
    require_fp16=False,
):
    from .archive import bf16_bits, bf16_float

    visible = target.shape[1]
    full = bf16_float(bits).astype(np.float64)
    concentration = _concentration(full, visible)
    # Bucket candidates so a SIMD call can handle many packets. The crossover
    # is deterministic and uses no samples beyond the packet being encoded.
    scales = np.select(
        [concentration >= 4, concentration >= 2, concentration >= 1.25],
        [2.0, 1.5, 1.25],
        default=1.0,
    )
    custom = weights is not None or metric is not None
    if stats is not None:
        stats["packets"] += len(packed)
    active = np.arange(len(packed)) if custom else np.flatnonzero(scales > 1)
    if not len(active):
        return
    if stats is not None:
        stats["searched"] += len(active)

    def decode(p):
        out = impl.decode(p.tobytes(), d, books)
        return out.reshape(len(p), -1)[:, :visible].astype(np.float64)

    source = full[active, :visible]
    if units is not None:
        units = units[active]
    target = target[active]
    if units is not None and metric is None:
        # Use the same units for every candidate of this packet. User
        # callbacks always see the actual physical values instead.
        target, units = _rescale_rows(target, units)
    w = None if weights is None else _relative_weights(weights[active])
    original = packed[active]
    best = original.copy()
    raw0 = decode(original)
    y0 = raw0 if units is None else raw0 * units
    score = _cost(target, y0, w, metric)
    if adaptive:
        # Check both the FP32 packet reader and BF16 round-trip used by some
        # downstream consumers. Compare to the original packet throughout.
        def diagnostics(y, ref):
            yr = bf16_float(bf16_bits(y)).astype(np.float64)
            err = ((ref - yr) ** 2).sum(axis=1)
            norm = np.abs(np.linalg.norm(yr, axis=1) - np.linalg.norm(ref, axis=1))
            return err, norm

        base_err, base_norm = diagnostics(raw0, source)

    def consider(idx, candidate, fit):
        raw = decode(candidate)
        y = raw if units is None else raw * units[idx]
        sub = None if w is None else w[idx]
        cost = _cost(target[idx], y, sub, metric)
        accept = cost < score[idx]
        if require_fp16:
            # A finite FP32 reconstruction can overflow on native FP16 export.
            with np.errstate(over="ignore"):
                accept &= np.isfinite(raw.astype("<f2")).all(axis=1)
        if adaptive:
            err, norm = diagnostics(raw, source[idx])
            accept &= (err < base_err[idx]) & (norm <= base_norm[idx])
        best[idx[accept]] = candidate[accept]
        score[idx[accept]] = cost[accept]
        if fit:
            fitted = _refit(candidate, y, target[idx], sub)
            if not np.array_equal(fitted, candidate):
                consider(idx, fitted, False)

    all_rows = np.arange(len(active))
    if custom:
        fitted = _refit(original, y0, target, w)
        if not np.array_equal(fitted, original):
            consider(all_rows, fitted, False)
    trials = {}
    if custom:
        trials = {0.875: all_rows, 1.125: all_rows}
    if adaptive:
        for factor in (1.25, 1.5, 2.0):
            idx = np.flatnonzero(scales[active] == factor)
            if len(idx):
                trials[factor] = idx

    def trial(factor, idx):
        # A wider scale may overflow the FP16 gain even when the baseline is
        # representable. Isolate failed trials without discarding other rows.
        try:
            with np.errstate(over="raise", invalid="raise"):
                blob = impl._encode_scaled(bits[active[idx]].tobytes(), d, books, factor)
        except (FloatingPointError, _codec.ScaleError):
            if len(idx) > 1:
                mid = len(idx) // 2
                trial(factor, idx[:mid])
                trial(factor, idx[mid:])
            elif stats is not None:
                stats["skipped_scales"] = stats.get("skipped_scales", 0) + 1
            return
        consider(idx, np.frombuffer(blob, "u1").reshape(len(idx), -1), custom)

    for factor, idx in trials.items():
        need(hasattr(impl, "_encode_scaled"), "backend does not support search")
        trial(factor, idx)
    if stats is not None:
        stats["changed"] += int(np.count_nonzero(np.any(best != original, axis=1)))
    packed[active] = best
