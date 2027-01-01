"""Triton inference kernel. Launch one grid per packed span, never expand the matrix."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from . import _codec
from .layout import TARIFF, settings


@triton.jit
def _decode_tile(
    packed,
    lookup,
    flips,
    pos,
    lane,
    D: tl.constexpr,
    UNIT: tl.constexpr,
    SIZE: tl.constexpr,
    OFFSET: tl.constexpr,
    FLIP_START: tl.constexpr,
    BETA: tl.constexpr,
    NFLIPS: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packet = OFFSET + (pos // UNIT) * SIZE
    word = packet + (pos % UNIT // D) * 16
    idx = pos % D
    if D >= 64:
        # The seam prepends bits 123..126, then uses 127 low bits and one zero.
        rate: tl.constexpr = 128 // D
        begin = idx * rate - 4
        byte = tl.maximum(0, begin) // 8
        lo = tl.load(packed + word + byte).to(tl.int32)
        hi = tl.load(packed + word + tl.minimum(15, byte + 1)).to(tl.int32)
        tail = tl.load(packed + word + 15).to(tl.int32)
        window = tl.where(
            begin < 0,
            ((lo << 4) | (tail >> 3)) >> (idx * rate & 7),
            (lo | (hi << 8)) >> (begin & 7),
        )
        edge = (window & ((16 << rate) - 1)) + tl.where(idx == D - 1, 16 << rate, 0)
        value = tl.load(lookup + edge)
    else:
        # Accumulate the 16 digit contributions modulo 2**32.
        phase = tl.full((BLOCK,), 0, tl.uint32)
        for j in tl.static_range(16):
            digit = tl.load(packed + word + j).to(tl.int32)
            phase = phase + tl.load(lookup + (j * 256 + digit) * D + idx).to(tl.uint32)
        v = phase.to(tl.int32, bitcast=True).to(tl.float32) * 2.3283064365386963e-10
        if NFLIPS:
            low = tl.full((BLOCK,), 0, tl.int64)
            high = tl.full((BLOCK,), NFLIPS, tl.int64)
            for _ in tl.static_range(STEPS):
                mid = (low + high) // 2
                target = tl.load(flips + mid, mid < NFLIPS, 0)
                step = (low < high) & (target < (FLIP_START + pos))
                low = tl.where(step, mid + 1, low)
                high = tl.where(step, high, mid)
            at = tl.load(flips + low, low < NFLIPS, 0)
            v = tl.where((low < NFLIPS) & (at == FLIP_START + pos), -v, v)
        value = tl.fma(BETA * v, v * v, v)

    gain_addr = packet + SIZE - 2
    gain_lo = tl.load(packed + gain_addr).to(tl.int32)
    gain_hi = tl.load(packed + gain_addr + 1).to(tl.int32)
    bits = (gain_lo | (gain_hi << 8)).to(tl.uint16)
    w = value * bits.to(tl.float16, bitcast=True).to(tl.float32)
    # Each 32-value Walsh transform stays within the same block, even on tails.
    for j in tl.static_range(5):
        pair = tl.gather(w, lane ^ (1 << j), axis=0)
        w = tl.where((lane & (1 << j)) == 0, w + pair, pair - w)
    sign = tl.where(((0x3A7DF192 >> (lane & 31)) & 1) != 0, -1.0, 1.0)
    return w * 0.1767766952966369 * sign


@triton.jit
def _linear(
    packed,
    lookup,
    flips,
    x,
    y,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    START: tl.constexpr,
    FLIP_START: tl.constexpr,
    N: tl.constexpr,
    OFFSET: tl.constexpr,
    D: tl.constexpr,
    UNIT: tl.constexpr,
    SIZE: tl.constexpr,
    BETA: tl.constexpr,
    NFLIPS: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) + START // COLS
    batch = tl.program_id(1).to(tl.int64)
    left = row * COLS - START
    end = tl.minimum(left + COLS, N)
    first = (tl.maximum(left, 0) // 32) * 32
    lane = tl.arange(0, BLOCK)
    partial = tl.full((BLOCK,), 0.0, tl.float32)
    for tile in tl.range(first, end, BLOCK):
        index = tile + lane
        # Read a complete final Walsh group from the padded last packet.
        safe = tl.where(index < ((N + 31) // 32) * 32, index, 0)
        w = _decode_tile(
            packed,
            lookup,
            flips,
            safe,
            lane,
            D,
            UNIT,
            SIZE,
            OFFSET,
            FLIP_START,
            BETA,
            NFLIPS,
            STEPS,
            BLOCK,
        )
        features = tl.load(x + batch * COLS + (index - left), (index >= left) & (index < end), 0.0)
        partial += w * features
    dst = y + batch * ROWS + row
    # Launches for different spans run in order on the caller's current stream.
    tl.store(dst, tl.load(dst) + tl.sum(partial, axis=0))


@lru_cache(maxsize=16)
def _table(d, device):
    info = settings("qm41")[str(d)]
    if d >= 64:
        return torch.tensor(info["table"], dtype=torch.float32, device=device), 0.0
    lut, _, _ = _codec.digit_table(tuple(info["a"]))
    return torch.from_numpy(lut.view("<i4")).to(device), float(np.float32(info["chart"][1]))


def multiply(matrix, x):
    rows, cols = matrix.out_features, matrix.in_features
    y = torch.zeros((len(x), rows), dtype=torch.float32, device=x.device)
    for r in matrix.spans:
        unit, size, _ = TARIFF[r.d]
        table, beta = _table(r.d, x.device)
        flips = matrix.flips.numel() if r.d < 64 else 0
        height = (r.pos + r.n - 1) // cols - r.pos // cols + 1
        for base in range(0, len(x), 65535):
            inputs, outputs = x[base : base + 65535], y[base : base + 65535]
            _linear[(height, len(inputs))](
                matrix.packed,
                table,
                matrix.flips,
                inputs,
                outputs,
                rows,
                cols,
                r.pos,
                r.flip_start,
                r.n,
                r.offset,
                r.d,
                unit,
                size,
                beta,
                flips,
                flips.bit_length(),
                128,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return y
