"""Inference on packed, validated FQ runs. No eager model or accelerator imports in the SDK."""

from __future__ import annotations

import ctypes as ct
import math
import os
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from . import _codec
from .archive import Reader
from .io import open as open_fq
from .layout import TARIFF, need, settings


class _Span(NamedTuple):
    d: int
    pos: int
    n: int
    offset: int
    size: int
    flip_start: int


def _seams(words, info):
    """Rare fixed-point seam corrections used by the device's lift decoder.

    The 16 rounded digits can move a point across the half-turn seam.
    Verify the sign with the exact integer remainder just as lookup_lift does.
    In the at-risk interval both magnitudes round to exactly 0.5 in FP32.
    """
    lut, basis, q = _codec.digit_table(tuple(info["a"]))
    phase = np.zeros((len(words), len(basis)), "<u4")
    for j in range(16):
        phase += lut[j, words[:, j]]
    for i, t in np.argwhere(np.abs(phase.astype("i8") - 2**31) < 10):
        h = int.from_bytes(words[i].tobytes(), "little")
        negative = 2 * (h * basis[t] % q) > q
        if negative != (int(phase[i, t]) >= 2**31):
            yield int(i * len(basis) + t)


def _load(reader, names):
    # Check directory, extent and codes before the first kernel launch.
    if isinstance(names, str):
        names = [names]
    need(
        isinstance(names, (list, tuple)) and names and all(isinstance(k, str) for k in names),
        "expected a matrix name or an ordered list for row fusion",
    )
    need(len(set(names)) == len(names), "duplicate matrix in one projection")
    width = size = start = flip_start = 0
    runs = []
    for key in names:
        dt, shape, role = reader.layout.by[key]
        need(
            len(shape) == 2 and role and dt in ("F16", "F32", "BF16"),
            f"{key}: expected a coded matrix",
        )
        need(not width or shape[1] == width, "row fusion requires identical input widths")
        width = shape[1]
        for r in reader.runs[key]:
            unit, cost, _ = TARIFF[r.d]
            need(r.n > 0 and ((r.n + unit - 1) // unit) * cost == r.size, "wrong packet size")
            need(
                r.pos + start == (runs[-1][0].pos + runs[-1][0].n if runs else 0),
                "noncontiguous FQ run",
            )
            runs.append((_Span(r.d, r.pos + start, r.n, size, r.size, flip_start), r.offset))
            # A Walsh lane in the padded tail still participates in the last
            # valid output block. Never alias that lane with the next matrix.
            flip_start += ((r.n + 31) // 32) * 32
            size += r.size
        start += math.prod(shape)
    need(runs and runs[-1][0].pos + runs[-1][0].n == start, "incomplete FQ matrix")
    payload = torch.empty(size, dtype=torch.uint8, device="cpu")
    target = payload.numpy()
    flips = []
    for r, source in runs:
        info = reader._books[str(r.d)]
        unit, cost, _ = TARIFF[r.d]
        chunk = cost * 256
        for i in range(0, r.size, chunk):
            block = reader._read(source + i, min(chunk, r.size - i))
            words, _ = _codec.validate(block, r.d, info)
            if r.d < 64:
                base = r.flip_start + i // cost * unit
                limit = r.flip_start + ((r.n + 31) // 32) * 32
                flips.extend(base + ix for ix in _seams(words, info) if base + ix < limit)
            target[r.offset + i : r.offset + i + len(block)] = np.frombuffer(block, dtype="u1")
    return (
        (start // width, width),
        tuple(x for x, _ in runs),
        payload,
        torch.tensor(flips, dtype=torch.int64, device="cpu"),
    )


@lru_cache(maxsize=8)
def _native(path):
    lib = ct.CDLL(path)
    lib.fq_abi_version.restype = ct.c_uint32
    lib.fq_abi_version.argtypes = []
    need(lib.fq_abi_version() == 1, "expected FugueQuant packet ABI 1")
    fn = lib.fq_dot_f32
    fn.restype = ct.c_int
    fn.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_void_p,
        ct.POINTER(ct.c_double),
    ]
    return fn


def _cpu(matrix, x):
    """Bounded packet scratch. Row boundaries need not coincide with packet boundaries."""
    width = matrix.in_features
    raw = matrix.packed.numpy()
    a = x.detach().numpy()
    y = np.zeros((len(a), matrix.out_features), dtype=np.float64)
    if matrix.library is not None:
        fn = _native(matrix.library)
        out = ct.c_double()
        for r in matrix.spans:
            i = r.pos
            while i < r.pos + r.n:
                row, col = divmod(i, width)
                n = min(width - col, r.pos + r.n - i)
                for batch in range(len(a)):
                    ptr = a.ctypes.data + batch * a.strides[0] + col * 4
                    rc = fn(
                        raw.ctypes.data, raw.size, r.offset, r.d, i - r.pos, n, ptr, ct.byref(out)
                    )
                    need(rc == 0, f"native packet dot failed ({rc})")
                    y[batch, row] += out.value
                i += n
    else:
        book = settings("qm41")
        for r in matrix.spans:
            unit, cost, _ = TARIFF[r.d]
            for offset in range(0, r.size, cost):
                base = r.pos + offset // cost * unit
                block = raw[r.offset + offset : r.offset + offset + cost]
                v = _codec.decode(block, r.d, book).astype(np.float64)
                end = min(base + unit, r.pos + r.n)
                while base < end:
                    row, col = divmod(base, width)
                    n = min(width - col, end - base)
                    y[:, row] += a[:, col : col + n] @ v[:n]
                    v = v[n:]
                    base += n
    return torch.from_numpy(y.astype("f4"))


class PackedLinear(torch.nn.Module):
    """Frozen row-major W for y = x W.T + bias, with coded weights read as FP32.

    A caller may pass an explicit trusted ABI-1 CPU library. Otherwise CPU uses
    the packet reference. CUDA dispatches to the fused Triton implementation.
    The archive can be closed immediately after from_archive() returns.
    """

    def __init__(self, shape, spans, packed, flips, *, library=None, kernel="auto"):
        super().__init__()
        need(kernel in ("auto", "cpu", "triton"), "expected auto, cpu or triton")
        self.out_features, self.in_features = shape
        self.spans = spans
        self.library = None if library is None else str(Path(library).resolve(strict=True))
        if self.library is not None:
            need(kernel != "triton", "a native CPU library cannot be used with Triton")
            _native(self.library)
        self.kernel = kernel
        # Do not accept arbitrary replacement payloads via load_state_dict.
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("flips", flips, persistent=False)
        self.eval()

    @classmethod
    def from_archive(cls, source, names, *, device="cpu", library=None, kernel="auto", **kwargs):
        existing = isinstance(source, Reader)
        need(
            not existing or not kwargs, "reader options must be specified when opening the FQ file"
        )
        with nullcontext(source) if existing else open_fq(source, **kwargs) as reader:
            result = cls(*_load(reader, names), kernel=kernel, library=library)
        return result.to(device=device)

    @property
    def packed_bytes(self):
        """Stored matrix payload plus any sign exception indices. Excludes shared LUTs."""
        return self.packed.numel() + 8 * self.flips.numel()

    def forward(self, x, bias=None):
        need(
            isinstance(x, torch.Tensor) and x.ndim > 0 and x.shape[-1] == self.in_features,
            "wrong last dimension for packed linear",
        )
        need(
            x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.device == self.packed.device,
            "expected same-device FP16/BF16/FP32 activations",
        )
        need(
            bias is None
            or (
                isinstance(bias, torch.Tensor)
                and bias.shape == (self.out_features,)
                and bias.device == x.device
                and bias.dtype == x.dtype
            ),
            "incompatible bias",
        )
        need(
            not torch.is_grad_enabled()
            or not (x.requires_grad or (bias is not None and bias.requires_grad)),
            "inference only: disable gradients",
        )
        a = x.reshape(-1, self.in_features).float().contiguous()
        if a.shape[0] == 0:
            return x.new_empty((*x.shape[:-1], self.out_features))
        if self.kernel == "triton" or (self.kernel == "auto" and x.is_cuda):
            need(self.library is None, "a CPU library requires CPU activation storage")
            need(
                x.is_cuda or (x.device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"),
                "Triton requires CUDA or the explicit CPU interpreter",
            )
            from ._triton import multiply

            y = multiply(self, a)
        else:
            need(x.device.type == "cpu", "CPU packet path requires CPU inputs")
            y = _cpu(self, a)
        if bias is not None:
            y = y + bias.float()
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)
