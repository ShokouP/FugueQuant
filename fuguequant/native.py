"""Optional x86-64 CPU backend. Compile locally and load a trusted library explicitly."""

from __future__ import annotations

import argparse
import ctypes as ct
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _codec
from .layout import TARIFF, need, settings


def supported():
    if platform.machine().lower() not in ("x86_64", "amd64") or sys.byteorder != "little":
        return False
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    return all(features.get(k) for k in ("AVX2", "FMA3", "F16C"))


def compile_library(output, cc="clang"):
    """Build from the installed sources. No shell, network or toolchain downloads."""
    need(supported(), "requires an x86-64 CPU with AVX2, FMA and F16C")
    target = Path(output).absolute()
    need(not target.exists() and not target.is_symlink(), "choose a new output file")
    folder = Path(__file__).resolve().parent / "csrc"
    command = [str(cc)]
    if Path(cc).stem.lower() == "zig":
        command.append("cc")
    flags = [
        "-O3",
        "-std=c11",
        "-mavx2",
        "-mfma",
        "-mf16c",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
    ]
    if os.name != "nt":
        flags.append("-fPIC")
    subprocess.run(
        command
        + flags
        + ["-shared", str(folder / "roll.c"), str(folder / "read35.c"), "-o", str(target)],
        check=True,
        cwd=target.parent,
    )
    return target


@lru_cache
def _table(d):
    p = settings("qm41")[str(d)]
    if d >= 64:
        table = np.array(p["table"], "<f4")
        need(table.size in (96, 48), "invalid ring table")
        return table, 0.0, None
    a = tuple(p["a"])
    q, b, diag, r = _codec.coefficients(a)
    lut, basis, modulus = _codec.digit_table(a)
    need(q == modulus == int(p["q"]), "inconsistent modulus")
    extra = b"".join(v.to_bytes(16, "little") for v in (q, *basis))
    table = np.concatenate((lut.ravel(), np.frombuffer(extra, "<u4")))
    coeff = np.array([a, b, diag], "<f4")
    ints = b"".join((v % (1 << 128)).to_bytes(16, "little") for v in (q, *r))
    pack_data = (coeff, np.frombuffer(ints, dtype="u1"), np.array([x / q for x in r], "<f8"))
    return table, p["chart"][1], pack_data


class Native:
    """Fixed ABI for the optional local CPU implementation. Never load model code."""

    def __init__(self, library):
        need(supported(), "unsupported CPU for the native backend")
        path = Path(library).resolve(strict=True)
        need(path.is_file(), "not a library file")
        lib = ct.CDLL(str(path))
        need(lib.version() == 101, "unexpected ABI version")
        i, p, f = ct.c_int, ct.c_void_p, ct.c_float
        lib.pack.argtypes = [i] * 5 + [f] * 3 + [p] * 7
        lib.circuit.argtypes = [i, i, p, f, f, i, p, p, p]
        lib.read35.argtypes = [i, i, i, p, p, f, p, p]
        lib.transform.argtypes = [p, p, i, i]
        for fun in (lib.pack, lib.circuit, lib.read35, lib.transform):
            fun.restype = i
        self._lib = lib
        self._books = settings("qm41")

    def encode(self, data, d, books):
        need(type(d) is int and d in TARIFF, "invalid encoding dimension")
        info = self._books[str(d)]
        need(books[str(d)] == info, "codebook mismatch")
        span, width, _ = TARIFF[d]
        x = np.frombuffer(data, "<u2")
        m, tail = divmod(x.size, span)
        need(
            not tail and 0 < m <= 65536 and not ((x & 0x7F80) == 0x7F80).any(), "invalid BF16 block"
        )
        if m % 8:
            x = np.pad(x, (0, (-m) % 8 * span))
        n = x.size // span
        out = np.empty((n, width), dtype="u1")
        stats = np.zeros(3, "<f8")
        table, _, desc = _table(d)
        if d < 64:
            code = self._lib.pack(
                n,
                d,
                info["c"],
                info["trials"],
                info["steps"],
                *info["chart"],
                *(a.ctypes.data for a in desc),
                x.ctypes.data,
                out.ctypes.data,
                stats.ctypes.data,
                None,
            )
        else:
            code = self._lib.circuit(
                n,
                d,
                table.ctypes.data,
                info["gamma"],
                info["preserve"],
                info["passes"],
                x.ctypes.data,
                out.ctypes.data,
                stats.ctypes.data,
            )
        need(code == 0 and np.isfinite(stats).all(), "native encoding failed")
        encoded = out[:m].tobytes()
        _codec.validate(encoded, d, info)
        return encoded

    def decode(self, data, d, books):
        need(type(d) is int and d in TARIFF, "invalid decoding dimension")
        info = self._books[str(d)]
        need(books[str(d)] == info, "codebook mismatch")
        span, width, _ = TARIFF[d]
        data = bytes(data)
        m, tail = divmod(len(data), width)
        need(not tail and 0 < m <= 65536, "invalid packet count")
        _codec.validate(data, d, info)
        table, beta, _ = _table(d)
        buf = np.frombuffer(data, dtype="u1")
        tmp = np.empty(m * span, "<f4")
        out = np.empty_like(tmp)
        need(
            self._lib.read35(
                d, m, span, buf.ctypes.data, table.ctypes.data, beta, tmp.ctypes.data, None
            )
            == 0,
            "native read failed",
        )
        need(
            self._lib.transform(tmp.ctypes.data, out.ctypes.data, out.size, 1) == 0
            and np.isfinite(out).all(),
            "native reconstruction failed",
        )
        return out


def main():
    p = argparse.ArgumentParser(
        description="Build the optional FugueQuant AVX2 backend from source"
    )
    p.add_argument("output", type=Path)
    p.add_argument("--cc", default="clang", help="Clang, GCC or Zig compiler path")
    args = p.parse_args()
    path = compile_library(args.output, args.cc)
    native = Native(path)
    books = settings("qm41")
    words = ((np.arange(1024, dtype="<u2") % 512) + 0x3B00).astype("<u2").tobytes()
    for d in TARIFF:
        encoded = native.encode(words, d, books)
        if encoded != _codec.encode(words, d, books):
            raise ArithmeticError(f"encoder mismatch at d={d}")
        np.testing.assert_array_equal(
            native.decode(encoded, d, books).view("<u4"),
            _codec.decode(encoded, d, books).view("<u4"),
        )
    print(f"Verified all four dimensions in {path}")


if __name__ == "__main__":
    main()
