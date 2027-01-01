# SPDX-License-Identifier: Apache-2.0
"""Compare the patched GGML graph with examples/gguf_packets.py output."""

from __future__ import annotations

import argparse
import struct
import subprocess
import tempfile
from pathlib import Path


def oracle(data: bytes, n: int) -> list[str]:
    # The independent SDK reference contains three rows of little-endian F32.
    w = struct.unpack(f"<{3 * n}f", data)
    expected = []
    for c in range(3):
        for j in range(3):
            total = 0.0
            for i in range(n):
                x = ((17 * i + 7 * c) % 41 - 20) / 16
                total += w[j * n + i] * x
            expected.append(struct.pack(">f", total).hex())
    return expected


def compare(exe: Path, folder: Path):
    count = 0
    for code, d in enumerate((16, 32, 64, 128), 144):
        n = 128 if d == 128 else 1024
        gguf = folder / f"d{d}.gguf"
        ref = folder / f"d{d}.f32"
        # check.cpp also compares all to_float results directly to ref.
        run = subprocess.run([exe, gguf, ref], capture_output=True, text=True, check=False)
        if run.returncode:
            raise RuntimeError(f"FQ{d} check failed ({run.returncode})\n{run.stderr}")
        rows = [line.split() for line in run.stdout.splitlines() if line.startswith("FQ ")]
        expected = ["FQ", str(code), str(n), "3", *oracle(ref.read_bytes(), n)]
        if rows != [expected]:
            raise ValueError(f"FQ{d} graph output mismatch, expected {expected}, got {rows}")
        count += 3 * n
        print(f"FQ{d} passed with {3 * n} weights and 9 matrix outputs")

    # Modify scratch copies of one fixture. Ensure rejection happened in the
    # GGUF reader itself, before any packet or tensor reference check.
    raw = (folder / "d16.gguf").read_bytes()
    abi = b"fuguequant.abi" + struct.pack("<II", 4, 1)
    cases = [
        (b"fuguequant.abi", b"fuguequant.abx"),
        (abi, b"fuguequant.abi" + struct.pack("<II", 4, 2)),
        (abi, b"fuguequant.abi" + struct.pack("<II", 5, 1)),
        (b"fuguequant.format", b"fuguequant.formax"),
        (b"fq-packet-v1", b"fq-packet-v2"),
    ]
    with tempfile.TemporaryDirectory(prefix="fq-ggml-") as tmp:
        bad = Path(tmp) / "bad.gguf"
        for before, after in cases:
            if len(before) != len(after) or raw.count(before) != 1:
                raise ValueError("unexpected fixture metadata")
            bad.write_bytes(raw.replace(before, after))
            run = subprocess.run([exe, bad], capture_output=True, check=False)
            if (
                run.returncode != 1
                or b"FQ: missing or unsupported private GGUF markers" not in run.stderr
            ):
                raise RuntimeError(f"missing rejection for {after!r}, got {run.stderr!r}")
    print(f"PASS: {count} FP32 weights, 36 FP32 outputs and {len(cases)} metadata rejections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to fq_ggml_check")
    parser.add_argument("folder", type=Path, help="fixtures from examples/gguf_packets.py")
    args = parser.parse_args()
    compare(args.executable.resolve(strict=True), args.folder)
