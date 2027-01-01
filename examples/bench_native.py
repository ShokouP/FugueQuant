"""Interleaved CPU microbenchmark. Install this checkout and build both libraries locally."""

import argparse
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant.layout import TARIFF, settings
from fuguequant.native import Native, _table


def measure(ops, rounds):
    samples = [[] for _ in ops]
    for op in ops:
        op()
        op()
    for i in range(rounds):
        order = range(len(ops)) if i % 2 == 0 else reversed(range(len(ops)))
        for j in order:
            start = time.perf_counter_ns()
            ops[j]()
            samples[j].append(time.perf_counter_ns() - start)
    medians = [statistics.median(group) / 1e6 for group in samples]
    out = {"current_ms": medians[-1]}
    if len(medians) == 2:
        out.update(baseline_ms=medians[0], speedup=medians[0] / medians[1])
    return out


def peak(op):
    tracemalloc.start()
    try:
        result = op()
        return {"peak_bytes": tracemalloc.get_traced_memory()[1], "output_bytes": result.nbytes}
    finally:
        tracemalloc.stop()


def run(d, libs, rounds, small):
    span, width, _ = TARIFF[d]
    books = settings("qm41")
    rng = np.random.default_rng(70101 + d)
    n, copies = (65536, 4) if small else (1 << 20, 8)
    source = fq.bf16_bits(rng.standard_normal(n, dtype=np.float32)).tobytes()
    encode = [lambda lib=lib: lib.encode(source, d, books) for lib in libs]
    codes = [op() for op in encode]
    if len(set(codes)) != 1:
        raise ArithmeticError(f"changed encoded bytes at d={d}")
    raw = codes[-1] * copies
    decode = [lambda lib=lib: lib.decode(raw, d, books) for lib in libs]
    expected = decode[0]()
    for op in decode[1:]:
        np.testing.assert_array_equal(expected.view("u4"), op().view("u4"))

    cols = 4096
    rows = n * copies // cols
    x = rng.standard_normal(cols, dtype=np.float32)
    query = libs[-1]._rotate(x)
    table, beta, _ = _table(d)
    count = len(raw) // width
    if count * span != rows * cols:
        raise ValueError("benchmark requires complete rows")
    outputs = [np.empty(rows, "f4") for _ in libs]

    def kernel(i):
        rc = libs[i]._lib.read35(
            d, count, cols, raw, table.ctypes.data, beta, outputs[i].ctypes.data, query.ctypes.data
        )
        if rc:
            raise ArithmeticError("read35 error")
        return outputs[i]

    for i in range(len(libs)):
        kernel(i)
    for result in outputs[1:]:
        np.testing.assert_array_equal(outputs[0].view("u4"), result.view("u4"))
    bound = libs[-1].bind(raw, d, (rows, cols))
    result = bound @ x
    np.testing.assert_array_equal(outputs[-1].view("u4"), result.view("u4"))
    dense = expected.reshape(rows, cols)
    ref = np.einsum("ij,j->i", dense, x, dtype=np.float64)
    np.testing.assert_allclose(result, ref, rtol=3e-5, atol=5e-4)
    del dense, expected
    return {
        "encode_positions": n,
        "decode_positions": n * copies,
        "shape": [rows, cols],
        "encode": measure(encode, rounds),
        "decode": measure(decode, rounds),
        "read35": measure([lambda i=i: kernel(i) for i in range(len(libs))], rounds),
        "bound_matvec": measure([lambda: bound @ x], rounds),
        "binding_bytes": bound.nbytes,
        "decode_allocations": [peak(op) for op in decode],
        "bound_allocations": peak(lambda: bound @ x),
        "max_abs_difference_from_dense": float(np.max(np.abs(result - ref))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True, type=Path, help="trusted current library")
    p.add_argument("--baseline", type=Path, help="trusted library from the v0.2 checkout")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    if a.rounds < 1:
        p.error("give a positive number of rounds")
    libs = [Native(path) for path in (a.baseline, a.library) if path is not None]
    if not libs[-1].fused:
        p.error("rebuild --library from this checkout")
    report = {
        "system": platform.system(),
        "cpu": platform.processor(),
        "numpy": np.__version__,
        "version": fq.__version__,
        "python": platform.python_version(),
        "rounds": a.rounds,
        "comparison": a.baseline is not None,
        "dimensions": {d: run(d, libs, a.rounds, a.small) for d in (128, 64, 32, 16)},
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
