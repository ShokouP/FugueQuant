"""Offline end-to-end example. Run after installing this checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant.native import Native


def squared(a, b):
    # Both arguments are independent FP64 packet arrays, without padding.
    return np.square(a - b)


def matrix_example(root, backend, rng):
    w = rng.standard_normal((48, 256), dtype=np.float32) * np.float32(0.015625)
    w[:, :32] *= 16
    state = {"W": w}
    roles = {"W": 64}
    col_weight = np.where(np.arange(w.shape[1]) < 32, 4.0, 1.0)
    ref = fq.dumps(state, roles=roles, backend=backend)
    path = root / "weights.fq"
    receipt = fq.pack(
        state,
        path,
        roles=roles,
        backend=backend,
        adaptive=True,
        weights={"W": col_weight},
        metric=squared,
    )
    if receipt["bytes"] != len(ref):
        raise AssertionError("search changed the packet budget")

    v = rng.standard_normal(w.shape[1], dtype=np.float32)
    with fq.Reader(ref, backend=backend) as r:
        old = r.tensor("W")
    with fq.Reader(path, expected_sha256=receipt["sha256"], backend=backend) as r:
        streamed = r.matvec("W", v)
        bound = r.bind("W")
        dense = r.tensor("W")  # Only needed for the small demonstration oracle.
    np.testing.assert_allclose(streamed, dense @ v, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(bound @ v, dense @ v, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(bound @ (-v), -(dense @ v), atol=2e-5, rtol=2e-5)

    def score(a):
        return float(np.sum(squared(w.astype(np.float64), a) * col_weight))

    if score(dense) > score(old):
        raise AssertionError("weighted error increased")
    return {
        "file_bytes": receipt["bytes"],
        "bound_packet_bytes": bound.nbytes,
        "search": receipt["search"],
        "weighted_sse_before_after": [score(old), score(dense)],
        "matvec_max_abs_error": float(np.max(np.abs(streamed - dense @ v))),
    }


def field_example(root, backend, rng):
    # A symmetric nonnegative interaction matrix with two measured peaks.
    x = rng.random((71, 71))
    x = (x + x.T) / 2
    x[0, 0] = 320.5
    x[70, 70] = 199.125
    original_sum = x.sum()
    opts = {"layers": (64, 64, 32), "outliers": 2, "group_size": 71}
    plan = fq.plan_field(x, **opts)
    path = root / "interactions.fq"
    receipt = fq.pack_field(x, path, **opts, cap=plan["bytes"], backend=backend)
    checks = (
        fq.physics.bounds(lower=0),
        fq.physics.symmetry(),
        fq.physics.conserve(original_sum),
    )
    errors = []
    with fq.FieldReader(path, expected_sha256=receipt["sha256"], backend=backend) as f:
        f.verify()
        for count, bill in enumerate(plan["prefixes"], 1):
            y = f.read(count)
            if len(f.prefix(count)) != bill["bytes"]:
                raise AssertionError("wrong prefix size")
            np.testing.assert_array_equal(y[[0, 70], [0, 70]], x[[0, 70], [0, 70]])
            errors.append(float(np.sum((x - y) ** 2)))
        v = rng.random(x.shape[1])
        np.testing.assert_allclose(f.matvec(v), y @ v, atol=1e-10, rtol=1e-10)
        constrained = f.read(constraints=checks, atol=1e-9)
        # A standalone prefix carries its own header and exact-value table.
        two = f.prefix(2)
        np.testing.assert_array_equal(fq.decode_field(two, backend=backend), f.read(2))
    if max(np.diff(errors)) > 1e-12 or max(c.violation(constrained) for c in checks) > 1e-9:
        raise AssertionError("field validation failed")
    return {
        "prefix_bytes": [p["bytes"] for p in plan["prefixes"]],
        "raw_bytes": receipt["raw_breakdown"],
        "prefix_sse_before_projection": errors,
        "after_projection": {c.name: c.violation(constrained) for c in checks},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="trusted DLL or shared library")
    args = parser.parse_args()
    backend = Native(args.library) if args.library else None
    rng = np.random.default_rng(296)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = {
            "matrix": matrix_example(root, backend, rng),
            "field": field_example(root, backend, rng),
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
