"""Compare trusted v0.2 sources and its compiled library with this checkout.

Run with --help for the offline inputs. All comparisons are on CPU. The
program neither downloads models nor trusts source paths inside archives.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant.layout import TARIFF, settings
from fuguequant.native import Native, _table


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def load_baseline(root):
    name = "_fq_original"
    source = (root / "fuguequant" / "__init__.py").resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, source)
    old = importlib.util.module_from_spec(spec)
    sys.modules[name] = old
    spec.loader.exec_module(old)
    require(old.__version__ == "0.2.0", "expected the original 0.2.0 Python package")
    return old, importlib.import_module(name + ".native")


def archives(old, before, after, rng):
    """Include mixed layouts, tails, zero inputs, noncontiguous and raw weights."""
    checks = {"standard": 0, "qm41": 0, "adaptive_read_by_v02": 0}
    digest = sha256()
    for k in range(24):
        h = rng.standard_normal((69 + k, 63), dtype=np.float32)
        h[::7] *= 20
        if k == 0:
            h[:] = 0
        if k == 1:
            h[:] = np.sign(h)
        for profile in ("standard", "qm41"):
            if profile == "standard":
                state = {
                    "d": h[:, ::-1],
                    "x": h.T.astype("f2"),
                    "e": fq.bf16_bits(h),
                    "step": np.array(k, dtype="<i8"),
                }
                roles = {"d": 16, "x": 32, "e": 64, "step": 0}
            else:
                state = {
                    "d": fq.bf16_bits(h),
                    "x": fq.bf16_bits(h.T),
                    "e": fq.bf16_bits(h.ravel()[:4096].reshape(2, 16, 128)),
                    "t": fq.bf16_bits(h.ravel()[:4096].reshape(32, 128)),
                    "bias": h[:, 0],
                }
                roles = {"d": 16, "x": 32, "e": 64, "t": 128, "bias": 0}
            options = {"roles": roles, "profile": profile}
            plan = old.plan(state, **options)
            steps = [0, plan.anchor, plan.total, plan.total // 2, int(rng.integers(plan.total + 1))]
            for step in sorted(set(steps)):
                opts = dict(options, cap=plan.cost(step)[0])
                a = old.dumps(state, backend=before, **opts)
                b = fq.dumps(state, backend=after, **opts)
                require(a == b, f"default byte mismatch at {profile} case {k}, step {step}")
                with old.Reader(b, backend=before) as left, fq.Reader(a, backend=after) as right:
                    for key in left:
                        require(
                            left.tensor(key).tobytes() == right.tensor(key).tobytes(),
                            f"cross-read mismatch for {key} case {k}",
                        )
                digest.update(a)
                checks[profile] += 1
            alt = fq.dumps(state, adaptive=True, weights={"d": 1.0}, backend=after, **options)
            with old.Reader(alt, backend=before) as r:
                require(r.verify()["bytes"] == plan.cost(plan.anchor)[0], "adaptive size")
            checks["adaptive_read_by_v02"] += 1
    scientific = fq.encode_field(h, layers=(128, 64, 32), group_size=77, outliers=4, backend=after)
    with old.Reader(scientific, backend=before) as r:
        require(r.verify()["bytes"] == len(scientific), "v0.2 component read")
    return dict(checks, field_components=True, default_sha256=digest.hexdigest())


def packets(before, after, rng, batches):
    """Check full output bit patterns, including signed zero and wrap cases."""
    books = settings("qm41")
    totals = {}
    for d, (span, width, _) in TARIFF.items():
        q = int(books[str(d)]["q"])
        edges = (0, 1, q // 2 - 1, q // 2, q // 2 + 1, q - 1)
        rows = 2048
        total = rows * batches
        digest = sha256()
        table, beta, _ = _table(d)
        # A dot product spans multiple packets while staying an exact row.
        cols = 4096
        x = rng.standard_normal(cols, dtype=np.float32)
        rot = after._rotate(x)
        for batch in range(batches):
            p = rng.integers(0, 256, size=(rows, width), dtype=np.uint8)
            words = p[:, :-2].reshape(rows, -1, 16)
            # The canonical modulus fits in 127 bits. Rejection sampling
            # covers every legal word, including both sides of the seam.
            limit = np.frombuffer(q.to_bytes(16, "little"), dtype="<u8")
            bad = np.ones(words.shape[:-1], bool)
            while bad.any():
                count = int(bad.sum())
                draw = rng.integers(0, 256, size=(count, 16), dtype=np.uint8)
                draw[:, -1] &= 127
                words[bad] = draw
                lo, hi = draw.view("<u8").T
                rejected = (hi > limit[1]) | ((hi == limit[1]) & (lo >= limit[0]))
                bad[bad] = rejected
            for i, value in enumerate(edges):
                words[i, :, :] = np.frombuffer(value.to_bytes(16, "little"), "u1")
            # Force all 256 ordinary and 128 seam lookup keys in the long code.
            if d >= 64:
                words[6:262, :, 1] = np.arange(256, dtype="u1")[:, None]
                words[6:262, :, 15] = (np.arange(256, dtype="u1") % 128)[:, None]
            gains = rng.integers(0, 0x7C00, rows, dtype="<u2")
            gains[:6] = [0, 0x8000, 1, 0x3C00, 0x7BFF, 0x3C00]
            p[:, -2:] = gains.view("u1").reshape(rows, 2)
            data = p.tobytes()
            old = before.decode(data, d, books)
            new = after.decode(data, d, books)
            require(old.tobytes() == new.tobytes(), f"decode changed at d={d}, batch {batch}")
            digest.update(new.tobytes())
            outs = []
            for lib in (before, after):
                y = np.empty(rows * span // cols, dtype="<f4")
                rc = lib._lib.read35(
                    d, rows, cols, data, table.ctypes.data, beta, y.ctypes.data, rot.ctypes.data
                )
                require(rc == 0 and np.isfinite(y).all(), "invalid native contraction")
                outs.append(y.tobytes())
            require(outs[0] == outs[1], f"dot changed at d={d}, batch {batch}")
            actual = after.bind(data, d, (len(y), cols)) @ x
            require(outs[1] == actual.tobytes(), f"bound product changed at d={d}")
            digest.update(outs[1])
        totals[d] = {"packets": total, "values": total * span, "sha256": digest.hexdigest()}
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="trusted v0.2 checkout root")
    parser.add_argument("--baseline", type=Path, required=True, help="trusted v0.2 CPU library")
    parser.add_argument("--library", type=Path, required=True, help="trusted rebuilt library")
    parser.add_argument("--batches", type=int, default=24, help="sets of 2,048 packets per rate")
    a = parser.parse_args()
    if a.batches < 1:
        parser.error("use at least one batch per rate")
    old, native = load_baseline(a.source)
    before = native.Native(a.baseline)
    after = Native(a.library)
    require(after.fused, "rebuild --library")
    rng = np.random.default_rng(117113)
    report = {
        "versions": [old.__version__, fq.__version__],
        "archives": archives(old, before, after, rng),
        "decoded_and_multiplied": packets(before, after, rng, a.batches),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
