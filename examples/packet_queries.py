"""Check four progressive tiers, overlapping ranges and two byte schedules offline."""

import json
import tempfile
from pathlib import Path

from fuguequant import __version__


def example(dest):
    import numpy as np

    import fuguequant as fq
    from fuguequant import intervals, progressive

    print("FugueQuant", __version__)
    rng = np.random.default_rng(109)
    x = rng.normal(size=(48, 64)).astype("<f4")
    probes = rng.normal(size=(8, x.shape[1]))
    pieces = [(41, 87), (7, 53), (41, 87), (2900, 2940), (100, 100)]
    plan = intervals.IntervalPlan(x.size, pieces)
    for d in (16, 32, 64, 128):
        blob = fq.encode_field(x, layers=(d,), group_size=97, outliers=7)
        p = dest / f"sample{d}.fq"
        p.write_bytes(blob)
        with fq.FieldReader(p) as rd:
            got = plan.field(rd)
            y = progressive.field_products(rd, probes)
        with fq.FieldReader(p) as old:
            ref = np.stack([old.matvec(v) for v in probes])
            data = old.read().ravel()
        for (a, b), q in zip(pieces, got, strict=True):
            assert np.array_equal(q, data[a:b])
        assert not np.shares_memory(got[0], got[2])
        assert y.tobytes() == ref.tobytes() and y.dtype == ref.dtype and y.shape == ref.shape
        truth = probes @ x.T
        print(
            json.dumps(
                {
                    "d": d,
                    "file_bytes": p.stat().st_size,
                    "distinct": plan.covered,
                    "requested": sum(b - a for a, b in pieces),
                    "vectors": len(y),
                    "ref_bits_equal": True,
                    "relative_to_uncompressed": float(
                        np.linalg.norm(y - truth) / np.linalg.norm(truth)
                    ),
                }
            )
        )


def budgets(fq):
    import numpy as np

    from fuguequant.archive import plan
    from fuguequant.batch import iter_budgets, read_ranges

    rng = np.random.default_rng(85)
    arr = rng.standard_normal((31, 128)).astype("f4")
    for fmt, values, rule in [("standard", arr, 32), ("qm41", fq.bf16_bits(arr), 128)]:
        state = {"field": values}
        roles = {"field": rule}
        layout = plan(state, roles=roles, profile=fmt)
        limits = [layout.cost(i) for i in range(layout.total + 1)]
        actual = []
        for (cap, h), (blob, stats) in zip(
            limits, iter_budgets(state, limits, roles=roles, profile=fmt), strict=True
        ):
            if len(blob) > cap or blob != fq.dumps(
                state, roles=roles, profile=fmt, cap=cap, field_cap=h
            ):
                raise AssertionError("unexpected archive")
            spans = [(2, 192), (3, 197), (198, 198), (200, 270), (2, 192)]
            with fq.Reader(blob) as r:
                pieces = read_ranges(r, "field", spans)
                for value, (a, b) in zip(pieces, spans, strict=True):
                    ref = r.read("field", a, b - a)
                    if (
                        value.shape != ref.shape
                        or value.dtype != ref.dtype
                        or value.tobytes() != ref.tobytes()
                    ):
                        raise AssertionError("different range")
            actual.append(len(blob))
        print(
            json.dumps(
                {
                    "layout": fmt,
                    "exact_archives": len(actual),
                    "bytes": actual,
                    "cached": stats["hits"],
                }
            )
        )


if __name__ == "__main__":
    import fuguequant

    if not __debug__:
        raise RuntimeError("Run the checks without -O")
    with tempfile.TemporaryDirectory() as folder:
        example(Path(folder))
    budgets(fuguequant)
