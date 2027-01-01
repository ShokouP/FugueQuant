"""Check one report and, optionally, the three stored Dirichlet right-hand sides."""

import argparse
import json
import math
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def symbol(spacing):
    # Periodic sine/cosine products have equal sampled L2 factors.
    k = (2 * math.pi / 4, 4 * math.pi / 3)
    a = [math.sin(t * h) / h for t, h in zip(k, spacing)]
    b = [(2 * math.sin(t * h / 2) / h) ** 2 for t, h in zip(k, spacing)]
    return {
        "gradient": math.dist(a, k) / math.hypot(*k),
        "laplacian": abs(1 - sum(b) / sum(t * t for t in k)),
    }


def check_rhs(row):
    # Rebuild this single manufactured input to inspect the pre-inversion field.
    import numpy as np

    from fqsci import Field, inspect, reconstruct, scaled

    h = (3 / 8, 1 / 8)
    y = np.arange(15) * h[0]
    x = np.arange(23) * h[1]
    f = np.sin((np.pi / (16 * h[0])) * (y + h[0]))
    g = np.sin((2 * np.pi / (24 * h[1])) * (x + h[1]))
    t = Field(
        2 * np.outer(f, g),
        attrs={
            "dimensions": ["y", "x"],
            "axis_units": {"y": "m", "x": "m"},
            "spacing": list(h),
            "boundary": ["zero", "zero"],
            "unit": "K",
        },
    )
    data = scaled.dumps(t, level=row["level"], mode="dirichlet", spacing=h)
    _, side, stream = inspect(data, expected_sha256=row["sha256"])
    rhs = reconstruct(side, stream).values
    decoded = scaled.loads(data).values

    # Compute -Delta with consecutive one-step differences, not a point query.
    def negative_lap(u):
        y2 = np.diff(np.pad(u, ((1, 1), (0, 0))), n=2, axis=0)
        x2 = np.diff(np.pad(u, ((0, 0), (1, 1))), n=2, axis=1)
        return -(y2 / h[0] ** 2 + x2 / h[1] ** 2)

    target = negative_lap(t.values)
    inverse_error = float(np.linalg.norm(negative_lap(decoded) - rhs) / np.linalg.norm(rhs))
    storage_error = float(np.linalg.norm(target - rhs) / np.linalg.norm(target))
    require(inverse_error <= 5e-13, "Dirichlet inverse residual")
    require(abs(storage_error - row["laplacian"]["compression"]) <= 5e-13, "stored RHS error")
    return inverse_error


def verify(report, rhs):
    expected = [(k, "plain") for k in ("periodic_coarse", "periodic_fine", "insulated_ends")]
    if "fixed_ends" in report["cases"]:
        expected.extend((("fixed_ends", "plain"), ("fixed_ends", "dirichlet")))
    rows = report["rows"]
    keys = [(r["case"], r["mode"], r["level"]) for r in rows]
    require(keys == [(k, m, d) for k, m in expected for d in (64, 32, 16)], "missing or extra row")
    require(all(report["guards"].values()), "input guard")
    inverse = []
    for row in rows:
        field = report["cases"][row["case"]]
        require(sum(row["split"].values()) == row["file_bytes"], "byte ledger")
        require(8 * math.prod(field["shape"]) == field["raw_payload_bytes"], "payload")
        for key in ("gradient", "laplacian"):
            values = row[key]
            require(all(math.isfinite(v) and v >= 0 for v in values.values()), "invalid metric")
            require(values["implementation"] <= 5e-13, "decoded result mismatch")
            if row["case"].startswith("periodic_"):
                target = symbol(field["spacing_m"])[key]
                require(abs(target - values["discretization"]) <= 5e-13, "periodic reference")
        if rhs and row["mode"] == "dirichlet":
            inverse.append(check_rhs(row))
    if rhs:
        require(len(inverse) == 3, "use --rhs with the extended report")
    return {
        "rows": len(rows),
        "complete_bytes": sum(r["file_bytes"] for r in rows),
        "max_implementation_error": max(
            r[k]["implementation"] for r in rows for k in ("gradient", "laplacian")
        ),
        "dirichlet_inverse_relative_l2": inverse,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--rhs",
        action="store_true",
        help="regenerate the transformed rows in the same environment",
    )
    flags = parser.parse_args()
    print(
        json.dumps(
            verify(json.loads(flags.report.read_text(encoding="utf-8")), flags.rhs),
            allow_nan=False,
            sort_keys=True,
        )
    )
