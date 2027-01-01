"""Synthetic heat fields on a rectangle. Write a self-contained JSON summary.

Requires NumPy and FugueQuant 0.4.0.
Use --with-scipy to add a plain versus Dirichlet-transform pair.
All archives are generated and checked inside a temporary directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from fqsci import Field, inspect, scaled
from fqsci.combined import gradient_laplacian_at
from fqsci.grid_queries import gradient_at, laplacian_at

LEVELS = (64, 32, 16)
POLICIES = ("full", "checked", "selected")
LABELS = ("gradient", "laplacian")
TOL = 5e-13
# Name, shape (ny,nx), spacing (dy,dx) in metres, edge rules, encodings.
BASE = (
    ("periodic_coarse", (16, 24), (1 / 4, 1 / 8), ("periodic", "periodic"), ("plain",)),
    ("periodic_fine", (32, 48), (1 / 8, 1 / 16), ("periodic", "periodic"), ("plain",)),
    ("insulated_ends", (21, 33), (1 / 8, 1 / 4), ("reflect", "zero"), ("plain",)),
)
EXTRA = ("fixed_ends", (15, 23), (3 / 8, 1 / 8), ("zero", "zero"), ("plain", "dirichlet"))


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def norm(a):
    return float(np.linalg.norm(np.ravel(a)))


def error(value, reference):
    delta = norm(value - reference)
    denominator = norm(reference)
    if denominator == 0:
        require(delta == 0, "nonzero result for a zero reference")
        return 0.0
    return delta / denominator


def same(a, b):
    require(a.shape == b.shape and a.dtype == b.dtype == np.float64, "shape or dtype")
    require(not np.ma.isMaskedArray(a) and not np.ma.isMaskedArray(b), "unexpected mask")
    require(np.isfinite(a).all() and a.tobytes() == b.tobytes(), "unequal outputs")


def wave(n, h, mode, axis):
    """Return a sinusoid, its derivative in phase and its wavenumber."""
    x = np.arange(n) * h
    harmonic = axis + 1
    if mode == "periodic":
        k = 2 * np.pi * harmonic / (n * h)
        t = k * x
        if axis == 1:
            return np.cos(t), -np.sin(t), k
    elif mode == "reflect":
        k = np.pi * harmonic / ((n - 1) * h)
        return np.cos(k * x), -np.sin(k * x), k
    else:
        k = np.pi * harmonic / ((n + 1) * h)
        t = k * (x + h)
    return np.sin(t), np.cos(t), k


def temperature(shape, spacing, edge):
    f, df, ky = wave(shape[0], spacing[0], edge[0], 0)
    g, dg, kx = wave(shape[1], spacing[1], edge[1], 1)
    u = 2 * np.outer(f, g)
    grad = np.stack((2 * ky * np.outer(df, g), 2 * kx * np.outer(f, dg)), axis=-1)
    lap = -(ky * ky + kx * kx) * u
    # Independent, exact-in-real-arithmetic eigenmodes of the centered stencil.
    k = np.array((ky, kx))
    theta = k * spacing
    grad_h = grad * (np.sin(theta) / theta)
    lap_h = -np.sum((2 * np.sin(theta / 2) / spacing) ** 2) * u
    return u, (grad, lap), (grad_h, lap_h)


def discrete(u, spacing, edge):
    """Whole-array reference using explicit ghost rows or columns."""
    grad = []
    lap = np.zeros_like(u)
    modes = {"periodic": "wrap", "zero": "constant", "reflect": "reflect"}
    for i, (h, bc) in enumerate(zip(spacing, edge)):
        x = np.moveaxis(u, i, 0)
        pad = np.pad(x, ((1, 1), (0, 0)), mode=modes[bc])
        low, high = pad[:-2], pad[2:]
        grad.append(np.moveaxis((high - low) / (2 * h), 0, i))
        lap += np.moveaxis(((low - x) + (high - x)) / (h * h), 0, i)
    return np.stack(grad, axis=-1), lap


def queries(path, points, coords, edge, mode):
    """The file has just been fully verified and stays private and immutable."""
    result = None
    routes = {}
    for policy in POLICIES:
        options = {
            "boundary": edge,
            "unit": "m",
            "validation": policy,
            "return_coordinates": True,
        }
        report = {}
        gg, ll, xy = gradient_laplacian_at(path, points, report=report, **options)
        g, gxy = gradient_at(path, points, **options)
        l, lxy = laplacian_at(path, points, **options)
        for a, b in ((gg, g), (ll, l), (xy, coords), (gxy, coords), (lxy, coords)):
            same(a, b)
        if result is None:
            result = gg, ll
        else:
            same(gg, result[0])
            same(ll, result[1])
        route = report["route"]
        require(
            route == ("selected" if policy == "selected" and mode == "plain" else "full"),
            "unexpected validation route",
        )
        routes[policy] = report["reason"]
    return result, routes


def measure(analytic, raw, decoded, returned):
    # The vectors telescope. Their relative norms have different denominators.
    residual = (returned - analytic) - ((raw - analytic) + (decoded - raw) + (returned - decoded))
    require(
        norm(residual) <= TOL * max(map(norm, (analytic, raw, decoded, returned))), "error split"
    )
    rel = {
        "analytic_total": error(returned, analytic),
        "discretization": error(raw, analytic),
        "compression": error(decoded, raw),
        "implementation": error(returned, decoded),
    }
    require(rel["implementation"] <= TOL, "query disagrees with decoded stencil")
    return rel


def archive(path, field, level, mode, spacing):
    args = {"mode": mode}
    if mode == "dirichlet":
        args["spacing"] = spacing
    plan = scaled.prepare(field, **args).plan(level)
    data = scaled.dumps(field, level=level, **args)
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    blob = path.read_bytes()
    ledger, desc, _ = inspect(blob, expected_sha256=digest)
    split = ledger["split"]
    total = path.stat().st_size
    require(
        plan["bytes"] == ledger["bytes"] == len(data) == sum(split.values()) == total,
        "archive bill",
    )
    require(plan["split"] == split and split["raw"] == len(desc), "descriptor accounting")
    require(set(ledger["by_level"]) == {"0", str(level)}, "wrong tier")
    decoded = scaled.loads(blob, expected_sha256=digest)
    require(decoded.attrs == field.attrs, "unexpected physical metadata")
    return decoded.values, {"sha256": digest, "file_bytes": total, "split": split}


def rejected(call, expected):
    try:
        call()
    except expected:
        return True
    raise AssertionError("invalid request unexpectedly accepted")


def guards(path, field):
    return {
        "step_boolean": rejected(
            lambda: scaled.prepare(field, mode="dirichlet", spacing=(True, 1.0)), TypeError
        ),
        "step_overflow": rejected(
            lambda: scaled.prepare(field, mode="dirichlet", spacing=(1.5e160, 1.0)), ValueError
        ),
        "unit_conflict": rejected(lambda: gradient_at(path, [1, 1], unit="cm"), ValueError),
        "boundary_conflict": rejected(
            lambda: laplacian_at(path, [1, 1], boundary="zero"), ValueError
        ),
    }


def demo(with_scipy=False):
    versions = {p: version(p) for p in ("numpy", "fuguequant")}
    if with_scipy:
        versions["scipy"] = version("scipy")
    rows = []
    cases = {}
    checks = {}
    grid_errors = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "temperature.fq"
        for name, shape, h, edge, modes in BASE + ((EXTRA,) if with_scipy else ()):
            u, analytic, symbols = temperature(shape, h, edge)
            raw = discrete(u, h, edge)
            grid_errors[name] = {k: error(a, b) for k, a, b in zip(LABELS, raw, analytic)}
            symbol_errors = {k: error(a, b) for k, a, b in zip(LABELS, raw, symbols)}
            require(max(symbol_errors.values()) <= TOL, "boundary or symbol mismatch")
            points = np.moveaxis(np.indices(shape), 0, -1)
            coords = points * h
            ny, nx = shape
            subset = np.array([[ny - 1, nx - 1], [0, 0], [0, nx // 2], [ny // 2, nx // 2], [0, 0]])
            field = Field(
                u,
                attrs={
                    "dimensions": ["y", "x"],
                    "axis_units": {"y": "m", "x": "m"},
                    "spacing": list(h),
                    "boundary": list(edge),
                    "unit": "K",
                },
            )
            cases[name] = {
                "shape": shape,
                "spacing_m": h,
                "boundary": edge,
                "raw_payload_bytes": u.nbytes,
                "discrete_symbol_error": symbol_errors,
            }
            for mode in modes:
                for level in LEVELS:
                    y, receipt = archive(path, field, level, mode, h)
                    decoded = discrete(y, h, edge)
                    both, routes = queries(path, points, coords, edge, mode)
                    local, _ = queries(path, subset, subset * h, edge, mode)
                    for a, b in zip(local, both):
                        same(a, b[tuple(subset.T)])
                    row = dict(
                        case=name,
                        mode=mode,
                        level=level,
                        **receipt,
                        route_reasons=routes,
                        field_relative_l2=error(y, u),
                    )
                    for j, label in enumerate(LABELS):
                        row[label] = measure(analytic[j], raw[j], decoded[j], both[j])
                    if not checks:
                        checks = guards(path, field)
                    rows.append(row)
    order = {
        k: math.log2(grid_errors["periodic_coarse"][k] / grid_errors["periodic_fine"][k])
        for k in LABELS
    }
    require(all(1.8 <= p <= 2.2 for p in order.values()), "periodic refinement")
    require(len(rows) == (15 if with_scipy else 9), "missing case")
    return {
        "example": "manufactured_temperature_v1",
        "versions": versions,
        "units": {"field": "K", "gradient": "K/m", "laplacian": "K/m^2"},
        "errors": "relative L2 over all nodes, gradient components stacked",
        "cases": cases,
        "periodic_observed_order": order,
        "arithmetic_tolerance": TOL,
        "guards": checks,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-scipy", action="store_true", help="include the Dirichlet transform")
    parser.add_argument("--output", type=Path, help="write a new UTF-8 JSON file instead of stdout")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("output file already exists")
    text = json.dumps(demo(args.with_scipy), allow_nan=False, indent=2, sort_keys=True)
    if args.output is None:
        print(text)
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as dst:
            dst.write(text + "\n")
