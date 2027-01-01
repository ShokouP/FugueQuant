"""Offline sine-mode diagnostics for dense and optional CSR scientific fields.

Run with python matrix_queries.py or add --numpy-only to skip SciPy.
All archives are generated locally and removed when the example exits.
"""

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fqsci
from fqsci.coalesced import matmul

LEVELS = (16, 32, 64)


def sine_modes(n):
    """Three unit eigenvectors of the Dirichlet second difference and their eigenvalues."""
    j = np.arange(1, n + 1)
    t = j * (np.pi / (n + 1))
    # Avoid evaluating sin very close to a large multiple of pi.
    high = np.where(j % 2 == 1, 1.0, -1.0) * np.sin(t)
    q = np.column_stack((np.sin(t), np.sin(5 * t), high)) * np.sqrt(2.0 / (n + 1))
    k = np.array([1, 5, n])
    return q, 4.0 * np.sin(k * np.pi / (2 * (n + 1))) ** 2


def examples(with_sparse=True):
    n = 65
    q, lam = sine_modes(n)
    i = np.arange(1, n + 1)
    green = np.minimum.outer(i, i) * (n + 1 - np.maximum.outer(i, i)) / (n + 1)
    yield "green", green, "plain", q, 1.0 / lam

    phase = np.array([1, 1j, -1, -1j])[np.arange(n) % 4]
    twisted = phase[:, None] * green * phase.conj()[None, :]
    yield "phase_green", twisted, "plain", phase[:, None] * q, 1.0 / lam

    if with_sparse:
        try:
            from scipy.sparse import diags
        except ModuleNotFoundError as exc:
            if exc.name != "scipy":
                raise
            return
        n = 1537
        q, lam = sine_modes(n)
        laplace = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr", dtype=np.float64)
        yield "laplace", laplace, "plain", q, lam
        yield "laplace_symmetric", laplace, "symmetric", q, lam


def relative(y, ref):
    """All references in these fixtures have strictly positive norm."""
    denominator = np.linalg.norm(ref)
    if not denominator > 0:
        raise ValueError("relative error requires a nonzero reference")
    return float(np.linalg.norm(y - ref) / denominator)


def same_bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def coefficients(a):
    return a.data if getattr(a, "format", None) == "csr" else a


def diagnostics(a, b, q, lam, y):
    """Source A is Hermitian. Decoded B need not be."""
    e = abs(b - a)
    delta = float(np.sqrt(e.sum(axis=0).max() * e.sum(axis=1).max()))
    skew = np.linalg.norm(coefficients(b - b.conj().T)) / np.linalg.norm(coefficients(b))
    # Use the Hermitian inner product only to form the Rayleigh quotient.
    ray = (q.conj() * y).sum(axis=0) / (q.conj() * q).sum(axis=0)
    residual = np.linalg.norm(y - q * lam, axis=0) / (np.linalg.norm(q, axis=0) * lam)
    return {
        "residual_rel": residual.tolist(),
        "rayleigh_rel_error": (abs(ray - lam) / lam).tolist(),
        "min_probe_real_rayleigh": float(ray.real.min()),
        "skew_rel_fro": float(skew),
        "delta_upper": delta,
        "hermitian_part_min_lower": float(lam.min() - delta),
        "modes_above_1pct": int((residual > 0.01).sum()),
    }


def evaluate(path, a, mode, q, lam, rows, level):
    """Write one charged file. Selected queries refer to the same immutable bytes."""
    blob = fqsci.dumps(a, level=level, mode=mode)
    digest = sha256(blob).hexdigest()
    with path.open("xb") as output:
        output.write(blob)

    # First validate the whole archive. Never use unpinned partial reads on changing inputs.
    checked, selected, pinned = {}, {}, {}
    y = matmul(blob, q, validation="checked", report=checked)
    part = matmul(blob, q, rows=rows, validation="selected", report=selected)
    # A trusted expected digest scans all file bytes, even when arithmetic uses few rows.
    pinned_part = matmul(
        path, q, rows=rows, validation="selected", expected_sha256=digest, report=pinned
    )

    # Full reference work belongs to the demonstration, not to the partial operation.
    b = fqsci.loads(blob).values
    ledger = fqsci.inspect(blob)[0]
    if ledger["bytes"] != path.stat().st_size or sum(ledger["split"].values()) != len(blob):
        raise ValueError("archive accounting mismatch")
    got = (y, part, pinned_part)
    decoded_rows, original_rows = b[rows] @ q, a[rows] @ q
    decoded = (b @ q, decoded_rows, decoded_rows)
    source = (a @ q, original_rows, original_rows)
    return {
        "level": level,
        "bytes": len(blob),
        "split": ledger["split"],
        "sha256": digest,
        "routes": [r["route"] + "/" + r["reason"] for r in (checked, selected, pinned)],
        "pinned": pinned["digest_checked"],
        "decoded_exact": [same_bits(val, ref) for val, ref in zip(got, decoded)],
        "decoded_rel": [relative(val, ref) for val, ref in zip(got, decoded)],
        "source_rel": [relative(val, ref) for val, ref in zip(got, source)],
        **diagnostics(a, b, q, lam, y),
    }


def run(directory, with_sparse=True):
    result = {
        "fuguequant": version("fuguequant"),
        "numpy": np.__version__,
        "query_order": ["checked_all", "selected_rows", "selected_rows_with_sha256"],
        "csr": "unavailable" if with_sparse else "disabled",
        "cases": [],
    }
    for name, a, mode, q, lam in examples(with_sparse):
        n = a.shape[0]
        rows = [-1, 1, n // 2, 1, 0, n // 4, -1]
        if getattr(a, "format", None) == "csr":
            result["csr"] = "scipy " + version("scipy")
        result["cases"].append(
            {
                "name": name,
                "mode": mode,
                "n": n,
                "dtype": str(a.dtype),
                "rows": rows,
                "modes": [1, 5, n],
                "source_eigenvalues": lam.tolist(),
                "levels": [
                    evaluate(directory / f"{name}-{d}.fq", a, mode, q, lam, rows, d) for d in LEVELS
                ],
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numpy-only", action="store_true", help="skip optional CSR examples")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        summary = run(Path(temp), with_sparse=not args.numpy_only)
    print(json.dumps(summary, allow_nan=False, separators=(",", ":")))
