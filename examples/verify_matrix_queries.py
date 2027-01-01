"""Offline acceptance check for matrix_queries.py. No datasets or model files."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import matrix_queries as demo
import numpy as np

import fqsci
import fuguequant
from fqsci.coalesced import matmul


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12, equal_nan=False)


def second_difference(x):
    """Zero boundary conditions supplied without forming the dense operator."""
    y = 2.0 * x
    y[1:] -= x[:-1]
    y[:-1] -= x[1:]
    return y


def check_source(name, a, q, lam):
    n = len(q)
    near(q.conj().T @ q, np.eye(3))
    if name in ("green", "phase_green"):
        phases = (1j ** (np.arange(n) % 4)) if name == "phase_green" else np.ones(n)
        near(second_difference(phases.conj()[:, None] * a * phases[None, :]), np.eye(n))
        near(a, a.conj().T)
    else:
        require(a.nnz == 3 * n - 2 and (a != a.T).nnz == 0, "source CSR structure")
        near(a.diagonal(), 2.0)
        near(a.diagonal(1), -1.0)
        near(a @ q, second_difference(q))
    # The tiny low-frequency eigenvalue is checked in absolute arithmetic.
    near(a @ q, q * lam)


def check_bytes(path, row, positions):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == row["sha256"], "wrong file digest")
    # Physical v0.3.0 packet sizes, including two gain bytes in every packet.
    d = row["level"]
    unit, width = {16: (256, 258), 32: (256, 130), 64: (1024, 258)}[d]
    with fuguequant.Reader(raw) as reader:
        header = reader.layout.header_length
        descriptor = reader.tensor(fqsci.META, native=True).nbytes
        runs = reader.runs[fqsci.DATA]
        require(all(r.d == d for r in runs), "unexpected packet level")
        require(sum(r.n for r in runs) == positions, "stored coordinate count")
        packets = sum((r.n + unit - 1) // unit for r in runs)
    bill = {
        "header": header,
        "raw": descriptor,
        "scales": packets * 2,
        "code": packets * (width - 2),
    }
    require(row["split"] == bill, "packet, metadata or header charge")
    require(row["bytes"] == len(raw) == sum(bill.values()), "file size")
    return raw


def check_queries(raw, path, a, q, row, b):
    n = len(q)
    # Resolve -1 to its positive row id independently of the query's parser.
    ids = np.array([n - 1, 1, n // 2, 1, 0, n // 4, n - 1])
    requested = [-1, 1, n // 2, 1, 0, n // 4, -1]
    args = (
        (raw, "checked", None, None),
        (raw, "selected", requested, None),
        (path, "selected", requested, row["sha256"]),
    )
    for i, (source, policy, rows, pin) in enumerate(args):
        meta = {}
        result = matmul(source, q, rows=rows, validation=policy, expected_sha256=pin, report=meta)
        require(meta["digest_checked"] == (i == 2), "pinned status")
        require(meta["route"] + "/" + meta["reason"] == row["routes"][i], "routing ledger")
        if i:
            np.testing.assert_array_equal(result[[0, 1]], result[[6, 3]])
        decoded = (b if i == 0 else b[ids]) @ q
        original = (a if i == 0 else a[ids]) @ q
        require(result.dtype == decoded.dtype and result.shape == decoded.shape, "shape/dtype")
        require(row["decoded_exact"][i] == (decoded.tobytes() == result.tobytes()), "bit ledger")
        for label, ref in (("decoded_rel", decoded), ("source_rel", original)):
            ratio = np.sqrt(np.sum(abs(result - ref) ** 2) / np.sum(abs(ref) ** 2))
            near(row[label][i], ratio)
        require(row["decoded_rel"][i] <= 2e-12, "decoded product discrepancy")
    bad = ("1" if row["sha256"][0] == "0" else "0") + row["sha256"][1:]
    try:
        matmul(path, q, rows=requested, validation="selected", expected_sha256=bad)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong digest accepted")


def check_spectrum(a, b, q, lam, row):
    delta = row["delta_upper"]
    # Recompute the bound with row and column sums, separately from the example.
    diff = b - a
    if getattr(a, "format", None) == "csr":
        from scipy.linalg import eigvalsh_tridiagonal

        delta_check = np.sqrt(
            np.max(np.bincount(diff.tocoo().row, weights=abs(diff.data), minlength=len(q)))
            * np.max(np.bincount(diff.indices, weights=abs(diff.data), minlength=len(q)))
        )
        ii, jj = b.nonzero()
        require(np.all(abs(ii - jj) <= 1), "tridiagonal support")
        skew = np.sqrt((b - b.T).power(2).sum() / b.power(2).sum())
        h = (b + b.T) * 0.5
        diag, off = h.diagonal(), h.diagonal(1)
        lo = eigvalsh_tridiagonal(diag, off, select="i", select_range=(0, 0))[0]
    else:
        delta_check = np.sqrt(np.linalg.norm(diff, ord=1) * np.linalg.norm(diff, ord=np.inf))
        skew = np.sqrt(np.sum(abs(b - b.conj().T) ** 2) / np.sum(abs(b) ** 2))
        lo = np.linalg.eigvalsh((b + b.conj().T) / 2)[0]
    near(delta, delta_check)
    near(skew, row["skew_rel_fro"])
    rays, residuals = [], []
    for vec, energy in zip(q.T, lam):
        y = b @ vec
        rayleigh = np.vdot(vec, y) / np.vdot(vec, vec)
        rays.append(rayleigh)
        residuals.append(np.linalg.norm(y - energy * vec) / (energy * np.linalg.norm(vec)))
        require(
            np.linalg.norm((b - a) @ vec) <= delta * np.linalg.norm(vec) + 2e-12,
            "spectral error upper bound",
        )
    near(row["residual_rel"], residuals)
    near(row["rayleigh_rel_error"], abs(np.asarray(rays) - lam) / lam)
    near(row["min_probe_real_rayleigh"], np.real(rays).min())
    near(row["hermitian_part_min_lower"], lam.min() - delta)
    require(
        lam.min() - delta - 2e-12 <= lo <= np.real(rays).min() + 2e-12,
        "Hermitian part outside bounds",
    )
    require(row["modes_above_1pct"] == sum(v > 0.01 for v in residuals), "mode count")
    return float(lo)


def verify(directory, with_sparse, compare=None):
    data = demo.run(directory, with_sparse=with_sparse)
    if compare is not None:
        require(json.loads(compare.read_text(encoding="utf-8-sig")) == data, "saved JSON drift")
    src = list(demo.examples(with_sparse))
    require(len(src) == len(data["cases"]) in (2, 4), "case count")
    if data["csr"].startswith("scipy "):
        require(len(src) == 4, "missing CSR")
    results = {
        "csr": data["csr"],
        "files": 0,
        "queries": 0,
        "exact": 0,
        "bad_pins_rejected": 0,
        "levels": [16, 32, 64],
        "numeric_hermitian_min": {},
        "modes_above_1pct": 0,
    }
    for (name, a, mode, q, lam), case in zip(src, data["cases"]):
        n = len(q)
        check_source(name, a, q, lam)
        require(case["name"] == name and case["mode"] == mode, "case")
        require(case["modes"] == [1, 5, n] and case["n"] == n, "mode indices")
        require(case["dtype"] == str(a.dtype), "field precision")
        near(case["source_eigenvalues"], lam)
        require([r["level"] for r in case["levels"]] == results["levels"], "levels")
        require(case["rows"] == [-1, 1, n // 2, 1, 0, n // 4, -1], "row order")
        positions = {
            "laplace": 3 * n - 2,
            "laplace_symmetric": n - 1,
            "green": n * n,
            "phase_green": 2 * n * n,
        }[name]
        minima = results["numeric_hermitian_min"][name] = []
        for row in case["levels"]:
            path = directory / f"{name}-{row['level']}.fq"
            raw = check_bytes(path, row, positions)
            b = fqsci.loads(raw).values
            route = "full/transform" if mode == "symmetric" else "selected/direct"
            require(row["pinned"] and row["routes"] == ["full/single-pass", route, route], "route")
            check_queries(raw, path, a, q, row, b)
            minima.append(check_spectrum(a, b, q, lam, row))
            results["files"] += 1
            results["queries"] += 3
            results["bad_pins_rejected"] += 1
            results["exact"] += sum(row["decoded_exact"])
            results["modes_above_1pct"] += row["modes_above_1pct"]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numpy-only", action="store_true")
    parser.add_argument("--compare", type=Path, help="strict replay of a same-environment report")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        summary = verify(Path(temp), not args.numpy_only, args.compare)
    print(json.dumps(summary, indent=2, allow_nan=False))
