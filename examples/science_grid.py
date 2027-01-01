"""An offline archive you can reconstruct from the bytes alone. No downloads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import fqsci


def demo(output=None):
    y, x = np.mgrid[:48, :64]
    a = np.maximum(0.0, np.sin(x / 7.0) + np.cos(y / 5.0) - 0.45)
    source = fqsci.Field(
        a,
        {"dimensions": ["row", "column"], "unit": "example"},
        {"row": np.arange(48, dtype="<i4"), "column": np.arange(64, dtype="<i4")},
    )
    base = fqsci.prepare(source)
    wet = fqsci.prepare(source, mode="wet")
    cap = base.plan(level=16)["bytes"]
    report = {"cap": cap, "example": "nonnegative grid", "input_values_bytes": a.nbytes}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    for label, prepared in [("plain", base), ("wet", wet)]:
        plan = prepared.plan(level=16, cap=cap)
        if not plan["fits"]:
            raise RuntimeError("example cap not feasible")
        raw = prepared.dumps(level=16, cap=cap)
        digest = hashlib.sha256(raw).hexdigest()
        if output is not None:
            path = output / (label + ".fq")
            path.write_bytes(raw)
            raw = path.read_bytes()
        receipt, meta, residual = fqsci.inspect(raw, expected_sha256=digest)
        if residual.size != prepared.components:
            raise ValueError("unexpected number of real components")
        product = fqsci.loads(raw, expected_sha256=digest)
        if (
            len(raw) != plan["bytes"]
            or sum(receipt["split"].values()) != len(raw)
            or len(meta) != receipt["split"]["raw"]
            or len(raw) > cap
        ):
            raise ValueError("archive size mismatch")
        if product.attrs != source.attrs:
            raise ValueError("unit changed")
        for k in source.aux:
            np.testing.assert_array_equal(product.aux[k], source.aux[k])
        z = product.values
        record = {
            "bytes": len(raw),
            "sha256": digest,
            "split": receipt["split"],
            "sum_relative_error": float(abs(a.sum() - z.sum()) / a.sum()),
            "lost_support": int(np.count_nonzero((a > 0) != (z > 0))),
            "negative": int(np.count_nonzero(z < 0)),
            "relative_l2": float(np.linalg.norm(a - z) / np.linalg.norm(a)),
        }
        if label == "wet" and (record["negative"] or record["lost_support"]):
            raise ValueError("support changed")
        report[label] = record
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="a NEW directory for both .fq files"
    )
    print(json.dumps(demo(parser.parse_args().output), indent=2))
