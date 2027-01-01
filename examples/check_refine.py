"""Cross-check short-code edits with a trusted, separate v0.2 checkout on CPU.

Two deterministic, synthetic files each have 2,780 packets. We prescribe a
reachable target on 61 packets to test the gain-only byte contract. These
inputs carry no scientific or task-level interpretation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import struct
from hashlib import sha256
from pathlib import Path

import numpy as np
from check_compat import load_baseline, require

import fuguequant as fq
from fuguequant import refine as rf


def sparse(old, backend, d):
    rng = np.random.default_rng(2461 + d)
    selection = {"x": rng.choice(2780, size=61, replace=False).tolist()}
    x = rng.standard_normal((2780, 256), dtype=np.float32)
    roles = {"x": d}
    original = old.dumps({"x": x}, roles=roles, backend=backend)
    view = rf.select(original, selection)
    goal = view.with_gains(view.gains * np.where(np.arange(61) % 2, 1.125, 0.875))
    obs = rng.standard_normal((3, view.count)) / np.sqrt(view.count)
    trial = rf.refit_gains(view, rf.Quadratic(goal.decode(), projections=obs))
    require(trial.accepted and trial.after == 0, "expected reachable FP16 target")
    edited = trial.selection.dumps(gains_only=True)
    require(edited == goal.dumps(), "fitted bytes do not match target")
    report = rf.verify_changes(original, edited, selection)
    require(report == trial.selection.receipt(), "mismatched audit")
    require(report["changed_packets"] == 61, "wrong number of edited packets")
    packet_bytes = 16 * (256 // d) + 2
    # Compute offsets from file length, independently of the selection and receipt.
    header = len(original) - 2780 * packet_bytes
    allowed = {header + (i + 1) * packet_bytes - j for i in selection["x"] for j in (1, 2)}
    diffs = set(np.flatnonzero(np.frombuffer(original, "u1") != np.frombuffer(edited, "u1")))
    require(diffs <= allowed and len(diffs) == report["changed_bytes"], "non-gain edit")
    with old.Reader(edited, backend=backend) as reader:
        require(reader.verify()["bytes"] == len(original), "size changed")
        values = reader.tensor("x")
    require(values.tobytes() == fq.unpack(edited)["x"].tobytes(), "cross-reader mismatch")
    changed = np.flatnonzero(np.any(values != fq.unpack(original)["x"], axis=1))
    require(sorted(changed) == sorted(selection["x"]), "readback differs outside gain set")
    return {
        "bytes": len(original),
        "header": header,
        "packets": 2780,
        "edited": 61,
        "changed_bytes": len(diffs),
        "preserved_words": 2780 * (256 // d),
        "source": report["source_sha256"],
        "edited_sha256": report["sha256"],
    }


def neighborhoods(old, backend, d):
    books = importlib.import_module(old.__name__ + ".layout").settings()
    decode = backend or importlib.import_module(old.__name__ + "._codec")
    q = int(books[str(d)]["q"])
    h = [0, 1, q - 1, q - 2, q // 2, q // 2 + 1, (2 * q) // 3, q // 7]
    words = b"".join(i.to_bytes(16, "little") for i in h) * (32 // d)
    digest = sha256()
    total = 0
    for gain in [0.0, 2.0**-24, 0.375, 1.1875, 65504.0]:
        packet = words + struct.pack("<e", gain)
        for unit in [False, True]:
            baseline = words + struct.pack("<e", 1.0 if unit else gain)
            original = decode.decode(baseline, d, books)
            for batch in rf.neighbor_batches(packet, d, unit_gain=unit, batch_words=7):
                for move in batch:
                    count = 1 + 2 * d
                    trial = np.repeat(np.frombuffer(baseline, "u1")[None, :], count, axis=0)
                    off = 16 * move.word
                    trial[:, off : off + 16] = move.codes
                    native = decode.decode(trial.tobytes(), d, books).reshape(count, 256)
                    expected = np.broadcast_to(original, (count, 256)).copy()
                    expected[:, move.positions] = move.values
                    require(
                        expected.tobytes() == native.tobytes(), "legacy decode does not match move"
                    )
                    delta = native[:, move.positions].astype("f8") - original[move.positions]
                    np.testing.assert_array_equal(delta, move.delta)
                    digest.update(native.tobytes())
                    total += count
    return {"trials_including_original": total, "fp32_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="trusted original v0.2 source root"
    )
    parser.add_argument("--baseline", type=Path, help="trusted original v0.2 native library")
    args = parser.parse_args()
    old, module = load_baseline(args.source)
    backend = module.Native(args.baseline) if args.baseline else None
    results = {
        d: {"neighbors": neighborhoods(old, backend, d), "gains": sparse(old, backend, d)}
        for d in (16, 32)
    }
    print(
        json.dumps(
            {
                "baseline": old.__version__,
                "native": bool(backend),
                "version": fq.__version__,
                "cases": results,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
