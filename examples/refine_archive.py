"""Offline example: steer a global moment, then gate a nonlinear observable on readback.

Run from a checkout with fuguequant installed. Use --directory NEW_PATH to
retain the inputs for the command line tutorial. Requires only NumPy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant import refine as rf


def run(root):
    seed = np.random.default_rng(110)
    shape = (32, 40)
    rows, cols = np.indices(shape, dtype="f8")
    source = (
        np.exp(-((rows - 14) ** 2 + (cols - 17) ** 2) / 80) + seed.normal(0, 0.015, size=shape)
    ).astype("f4")
    src = {"field": source, "grid_id": np.arange(5, dtype="i4")}
    path = root / "base.fq"
    base = fq.pack(src, path, roles={"field": 32, "grid_id": 0})
    packets = {"field": [1, 2, 3]}
    (root / "packets.json").write_text(json.dumps(packets) + "\n", encoding="utf8")
    view = rf.select(path, packets, expected_sha256=base["sha256"])
    target = view.take(src)
    projections = np.stack([np.ones(shape), (cols - 19.5) / 20, (rows - 15.5) / 16])
    with fq.Reader(path) as f:
        fixed = f.tensor("field").astype("f8")
    # Cells outside the selection stay at the original DECODED values.
    # Their residual contributes to the right hand side of each global constraint.
    p = np.stack([view.take({"field": row}) for row in projections])
    offset = np.einsum("ijk,jk->i", projections, source - fixed)
    totals = offset + p @ view.decode()
    np.savez(root / "goals.npz", target=target, projections=p, totals=totals)
    np.savez(root / "gains.npz", gains=view.gains)
    loss = rf.Quadratic(target, projections=p, totals=totals)
    gain = rf.refit_gains(view, loss)
    only = root / "gains.fq"
    rec = gain.selection.write(only, gains_only=True)
    if rf.verify_changes(path, only, packets) != rec:
        raise RuntimeError("unexpected gain edit")

    # A normalized first moment of squared amplitudes is nonlinear. We use a
    # first derivative for the inexpensive candidate proposal, and the true
    # nonlinear expression to decide whether to keep the entire scan.
    coordinate = projections[1]
    y0 = view.take({"field": fixed})
    variable_x = view.take({"field": coordinate})
    fixed_mass = float((fixed * fixed).sum() - y0 @ y0)
    fixed_numer = float(np.sum(coordinate * fixed**2) - variable_x @ (y0 * y0))
    ref = source.astype("f8")
    target_centre = np.sum(coordinate * ref**2) / np.sum(ref**2)
    target_norm = float((ref * ref).sum())

    def mass(y):
        return fixed_mass + y @ y

    def centre(y):
        return (fixed_numer + variable_x @ (y * y)) / mass(y)

    def objective(y):
        return loss(y) + 2000 * (centre(y) - target_centre) ** 2

    def score(y, move):
        m = centre(y)
        s = move.positions
        gradient = 2 * y[s] * (variable_x[s] - m) / mass(y)
        predicted = m + move.delta @ gradient
        return loss.scores(y, move) + 2000 * (
            (predicted - target_centre) ** 2 - (m - target_centre) ** 2
        )

    def norm_guard(old, new):
        # The user chooses this hard tolerance. It applies to a decoded trial.
        return abs(mass(new) - target_norm) <= max(abs(mass(old) - target_norm), 0.01 * target_norm)

    scan = rf.sweep(gain.selection, objective, score=score, order="both")
    loose = rf.assess(view, scan.selection, objective)
    proposal = root / "unconstrained.fq"
    mixed = loose.selection.write(proposal)
    if rf.verify_changes(path, proposal, packets, policy="both") != mixed:
        raise RuntimeError("unexpected proposal edit")
    final = rf.assess(view, scan.selection, objective, guard=norm_guard)
    result = root / "accepted.fq"
    update = final.selection.write(result)
    if rf.verify_changes(path, result, packets, policy="both") != update:
        raise RuntimeError("output changed outside the selection")
    with fq.Reader(result, expected_sha256=update["sha256"]) as f:
        field = f.tensor("field").astype("f8")
        np.testing.assert_array_equal(f.tensor("grid_id"), src["grid_id"])
    np.testing.assert_array_equal(field, final.selection.scatter({"field": fixed})["field"])
    np.testing.assert_allclose(
        centre(final.selection.decode()),
        np.sum(coordinate * field**2) / np.sum(field**2),
        atol=1e-12,
    )

    # Show a hard veto even when the proxy likes the edit. The real rollback
    # uses the pre-round state, including any earlier accepted revisions.
    veto = rf.try_gains(
        view, np.zeros(len(view.packets)), rf.Quadratic(np.zeros(view.count)), guard=norm_guard
    )
    if veto.reason != "guard" or veto.selection.dumps() != path.read_bytes():
        raise RuntimeError("mass guard did not restore the source")
    return {
        "bytes": update["bytes"],
        "header": update["header_bytes"],
        "selected_packets": len(view.packets),
        "gain_only_bytes": rec["changed_bytes"],
        "candidate_scores": scan.candidates,
        "before": final.before,
        "unconstrained": loose.after,
        "unconstrained_changed_bytes": mixed["changed_bytes"],
        "guarded": final.after,
        "guarded_changed_bytes": update["changed_bytes"],
        "guarded_decision": final.reason,
        "veto": veto.reason,
        "sha256": update["sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.directory is not None:
        args.directory.mkdir()
        report = run(args.directory)
    else:
        with TemporaryDirectory() as tmp:
            report = run(Path(tmp))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
