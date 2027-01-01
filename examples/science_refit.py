"""Fit a synthetic aperture sum on a standard FQ field and verify the final bytes.

The target and tolerance are supplied by the application. This example uses
the plain, finite, real profile and runs without optional dependencies.
"""

import json

import numpy as np

import fqsci as fs
from fuguequant import refine as rf


def demo():
    row, col = np.indices((32, 32), dtype=np.float64)
    radius2 = (row - 15.5) ** 2 + (col - 15.5) ** 2
    x = np.exp(-radius2 / 31) + 0.04 * np.sin(row + 0.7 * col)
    aperture = radius2 <= 16
    sky = (radius2 >= 36) & (radius2 <= 64)
    weights = aperture.astype(float) - sky * (aperture.sum() / sky.sum())

    def measure(grid):
        return float(np.sum(grid * weights))

    prepared = fs.prepare(fs.Field(x, {"unit": "synthetic"}))
    base = prepared.dumps(level=32)
    _, meta, residual = fs.inspect(base)
    packets = {fs.DATA: [1, 2]}  # keep both outer packets and the descriptor fixed
    view = rf.select(base, packets)

    def field(y):
        # Retain decoded values outside the edit. Reapply the actual block
        # centering and scale before evaluating any physical measurement.
        full = view.scatter({fs.DATA: residual}, y)[fs.DATA]
        return fs.reconstruct(meta, full.astype("<f4")).values

    def evaluate(grid):
        return float(np.sum((grid - x) ** 2)), abs(measure(grid) - measure(x))

    original = fs.loads(base).values
    np.testing.assert_array_equal(original, field(view.decode()))
    sse, err = evaluate(original)
    if not (sse > 0 and err > 0):
        raise ValueError("this demonstration requires a nonzero initial error")

    def objective(y):
        e, a = evaluate(field(y))
        return e / sse + (a / err) ** 2

    def guard(old, new):
        e, a = evaluate(field(new))
        return e <= 1.02**2 * sse and a <= err

    # First propose gains with frozen words. A linear fit to two gain
    # directions is cheap. The objective is checked after FP16 rounding.
    unit = view.decode(unit_gain=True)
    origin = field(np.zeros(view.count))
    columns = []
    for packet in view.packets:
        z = np.zeros(view.count)
        z[packet.positions] = unit[packet.positions]
        delta = field(z) - origin
        columns.append(np.r_[delta.ravel() / np.sqrt(sse), measure(delta) / err])
    target = np.r_[(x - origin).ravel() / np.sqrt(sse), measure(x - origin) / err]
    predicted = np.linalg.lstsq(np.column_stack(columns), target, rcond=None)[0]
    fitted = rf.try_gains(view, np.clip(predicted, 0, 65504), objective, guard=guard)
    gains = fitted.selection.dumps(gains_only=True)
    rf.verify_changes(base, gains, packets, policy="gains")

    # A small exact candidate search. The default callback reconstructs
    # every proposal. See refine_archive.py for a cheaper local score.
    step = rf.sweep(fitted.selection, objective, max_words=16, guard=guard)
    final = rf.assess(view, step.selection, objective, guard=guard)
    edited = final.selection.dumps()
    audit = rf.verify_changes(base, edited, packets, policy="both")
    if len(edited) != len(base) or fs.inspect(edited)[1] != meta:
        raise ValueError("budget or descriptor changed")
    product = fs.loads(edited, expected_sha256=audit["sha256"])
    np.testing.assert_array_equal(product.values, field(final.selection.decode()))
    e, a = evaluate(product.values)
    if not (e <= 1.02**2 * sse and a <= err):
        raise ValueError("physical guard failed on final bytes")
    return {
        "bytes": [len(base), len(edited)],
        "aperture_absolute_error": [err, a],
        "grid_squared_error": [sse, e],
        "gain_round": fitted.reason,
        "word_round": step.reason,
        "final": final.reason,
        "shape": list(product.values.shape),
        "word_candidates": step.candidates,
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
