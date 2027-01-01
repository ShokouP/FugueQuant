"""Cross-interface controls for a scientific archive with a local edit."""

import unittest

import numpy as np

import fqsci as fs
import fuguequant as fq
from fuguequant import refine as rf


class ObservableBridge(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((32, 32))
        self.input = fs.Field(
            np.sin(x / 6) + y / 13,
            {"unit": "example"},
            {"x": np.arange(x.shape[1], dtype="<i4")},
        )
        self.select = {fs.DATA: [2, 1]}

    def test_component_scatter_reconstruct(self):
        for d in (16, 32, 64):
            with self.subTest(d=d):
                raw = fs.dumps(self.input, level=d)
                ledger, descriptor, residual = fs.inspect(raw)
                self.assertEqual(sum(ledger["split"].values()), len(raw))
                ids = self.select if d != 64 else {fs.DATA: [0]}
                view = rf.select(raw, ids)
                proposal = view.with_gains(view.gains * 0.875)
                edited = proposal.dumps(gains_only=True)
                proof = rf.verify_changes(raw, edited, ids, policy="gains")
                self.assertEqual(len(edited), len(raw))
                self.assertEqual(proof["changed_packets"], len(ids[fs.DATA]))
                self.assertTrue(all(not p["words"] for p in proof["changes"]))
                restored = fs.loads(edited, expected_sha256=proof["sha256"])
                mixed = view.scatter({fs.DATA: residual}, proposal.decode())
                expected = fs.reconstruct(descriptor, mixed[fs.DATA].astype("<f4"))
                np.testing.assert_array_equal(restored.values, expected.values)
                np.testing.assert_array_equal(restored.aux["x"], self.input.aux["x"])
                self.assertEqual(restored.attrs, self.input.attrs)
                self.assertEqual(fs.inspect(edited)[1], descriptor)

    def test_physical_guard_restores_all_bytes(self):
        raw = fs.dumps(self.input, level=32)
        _, descriptor, residual = fs.inspect(raw)
        view = rf.select(raw, self.select)

        def read(y):
            full = view.scatter({fs.DATA: residual}, y)[fs.DATA]
            return fs.reconstruct(descriptor, full.astype("<f4")).values

        reference = read(view.decode())
        trial = view.with_gains(view.gains / 2)
        target = read(trial.decode())

        def loss(y):
            return float(np.sum((read(y) - target) ** 2))

        self.assertTrue(rf.assess(view, trial, loss).accepted)

        def keep_maximum_change(old, new):
            return np.max(np.abs(read(new) - reference)) <= 1e-5

        gated = rf.assess(view, trial, loss, guard=keep_maximum_change)
        self.assertFalse(gated.accepted)
        self.assertEqual(gated.reason, "guard")
        self.assertEqual(gated.selection.dumps(), raw)

    def test_word_scan_only_changes_selected_codewords(self):
        for d in (16, 32):
            with self.subTest(d=d):
                raw = fs.dumps(self.input, level=d)
                view = rf.select(raw, self.select)
                word = view.neighbors(0, 0)
                target = view.decode().copy()
                target[word.positions] = word.values[1]
                update = rf.sweep(view, rf.Quadratic(target), order="forward", max_words=1)
                self.assertTrue(update.accepted)
                edited = update.selection.dumps()
                proof = rf.verify_changes(raw, edited, self.select, policy="words")
                self.assertEqual(proof["changed_packets"], 1)
                self.assertEqual(proof["changes"][0]["index"], 2)
                self.assertTrue(np.isfinite(fs.loads(edited).values).all())

    def test_package_and_budget(self):
        self.assertEqual(fq.__version__, fs.__version__)
        p = fs.prepare(self.input)
        cap = p.plan(32)["minimum"]
        self.assertFalse(p.plan(32, cap=cap - 1)["fits"])
        with self.assertRaises(ValueError):
            p.dumps(32, cap=cap - 1)
        self.assertEqual(len(p.dumps(32, cap=cap)), cap)


if __name__ == "__main__":
    unittest.main()
