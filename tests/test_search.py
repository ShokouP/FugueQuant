"""Encoder search must keep the existing wire format and honor visible errors."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant import _codec, _search
from fuguequant.layout import TARIFF, settings
from fuguequant.native import Native


class Search(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).standard_normal((8, 1024)).astype("f4")
        self.x[:, 32:64] *= 16
        self.x[:, 512:576] *= 7
        self.w = np.ones(1024)
        self.w[::17] = 100

    def test_concentration_and_zero_extension(self):
        x = np.ones((3, 1024))
        x[0] = 0
        x[1, 32:] = 0
        np.testing.assert_array_equal(_search._concentration(x, 1024), [0, 32, 1])
        x[2, 291:] = 0
        self.assertAlmostEqual(_search._concentration(x, 291)[2], 1)
        for n in (128, 257, 1024, 1337):
            state = {"w": np.ones(n, "f4")}
            p = fq.dumps(state, roles={"w": 64})
            self.assertEqual(p, fq.dumps(state, roles={"w": 64}, adaptive=True))

    def test_packet_error_and_norm_guard(self):
        state = {"x": self.x.ravel()[:-377]}
        target = state["x"].astype("f8")
        base = fq.dumps(state, roles={"x": 64})
        tuned = fq.dumps(state, roles={"x": 64}, adaptive=True)
        self.assertNotEqual(tuned, base)
        self.assertEqual(len(tuned), len(base))
        with fq.Reader(base) as a, fq.Reader(tuned) as b:
            self.assertEqual(a.layout.header(a.step), b.layout.header(b.step))
            self.assertEqual(a.runs, b.runs)
            old, new = a.tensor("x").astype("f8"), b.tensor("x").astype("f8")
            for i in range(0, len(target), 1024):
                s = slice(i, i + 1024)
                x, y, z = target[s], old[s], new[s]
                self.assertLessEqual(np.sum((x - z) ** 2), np.sum((x - y) ** 2))
                x, y, z = (fq.bf16_float(fq.bf16_bits(v)).astype("f8") for v in (x, y, z))
                self.assertLessEqual(np.sum((x - z) ** 2), np.sum((x - y) ** 2))
                norm = np.linalg.norm
                self.assertLessEqual(abs(norm(z) - norm(x)), abs(norm(y) - norm(x)))

    def test_weighted_metric_and_broadcast(self):
        def l1(a, b):
            return np.abs(a - b)

        for d in TARIFF:
            x = fq.bf16_bits(self.x[0])
            t = fq.bf16_float(x).astype("f8")
            base = fq.encode_group(x, d)
            weighted = fq.encode_group(x, d, weights=self.w)
            self.assertEqual(len(base), len(weighted))
            for w, metric, trial in (
                (self.w, None, weighted),
                (self.w, l1, fq.encode_group(x, d, weights=self.w, metric=l1)),
                (1, l1, fq.encode_group(x, d, metric=lambda a, b: l1(a, b).sum(1))),
            ):

                def score(blob, d=d, t=t, metric=metric, w=w):
                    y = fq.decode_group(blob, d)
                    return ((l1(t, y) if metric else (t - y) ** 2) * w).sum()

                self.assertLessEqual(score(trial), score(base))
            self.assertEqual(fq.encode_group(x, d, weights=0), base)
        state = {"m": self.x.T}
        # Per-row weights on non-contiguous input.
        weight = self.w[:, None]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "tuned.fq"
            receipt = fq.pack(state, p, weights={"m": weight}, roles={"m": 64})
            self.assertGreater(receipt["search"]["changed"], 0)
            self.assertEqual(receipt["search"]["packets"], 8)
            tuned = fq.unpack(p)["m"]
            base = fq.unpack(fq.dumps(state, roles={"m": 64}))["m"]
            self.assertLess(
                np.sum(weight * (self.x.T - tuned) ** 2), np.sum(weight * (self.x.T - base) ** 2)
            )

    def test_metric_tail_is_cropped(self):
        seen = set()

        def metric(a, b):
            seen.add(a.shape[1])
            return (a - b) ** 2

        fq.dumps({"x": self.x.ravel()[:1037]}, roles={"x": 64}, metric=metric)
        self.assertEqual(seen, {13, 1024})

    def test_overflowing_trial_is_local_and_invalid_calls_propagate(self):
        marker = fq.bf16_bits(self.x[1]).tobytes()

        class Simulated:
            encode = staticmethod(_codec.encode)
            decode = staticmethod(_codec.decode)

            @staticmethod
            def _encode_scaled(data, d, books, factor):
                if marker in data:
                    raise _codec.ScaleError("one unrepresentable FP16 candidate")
                return _codec._encode_scaled(data, d, books, factor)

        opts = {"roles": {"x": 64}, "adaptive": True}
        data = self.x[:3]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.fq"
            receipt = fq.pack({"x": data}, path, backend=Simulated, **opts)
            self.assertEqual(receipt["search"]["skipped_scales"], 1)
            expected = b"".join(
                fq.encode_group(row, 64, adaptive=(i != 1)) for i, row in enumerate(data)
            )
            with fq.Reader(path) as reader:
                self.assertEqual(path.read_bytes()[reader.layout.header_length :], expected)

        class Broken(Simulated):
            @staticmethod
            def _encode_scaled(*args):
                raise ValueError("invalid backend")

        with self.assertRaisesRegex(ValueError, "invalid backend"):
            fq.dumps({"x": data}, backend=Broken, **opts)

    def test_invalid_loss_or_weights_leave_no_partial(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.fq"
            for options in (
                {"weights": {"bad": 1}},
                {"weights": {"x": np.ones(5)}},
                {"weights": {"x": np.nan}},
                {"weights": {"x": -1.0}},
                {"weights": {"x": np.inf}},
                {"weights": {"x": 1j}},
                {"adaptive": 1},
                {"metric": False},
                {"metric": lambda x, y: np.nan * x},
                {"metric": lambda x, y: -np.ones_like(x)},
                {"metric": lambda x, y: np.ones((len(x), 3))},
                {"metric": lambda x, y: x.sum(1) ** 2, "weights": {"x": 1}},
            ):
                with self.assertRaises((ValueError, ArithmeticError)):
                    fq.pack({"x": self.x}, path, **options)
                self.assertFalse(path.exists())

    @unittest.skipUnless(os.environ.get("FQ_TEST_LIBRARY"), "optional CPU backend")
    def test_native_search_all_dimensions(self):
        lib = Native(os.environ["FQ_TEST_LIBRARY"])
        books = settings("qm41")
        x = fq.bf16_bits(self.x[:3])
        for d in TARIFF:
            for options in ({"adaptive": True}, {"weights": self.w}):
                expected = b"".join(fq.encode_group(row, d, **options) for row in x)
                actual = lib.encode(
                    x.tobytes(),
                    d,
                    books,
                    **({"weights": np.tile(self.w, 3)} if "weights" in options else options),
                )
                self.assertEqual(actual, expected)
