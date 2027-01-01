"""Progressive prefix accounting, grouped gains, protected entries and physics."""

import contextlib
import io
import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant import physics
from fuguequant.__main__ import main
from fuguequant.native import Native


class Fields(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(297)
        self.x = rng.standard_normal((33, 67))
        self.x[0, 0] = np.pi * 1e10
        self.x[-1, -1] = -np.e * 1e8
        self.opts = {"layers": (64, 128, 32, 16), "group_size": 29, "outliers": 2}

    def test_progressive_prefixes_and_limits(self):
        x = self.x
        plan = fq.plan_field(x, **self.opts)
        self.assertEqual(plan, fq.plan_field_shape(x.shape, x.dtype, **self.opts))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "field.fq"
            receipt = fq.pack_field(x, path, **self.opts)
            data = path.read_bytes()
            self.assertEqual(receipt["sha256"], sha256(data).hexdigest())
            self.assertEqual(receipt["bytes"], plan["bytes"])
            self.assertEqual(receipt["bytes"], len(data))
            self.assertEqual(sum(receipt["split"].values()), len(data))
            self.assertEqual(
                receipt["raw_breakdown"],
                {
                    "metadata": 32,
                    "indices": 8,
                    "exact_values": 16,
                    "group_gains": 4 * ((x.size + 28) // 29) * 8,
                },
            )
            self.assertEqual(sum(receipt["raw_breakdown"].values()), receipt["split"]["raw"])
            with self.assertRaises(FileExistsError):
                fq.pack_field(x, path, **self.opts)
        with fq.Reader(data) as conventional:
            self.assertEqual(conventional.verify()["fields"], plan["fields"])
        with fq.FieldReader(data, expected_sha256=receipt["sha256"]) as f:
            self.assertEqual(f.verify()["bytes"], len(data))
            self.assertEqual(f.outliers, 2)
            self.assertEqual(f.group_size, 29)
            prev = np.inf
            for k, cost in enumerate(plan["prefixes"], 1):
                y = f.read(k)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y[0, 0], x[0, 0])
                self.assertEqual(y[-1, -1], x[-1, -1])
                err = np.linalg.norm(y - x)
                self.assertLess(err, prev)
                prev = err
                prefix = f.prefix(k)
                self.assertEqual(len(prefix), cost["bytes"])
                self.assertEqual(prefix, fq.encode_field(x, **self.opts, cap=len(prefix)))
                limited = fq.plan_field(x, **self.opts, field_cap=cost["fields"])
                self.assertEqual(limited["bytes"], len(prefix))
                if k > 1:
                    self.assertEqual(
                        fq.plan_field(x, **self.opts, cap=len(prefix) - 1)["layers"],
                        list(f.layers[: k - 1]),
                    )
                np.testing.assert_array_equal(y, fq.decode_field(prefix))
                v = np.linspace(-1, 1, x.shape[1])
                np.testing.assert_allclose(y @ v, f.matvec(v, layers=k), atol=1e-8)
            for count in (-1, 0, True, 5):
                with self.assertRaises(ValueError):
                    f.read(count)

    def test_metadata_only_prices_index_width(self):
        for n, width in [(2**31, 4), (2**31 + 1, 8)]:
            result = fq.plan_field_shape((n,), np.float32, group_size=128, outliers=17)
            self.assertEqual(result["raw_breakdown"]["indices"], 17 * width)
            self.assertEqual(result["raw_breakdown"]["group_gains"], 4 * ((n + 127) // 128))
        for dtype in ("f2", "f4", "f8", "u2"):
            field = np.zeros((5, 33), dtype=dtype)
            self.assertEqual(
                fq.plan_field(field, **self.opts),
                fq.plan_field_shape(field.shape, field.dtype, **self.opts),
            )
        for args in [((0,), "f4"), ((2, False), "f4"), ((2, 5), "i4")]:
            with self.assertRaises(ValueError):
                fq.plan_field_shape(*args)

    def test_explicit_mask_ties_and_signed_zero(self):
        x = np.zeros(1030, dtype="f4")
        x[0], x[1], x[-1] = 100, -100, -0.0
        p = fq.encode_field(x, outliers=1)
        with fq.Reader(p) as r:
            indices = next(k for k in r if k.endswith("/indices"))
            self.assertEqual(r.tensor(indices).tolist(), [0])
        mask = np.zeros_like(x, dtype=bool)
        mask[1] = mask[-1] = True
        y = fq.decode_field(fq.encode_field(x, outliers=mask, group_size=32))
        self.assertEqual(y[1], -100)
        self.assertTrue(np.signbit(y[-1]))
        with self.assertRaisesRegex(ValueError, "converge"):
            fq.decode_field(p, constraints=physics.bounds(-1, 1), max_iter=2)
        bits = fq.bf16_bits(self.x.astype("f4"))
        np.testing.assert_array_equal(
            fq.decode_field(fq.encode_field(bits, outliers=bits.size)), fq.bf16_float(bits)
        )

    def test_weighted_updates_and_gain_across_tile(self):
        # Full and short packets. The last group also spans two read tiles.
        x = np.random.default_rng(100).standard_normal((257, 256)).astype("f4")
        x[::2] *= np.float32(1e-7)
        w = np.arange(256) + 1
        mask = np.zeros_like(x, dtype=bool)
        mask.ravel()[65535:65537] = True
        raw = fq.encode_field(x, layers=(64, 32), group_size=61, weights=w, outliers=mask)
        with fq.FieldReader(raw) as f:
            y, z = f.read(1), f.read(2)
            np.testing.assert_array_equal(z[mask], x[mask])
            self.assertLessEqual(np.sum((x - z) ** 2 * w), np.sum((x - y) ** 2 * w))
            np.testing.assert_allclose(f.matvec(w), z @ w, atol=1e-9)

    def test_residual_ranking_at_extreme_physical_scales(self):
        x = np.random.default_rng(81).standard_normal((2, 1024))
        x[:, :64] *= 9
        w = np.linspace(1, 5, 1024)
        opts = {"layers": (64, 32), "group_size": 128, "adaptive": True}
        base = fq.decode_field(fq.encode_field(x, weights=w, **opts))
        for exponent in (-800, 800):
            scaled = np.ldexp(x, exponent)
            payload = fq.encode_field(scaled, weights=np.ldexp(w, exponent), **opts)
            recovered = np.ldexp(fq.decode_field(payload), -exponent)
            np.testing.assert_array_equal(recovered, base)
            self.assertLess(np.linalg.norm(x - recovered), np.linalg.norm(x))

    def test_suppression_and_prefix_isolation(self):
        data = bytearray(fq.encode_field(np.zeros(129, "f4"), layers=(64, 32), group_size=5))
        with fq.Reader(data) as r:
            last = next(k for k in r if k.endswith("01/residual"))
            end = r.runs[last][-1].offset + r.runs[last][-1].size
        data[end - 2 : end] = b"\x00\x7c"
        with fq.FieldReader(data) as f:
            np.testing.assert_array_equal(f.read(1), np.zeros(129))
            np.testing.assert_array_equal(fq.decode_field(f.prefix(1)), np.zeros(129))
            with self.assertRaises(ValueError):
                f.verify()
        with TemporaryDirectory() as d:
            receipt = fq.pack_field(np.zeros(129, "f4"), Path(d) / "z.fq", layers=(64, 32))
            self.assertEqual(receipt["suppressed_packets"], [1, 1])

    def test_schema_and_corruption(self):
        raw = fq.encode_field(self.x, **self.opts)
        with fq.Reader(raw) as r:
            pos = {k.rsplit("/", 1)[1]: r.runs[k][0].offset for k in r}
        for name, bad in (
            ("header", (-1).to_bytes(8, "little", signed=True)),
            ("indices", b"\0" * 8),
            ("indices", b"\xff" * 4),
            ("gain", b"\0" * 8),
        ):
            buf = bytearray(raw)
            offset = pos[name]
            buf[offset : offset + len(bad)] = bad
            with self.assertRaises(ValueError):
                fq.decode_field(buf)
        with self.assertRaises(ValueError):
            fq.decode_field(fq.dumps({"w": np.ones((4, 10), "f4")}))
        with self.assertRaises(ValueError):
            fq.decode_field(raw, expected_sha256="0" * 64)

    def test_invalid_parameters_and_cleanup(self):
        for options in (
            {"layers": ()},
            {"layers": (64, 17)},
            {"layers": (16,) * 33},
            {"group_size": 0},
            {"outliers": -1},
            {"outliers": self.x.size + 1},
            {"outliers": np.ones(3, dtype=bool)},
            {"outliers": True},
            {"cap": 0},
            {"field_cap": 10},
            {"weights": -1},
        ):
            with TemporaryDirectory() as tmp:
                p = Path(tmp) / "test.fq"
                with self.assertRaises(ValueError):
                    fq.pack_field(self.x, p, **options)
                self.assertFalse(p.exists())

    @unittest.skipUnless(os.environ.get("FQ_TEST_LIBRARY"), "optional CPU backend")
    def test_cross_backend(self):
        lib = Native(os.environ["FQ_TEST_LIBRARY"])
        buf = fq.encode_field(self.x, **self.opts, backend=lib, adaptive=True)
        with fq.FieldReader(buf, backend=lib) as r:
            np.testing.assert_array_equal(r.read(), fq.decode_field(buf))
            self.assertEqual(r.verify()["bytes"], len(buf))


class Constraints(unittest.TestCase):
    def test_conservation_only_moves_free_cells(self):
        a = np.array([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
        w = np.array([1e6, 2.0, 1.0])
        mask = np.ones_like(a, dtype=bool)
        mask[0, 2] = False
        target = a @ w + [2, 0]
        result = physics.project(
            a, physics.conserve(target, axis=1, weights=w), fixed=mask, max_iter=1, atol=0
        )
        np.testing.assert_array_equal(result[mask], a[mask])
        self.assertEqual(result[0, 2], 7)
        np.testing.assert_array_equal(result @ w, target)
        with self.assertRaisesRegex(ValueError, "converge"):
            physics.project(
                a, physics.conserve(target + 1, axis=1, weights=w), fixed=mask, max_iter=2
            )
        symmetric = physics.project(
            a[:, :2],
            physics.symmetry(),
            fixed=np.array([[0, 1], [0, 0]], dtype=bool),
            max_iter=1,
            atol=0,
        )
        self.assertEqual(symmetric[1, 0], 4)

    def test_periodic_projection(self):
        rng = np.random.default_rng(8039)
        for shape, h in [
            ((23, 34), [2.0, 0.5]),
            ((24, 27), [1.0, 1.0]),
            ((8, 9, 7), [0.25, 1.0, 4.0]),
        ]:
            axes = tuple(range(1, len(shape) + 1))
            x = rng.standard_normal((len(shape), *shape))
            archive = fq.encode_field(x, layers=(64, 32), group_size=32)
            initial = fq.decode_field(archive)
            condition = physics.divergence_free(h)
            y = fq.decode_field(archive, constraints=condition, max_iter=1)
            self.assertLess(condition.violation(y), 1e-11)
            np.testing.assert_allclose(y.mean(axis=axes), initial.mean(axis=axes), atol=1e-13)
            np.testing.assert_allclose(physics.project(y, condition), y, atol=1e-13)
            self.assertAlmostEqual(float(np.sum(y * (initial - y))), 0.0, places=9)
            phi = rng.standard_normal(shape)
            gradient = np.stack(
                [(phi - np.roll(phi, -1, axis=j)) / step for j, step in enumerate(h)]
            )
            np.testing.assert_allclose(physics.project(gradient, condition), 0, atol=1e-12)
        with self.assertRaises(ValueError):
            physics.divergence_free(0)
        with self.assertRaises(ValueError):
            physics.project(np.ones((3, 5, 3)), physics.divergence_free())

    def test_nonnegative_symmetric_with_mass_and_pinned_entries(self):
        rng = np.random.default_rng(29)
        x = rng.random((48, 48))
        x = (x + x.T) / 2
        p = fq.encode_field(x, layers=(64, 32), outliers=2, group_size=32)
        checks = [physics.bounds(0, 1), physics.symmetry(), physics.conserve(x.sum())]
        with fq.FieldReader(p) as f:
            for n in [1, 2]:
                y = f.read(n, constraints=checks)
                self.assertLessEqual(np.abs(y.sum() - x.sum()), 1e-9)
                self.assertLessEqual(np.abs(y - y.T).max(), 1e-9)
                self.assertGreaterEqual(y.min(), -1e-9)
                self.assertLessEqual(y.max(), 1 + 1e-9)
                self.assertEqual(y.ravel()[x.argmax()], x.max())

    def test_weighted_integral_antisymmetry_custom_conditions(self):
        x = np.arange(12, dtype="f8").reshape(3, 4)
        before = x.copy()
        w = np.array([0.1, 0.2, 0.3, 0.4])
        totals = [1.0, 2.0, 3.0]
        y = physics.project(x, physics.conserve(totals, axis=-1, weights=w))
        np.testing.assert_allclose(y @ w, totals, atol=1e-12)
        np.testing.assert_array_equal(x, before)
        skew = physics.project(x[:, :3], physics.symmetry(sign=-1))
        np.testing.assert_array_equal(skew, -skew.T)

        def pin(a):
            a[:, 0] = 0
            return a

        constraint = physics.Constraint("left wall", pin, lambda a: a[:, 0])
        np.testing.assert_array_equal(physics.project(x, constraint)[:, 0], np.zeros(3))
        np.testing.assert_array_equal(x, before)

    def test_constraint_errors(self):
        x = np.ones((2, 3))
        for constraint in (
            physics.symmetry(),
            physics.conserve(1, axis=3),
            physics.conserve(1, weights=0),
            physics.Constraint("shape", lambda x: x.ravel(), lambda x: x),
            physics.Constraint("nan", lambda x: x * np.nan, lambda x: 0.0),
            physics.Constraint("invalid", lambda x: x, lambda x: np.nan),
            [physics.bounds(0, 1), physics.conserve(-10)],
        ):
            with self.assertRaises((ValueError, ArithmeticError)):
                physics.project(x, constraint, max_iter=4)
        with self.assertRaises(ValueError):
            physics.bounds(3, 0)


class Commands(unittest.TestCase):
    def test_commands_offline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def run(args, ok=True):
                output = io.StringIO()
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                    result = main([str(a) for a in args])
                self.assertEqual(result, 0 if ok else 2)
                if ok:
                    return json.loads(output.getvalue())

            x = np.random.default_rng(22).random((48, 48), dtype=np.float32)
            np.save(root / "x.npy", x)
            np.save(root / "v.npy", x[0])
            np.savez(root / "x.npz", W=x)
            np.savez(root / "w.npz", W=np.ones(48))
            run(
                [
                    "pack",
                    root / "x.npz",
                    root / "x.fq",
                    "--adaptive",
                    "--weights",
                    root / "w.npz",
                    "--metric",
                    "absolute",
                ]
            )
            run(["matvec", root / "x.fq", "W", root / "v.npy", root / "product.npy"])
            np.testing.assert_allclose(
                np.load(root / "product.npy"), fq.unpack(root / "x.fq")["W"] @ x[0], atol=1e-5
            )
            args = ["--group-size", 32, "--layers", 64, 32, "--outliers", 1]
            plan = run(["field-plan", root / "x.npy", *args])
            report = run(["field-pack", root / "x.npy", root / "field.fq", *args])
            self.assertEqual(plan["bytes"], report["bytes"])
            prefix = run(["field-prefix", root / "field.fq", root / "early.fq", "--layers", 1])
            self.assertEqual(prefix["bytes"], plan["prefixes"][0]["bytes"])
            self.assertEqual(prefix["sha256"], sha256((root / "early.fq").read_bytes()).hexdigest())
            run(["field-prefix", root / "field.fq", root / "early.fq", "--layers", 2], False)
            run(["field-prefix", root / "field.fq", root / "bad.fq", "--layers", 3], False)
            self.assertFalse((root / "bad.fq").exists())
            run(["field-matvec", root / "field.fq", root / "v.npy", root / "fv.npy", "--layers", 1])
            np.testing.assert_allclose(
                np.load(root / "fv.npy"), fq.decode_field(root / "early.fq") @ x[0]
            )
            read = [
                "field-read",
                root / "field.fq",
                root / "result.npy",
                "--layers",
                1,
                "--lower",
                0,
                "--sum",
                x.sum(),
            ]
            run(read)
            run(read, False)
            self.assertLessEqual(abs(np.load(root / "result.npy").sum() - float(x.sum())), 1e-4)
