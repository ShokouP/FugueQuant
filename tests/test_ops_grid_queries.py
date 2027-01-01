"""Portable point queries. The scalar oracle does no flat index arithmetic."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fqsci
from fqsci.grid_queries import gradient_at, laplacian_at
from fqsci.windows import open_field

OPS = (laplacian_at, gradient_at)


def oracle(values, points, axes, modes):
    """Scalar reference on the already reconstructed field, in original axis order."""
    lap, grad, where = [], [], []
    for item in points.reshape(-1, values.ndim):
        p = tuple(map(int, item))
        c = float(values[p])
        total = 0.0
        parts = []
        where.append([float(v[k]) for v, k in zip(axes, p)])
        for axis, (v, i, mode) in enumerate(zip(axes, p, modes)):
            n = len(v)

            def sample(k, p=p, n=n, mode=mode, axis=axis):
                if k not in range(n):
                    if mode == "zero":
                        return 0.0
                    if mode == "periodic":
                        k %= n
                    elif mode == "reflect":
                        k = 1 if k < 0 else n - 2
                    else:
                        raise IndexError
                return float(values[p[:axis] + (k,) + p[axis + 1 :]])

            left, right = sample(i - 1), sample(i + 1)
            prev, nxt = max(1, i), min(i + 1, n - 1)
            a = float(v[prev]) - float(v[prev - 1])
            b = float(v[nxt]) - float(v[nxt - 1])
            if a == b:
                parts.append((right - left) / (2.0 * a))
                total += ((left - c) + (right - c)) / (a * a)
            else:
                dl = (c - left) / a
                dr = (right - c) / b
                parts.append((b / (a + b)) * dl + (a / (a + b)) * dr)
                total += 2.0 * (dr - dl) / (a + b)
        lap.append(total)
        grad.append(parts)
    return (
        np.asarray(lap, "f8").reshape(points.shape[:-1]),
        np.asarray(grad, "f8").reshape(points.shape),
        np.asarray(where, "f8").reshape(points.shape),
    )


def exact(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype == np.float64
    assert np.ma.isMaskedArray(x) == np.ma.isMaskedArray(y)
    if np.ma.isMaskedArray(x):
        np.testing.assert_array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(y))
    assert np.ma.getdata(x).tobytes() == np.ma.getdata(y).tobytes()


class TestGridQueries(unittest.TestCase):
    def test_quadratic_descending_and_nonuniform(self):
        # Each 128-sample row is constant. No lossy residual is needed here.
        y = np.array([7, 6, 3, 2, -1], "i4")
        x = np.arange(128) / 4.0
        original = np.repeat((3.0 * y * y + 2 * y - 1)[:, None], 128, axis=1)
        attrs = {"dimensions": ["z", "a"], "axis_units": {"z": "m", "a": "m"}}
        blob = fqsci.dumps(fqsci.Field(original, attrs, {"z": y, "a": x}))
        exact(fqsci.loads(blob).values, original)
        p = [[1, 8], [3, 40], [2, 4]]
        for check in ("full", "selected"):
            kw = {"validation": check, "unit": "m"}
            lap = laplacian_at(blob, p, **kw)
            grad, nodes = gradient_at(blob, p, return_coordinates=True, **kw)
            exact(lap, np.array([6.0, 6.0, 6.0]))
            exact(grad, np.array([[38.0, 0.0], [14.0, 0.0], [20.0, 0.0]]))
            exact(nodes, np.array([[6.0, 2.0], [2.0, 10.0], [3.0, 1.0]]))

    def test_points_against_scalar_formula(self):
        rng = np.random.default_rng(3810)
        for rank, shape in enumerate(((13,), (11, 7), (3, 5, 7), (5, 4, 7, 3)), 1):
            with self.subTest(rank=rank):
                modes = tuple(("periodic", "reflect", "zero")[i % 3] for i in range(rank))
                axes = [
                    np.arange(n, dtype="f8") * -0.25
                    if mode == "periodic"
                    else np.cumsum(np.arange(1, n + 1) ** 2).astype("f8") * (-1) ** i
                    for i, (n, mode) in enumerate(zip(shape, modes))
                ]
                p = rng.integers(0, shape, (4, 5, rank), dtype=np.int32)
                p[0, 0] = p[2, 1] = 0
                p[0, 1] = np.array(shape) - 1
                labels = tuple(f"q{k}" for k in range(rank))
                z = rng.normal(size=shape).astype("f4" if rank % 2 else "f8")
                blob = fqsci.dumps(fqsci.Field(z, aux=dict(zip(labels, axes))), 16)
                ref = oracle(fqsci.loads(blob).values, p, axes, modes)
                for op, expected in zip(OPS, ref):
                    for policy in ("full", "selected"):
                        info = {}
                        actual, coords = op(
                            blob,
                            p,
                            axes=labels,
                            unit="km",
                            return_coordinates=True,
                            boundary=modes,
                            report=info,
                            validation=policy,
                        )
                        exact(actual, expected)
                        exact(coords, ref[-1])
                        self.assertEqual(info["route"], policy)

    def test_single_point_and_empty(self):
        blob = fqsci.dumps(np.ones((3, 5)) * 2.0)
        for policy in ("full", "selected"):
            kw = {"validation": policy, "spacing": (2, 0.5), "boundary": ("zero", "periodic")}
            exact(laplacian_at(blob, (0, 4), **kw), np.array(-0.5))
            exact(gradient_at(blob, (0, 4), **kw), np.array([0.5, 0.0]))
            for op in OPS:
                x, c = op(blob, np.empty((2, 0, 2), int), return_coordinates=True, **kw)
                self.assertEqual(x.shape, (2, 0) if op is laplacian_at else (2, 0, 2))
                self.assertEqual(c.shape, (2, 0, 2))

    def test_mixed_rate_multibatch_and_input_types(self):
        y, x = np.indices((63, 87))
        prepared = fqsci.prepare((np.sin(x / 12) * y).astype("f4"))
        b = prepared.dumps(cap=prepared.plan()["minimum"] + 262)
        with open_field(b) as stream:
            self.assertGreater(len(set(stream.levels)), 1)
        p = np.array([[62, 86], [0, 0], [11, 67], [17, 82], [11, 67]], np.uint32)
        axes = (np.arange(63) * 0.5, np.arange(87) * 2.0)
        ref = oracle(fqsci.loads(b).values, p, axes, ("periodic", "zero"))
        digest = hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.fq"
            path.write_bytes(b)
            for source in (b, memoryview(b), bytearray(b), path):
                for op, expected in zip(OPS, ref):
                    kw = {"spacing": (0.5, 2.0), "boundary": ("periodic", "zero")}
                    exact(op(source, p, **kw), expected)
                    info = {}
                    actual = op(
                        source,
                        p,
                        expected_sha256=digest.upper(),
                        validation="selected",
                        report=info,
                        **kw,
                    )
                    exact(actual, expected)
                    self.assertTrue(info["digest_checked"])
                    self.assertEqual(info["route"], "selected")
            big = np.tile(p, (821, 1))
            actual = gradient_at(path, big, validation="selected", **kw)
            exact(actual, np.tile(ref[1], (821, 1)))

    def test_nonfinite_and_mask_propagation(self):
        for masked in (False, True):
            a = np.ones((7, 9))
            if masked:
                a = np.ma.array(a)
                a[3, 4] = np.ma.masked
            else:
                a[3, 4] = np.inf
            blob = fqsci.dumps(a)
            p = [[3, 4], [3, 3], [4, 4], [1, 2]]
            for op in OPS:
                info = {}
                y = op(blob, p, validation="selected", report=info)
                exact(y, op(blob, p))
                self.assertEqual(info["route"], "full")
                self.assertEqual(info["reason"], "mask" if masked else "nonfinite")
                missing = np.array([[1, 1], [0, 1], [1, 0], [0, 0]], bool)
                if op is laplacian_at:
                    missing = missing.any(axis=-1)
                np.testing.assert_array_equal(np.isnan(np.ma.getdata(y)), missing)
                self.assertEqual(np.ma.isMaskedArray(y), masked)
                if masked:
                    np.testing.assert_array_equal(np.ma.getmaskarray(y), missing)

    def test_protected_signaling_nan_is_filtered_before_promotion(self):
        a = np.ones(31, dtype="<f4")
        a.view("<u4")[7] = 0x7FA00001
        blob = fqsci.dumps(a)
        self.assertEqual(fqsci.loads(blob).values.view("<u4")[7], 0x7FA00001)
        for policy in ("full", "selected"):
            y = gradient_at(blob, [[6], [7], [8], [9]], validation=policy)
            np.testing.assert_array_equal(y[:, 0], [np.nan, np.nan, np.nan, 0.0])

    def test_inverse_before_differentiation(self):
        a = np.ones((7, 13))
        a[2, 5] = 0.0
        blob = fqsci.dumps(a, mode="wet")
        for op in OPS:
            info = {}
            result = op(blob, (2, 6), validation="selected", report=info)
            self.assertEqual((info["route"], info["reason"]), ("full", "transform"))
            exact(result, op(blob, (2, 6)))
            exact(result, np.array(-1.0) if op is laplacian_at else np.array([0.0, 0.5]))


class TestGridLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = fqsci.dumps(np.arange(35, dtype="f8").reshape(5, 7))

    def test_invalid_requests(self):
        for p in (
            -1,
            (),
            (1,),
            (-1, 1),
            (5, 2),
            (0, 7),
            (True, 2),
            (1.0, 2.0),
            np.ma.array([1, 2]),
            np.array([1, 2**64 - 1], np.uint64),
        ):
            with self.assertRaises((ValueError, IndexError, TypeError)):
                laplacian_at(self.blob, p)
        for kwargs in (
            {"spacing": 0},
            {"spacing": True},
            {"spacing": (1, -2)},
            {"spacing": np.inf},
            {"spacing": np.nan},
            {"spacing": (1,)},
            {"boundary": "wrap"},
            {"boundary": ("zero",)},
            {"boundary": ("zero", 0)},
            {"unit": "m"},
            {"unit": "unknown", "spacing": 1},
            {"axes": ("y", "x")},
            {"return_coordinates": 1},
            {"validation": "fast"},
            {"report": []},
        ):
            with self.assertRaises((ValueError, TypeError)):
                gradient_at(self.blob, (2, 3), **kwargs)
        with self.assertRaises(ValueError):
            gradient_at(self.blob, (0, 2))
        for h in (1e-250, 1e250):
            with self.assertRaises((FloatingPointError, ValueError)):
                laplacian_at(self.blob, (1, 2), spacing=h)

    def test_short_axes_and_nonreal_fields(self):
        for data in (np.ones(1), np.ones(2), np.ones((3, 2)), np.ones((3, 3), "c8")):
            blob = fqsci.dumps(data)
            for policy in ("full", "selected"):
                with self.assertRaises((TypeError, ValueError)):
                    laplacian_at(blob, (0,) * data.ndim, boundary="periodic", validation=policy)

    def test_declared_axes_and_units(self):
        data = np.arange(25.0).reshape(5, 5)
        v = np.arange(5.0)
        for invalid in (
            v[:-1],
            v[:, None],
            np.zeros(5),
            np.array([1, 2, 4, 3, 5]),
            np.array([1, 2, np.nan, 4, 5]),
            np.arange(5, dtype="u8") + 2**60,
        ):
            b = fqsci.dumps(fqsci.Field(data, aux={"x": v, "y": invalid}))
            with self.assertRaises(ValueError):
                gradient_at(b, (1, 2), axes=("x", "y"), unit="m", validation="selected")
        axes = {"x": v, "y": v**2}
        for attrs in (
            {"dimensions": ["x", "y"], "axis_units": {"x": "m", "y": "km"}},
            {"dimensions": ["x", "y"], "axis_units": {"x": "m"}},
            {"dimensions": ["x", "y"], "axis_units": {"x": "degree", "y": "degree"}},
            {"dimensions": ["x", "z"]},
            {"dimensions": ["x", "x"]},
            {},
        ):
            b = fqsci.dumps(fqsci.Field(data, attrs, axes))
            with self.assertRaises(ValueError):
                laplacian_at(b, (1, 2))
        attrs = {"dimensions": ["x", "y"], "axis_units": {"x": "m", "y": "m"}}
        b = fqsci.dumps(fqsci.Field(data, attrs, axes))
        for kwargs in (
            {"unit": "km"},
            {"axes": ("y", "x")},
            {"spacing": 1},
            {"boundary": "periodic"},
        ):
            with self.assertRaises(ValueError):
                laplacian_at(b, (1, 2), **kwargs)
        plain = fqsci.dumps(fqsci.Field(data, {"boundary": "periodic", "spacing": [1, 2]}))
        with self.assertRaises(ValueError):
            gradient_at(plain, (0, 0), boundary="zero")
        with self.assertRaises(ValueError):
            gradient_at(plain, (1, 1), spacing=3)
        _, coords = gradient_at(plain, [1, 2], return_coordinates=True)
        exact(coords, np.array([1.0, 4.0]))

    def test_damage_is_never_a_fallback_trigger(self):
        b = fqsci.dumps(np.arange(37 * 49, dtype="f4").reshape(37, 49), level=16)
        # The last packet is unobserved at (1, 1) but needed at (35, 47).
        damage = b[:-2] + np.float16(np.inf).tobytes()
        for policy in ("full", "selected"):
            for invalid in (b[:-1], b + b"x", damage):
                with self.assertRaises(ValueError):
                    laplacian_at(invalid, [35, 47], validation=policy)
            with self.assertRaises(ValueError):
                gradient_at(b, [1, 1], expected_sha256="0" * 64, validation=policy)
            with self.assertRaises(ValueError):
                gradient_at(
                    damage, [1, 1], validation=policy, expected_sha256=hashlib.sha256(b).hexdigest()
                )
        with self.assertRaises(ValueError):
            gradient_at(damage, [1, 1])
        # This demonstrates why selected access requires an immutable trusted source.
        exact(gradient_at(damage, [1, 1], validation="selected"), gradient_at(b, [1, 1]))


if __name__ == "__main__":
    unittest.main()
