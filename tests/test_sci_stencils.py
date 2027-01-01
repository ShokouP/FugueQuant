"""Local query geometry, numerical conventions and real archive round trips."""

import unittest

import numpy as np

import fqsci
from fqsci.operators import TAG
from fqsci.stencils import bind_hann_power, bind_laplacian


class ArrayStream:
    """Instrument the logical sample requests separately from the packet reader."""

    def __init__(self, data):
        self.values = np.asarray(data)
        self.shape = self.values.shape
        self.dtype = self.values.dtype
        self.n = self.values.size
        self.meta = {"kind": "dense", "attrs": {}}
        self.mask = self.bad = None
        self.request = None
        self.calls = 0

    def gather(self, indices):
        self.request = np.asarray(indices).copy()

        def get():
            self.calls += 1
            return self.values.ravel()[indices]

        return get

    def window(self, a, b):
        self.request = (a, b)

        def get():
            self.calls += 1
            return self.values[a:b]

        return get


def dense_laplace(a, spacing=(1.0, 1.0), wrap=False):
    pad = np.pad(a.astype(float), 1, mode="wrap" if wrap else "constant")
    dy, dx = spacing
    return np.diff(pad, 2, axis=0)[:, 1:-1] / dy**2 + np.diff(pad, 2, axis=1)[1:-1] / dx**2


def dense_power(a, demean):
    x = np.array(a, dtype=np.float64)
    if demean:
        x -= x.mean()
    k = np.arange(x.size)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * k / (x.size - 1))
    return np.abs(np.fft.fft(win * x)[: x.size // 2 + 1]) ** 2


class TestLaplacian(unittest.TestCase):
    def test_stencil_uses_exact_halo_and_recomputes(self):
        y, x = np.indices((17, 23))
        stream = ArrayStream((y**2 + 2 * x**2).astype("f4"))
        rows, cols = slice(7, 10), slice(3, 5)
        apply = bind_laplacian(stream, rows, cols, spacing=(2.0, 0.5))
        expected = {
            (i + di) * 23 + j + dj
            for i in range(7, 10)
            for j in range(3, 5)
            for di, dj in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))
        }
        self.assertEqual(stream.calls, 0)
        self.assertEqual(stream.request.size, len(expected))
        self.assertEqual(set(stream.request), expected)
        first = apply()
        self.assertEqual(first.dtype, np.float64)
        self.assertEqual(first.shape, (3, 2))
        np.testing.assert_array_equal(first, np.full((3, 2), 16.5))
        first.fill(np.nan)
        stream.values[6, 3] += 4
        second = apply()
        self.assertEqual(stream.calls, 2)
        self.assertEqual(second[0, 0], 17.5)
        np.testing.assert_array_equal(second, dense_laplace(stream.values, (2, 0.5))[rows, cols])

    def test_wrapping_and_zero_extension(self):
        for shape in ((1, 1), (1, 4), (2, 2), (3, 2), (6, 9)):
            y, x = np.indices(shape)
            a = (x * y - x**2 + 5 * y).astype("f8")
            for rows, cols in (
                (slice(None), slice(None)),
                (slice(0, 1), slice(0, 1)),
                (slice(shape[0] - 1, None), slice(None)),
            ):
                for edge in ("periodic", "zero"):
                    with self.subTest(shape=shape, edge=edge, rows=rows, cols=cols):
                        stream = ArrayStream(a)
                        apply = bind_laplacian(stream, rows, cols, spacing=2, boundary=edge)
                        ids = stream.request
                        self.assertEqual(np.unique(ids).size, ids.size)
                        self.assertTrue((ids >= 0).all() and (ids < a.size).all())
                        expected = dense_laplace(a, (2.0, 2.0), edge == "periodic")
                        np.testing.assert_array_equal(apply(), expected[rows, cols])

    def test_single_nonzero_pixel(self):
        source = ArrayStream([[3.0]])
        args = source, slice(None), slice(None)
        np.testing.assert_array_equal(bind_laplacian(*args, boundary="zero")(), [[-12.0]])
        np.testing.assert_array_equal(bind_laplacian(*args, boundary="periodic")(), [[0.0]])


class TestPower(unittest.TestCase):
    def test_even_odd_windows_and_recomputation(self):
        for size in (3, 8, 11):
            for demean in (False, True):
                stream = ArrayStream(np.linspace(1.0, 2.0, 15, dtype="f4"))
                apply = bind_hann_power(stream, np.int64(4), size, demean=demean)
                self.assertEqual(stream.request, (4, 4 + size))
                self.assertEqual(stream.calls, 0)
                for _ in range(2):
                    before = stream.values.copy()
                    answer = apply()
                    self.assertEqual(answer.shape, (size // 2 + 1,))
                    self.assertEqual(answer.dtype, np.float64)
                    ref = dense_power(before[4 : 4 + size], demean)
                    np.testing.assert_allclose(answer, ref, rtol=1e-12, atol=1e-14)
                    np.testing.assert_array_equal(stream.values, before)
                    answer.fill(np.nan)
                    stream.values[5] += 2.0
                self.assertEqual(stream.calls, 2)

    def test_flat_signal_and_dc(self):
        stream = ArrayStream(np.ones(7))
        np.testing.assert_array_equal(bind_hann_power(stream, 0, 7)(), np.zeros(4))
        self.assertAlmostEqual(bind_hann_power(stream, 0, 7, demean=False)()[0], 9.0)


class TestValidation(unittest.TestCase):
    def test_invalid_requests(self):
        a = ArrayStream(np.ones((8, 9)))
        interior = slice(1, 4)
        for bad in (
            slice(0, 4),
            slice(-1, 3),
            slice(4, 4),
            slice(1, 3, 2),
            slice(1, 10),
            slice(True, 3),
            slice(2.0, 4),
            3,
        ):
            with self.assertRaises((TypeError, ValueError)):
                bind_laplacian(a, bad, interior)
        for h in (True, -0.5, 0, 1e-200, 1e200, np.nan, np.inf, (1, 0), (2,), "12"):
            with self.assertRaises((TypeError, ValueError)):
                bind_laplacian(a, interior, interior, spacing=h)
        with self.assertRaises(ValueError):
            bind_laplacian(a, interior, interior, boundary="edge")
        self.assertIsNone(a.request)
        x = ArrayStream(np.ones(7))
        for start, n in ((0, 2), (1, 7), (-1, 3), (False, 3), (0.0, 4), (0, True)):
            with self.assertRaises((TypeError, ValueError)):
                bind_hann_power(x, start, n)
        with self.assertRaises(TypeError):
            bind_hann_power(x, 0, 3, demean=1)
        self.assertIsNone(x.request)

    def test_field_contract(self):
        for dtype in (np.int32, np.complex64, np.float16):
            with self.assertRaises(ValueError):
                bind_hann_power(ArrayStream(np.ones(8, dtype)), 0, 4)
        with self.assertRaises(ValueError):
            bind_hann_power(ArrayStream(np.ones((4, 2))), 0, 4)
        for attr, value in (
            ("mask", np.ones(8, bool)),
            ("bad", np.ones(8, bool)),
            ("n", 7),
            ("meta", {"kind": "csr"}),
            ("meta", {"kind": "dense", "attrs": {TAG: {}}}),
        ):
            data = ArrayStream(np.ones(8))
            setattr(data, attr, value)
            with self.assertRaises(ValueError):
                bind_hann_power(data, 0, 4)
        data = ArrayStream(np.ones(8))
        run = bind_hann_power(data, 0, 4)
        data.values[1] = np.nan
        with self.assertRaises(ValueError):
            run()


class TestArchive(unittest.TestCase):
    def test_stencil_after_close(self):
        from fqsci.windows import open_field

        y, x = np.indices((23, 31))
        source = (np.sin(y / 4.0) + np.cos(x / 7.0)).astype("f4")
        blob = fqsci.dumps(source, level=32)
        decoded = fqsci.loads(blob).values
        rows, cols = slice(0, 4), slice(12, 24)
        with open_field(blob) as stream:
            bound = bind_laplacian(stream, rows, cols, spacing=(0.5, 2.0), boundary="periodic")
        ref = dense_laplace(decoded, (0.5, 2.0), wrap=True)[rows, cols]
        np.testing.assert_allclose(bound(), ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(bound(), ref, rtol=1e-12, atol=1e-12)

    def test_spectrum_after_close(self):
        from fqsci.windows import open_field

        source = np.cos(2 * np.pi * np.arange(1091) / 17.0)
        blob = fqsci.dumps(source, level=64)
        with open_field(blob) as stream:
            bound = bind_hann_power(stream, 974, 117)
        expected = dense_power(fqsci.loads(blob).values[974:], True)
        np.testing.assert_allclose(bound(), expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
