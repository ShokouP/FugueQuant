"""Physical matrix products, sparse semantics and selected packet reads."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fqsci
from fqsci.products import matmul
from fqsci.windows import open_field
from fuguequant import _codec
from fuguequant.layout import TARIFF

try:
    from scipy.sparse import csr_matrix
except ImportError:
    csr_matrix = None


class MatrixProducts(unittest.TestCase):
    def same(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(np.ma.isMaskedArray(actual), np.ma.isMaskedArray(expected))
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        np.testing.assert_array_equal(np.ma.getdata(actual), np.ma.getdata(expected))

    def compare(self, data, rows, x, reason="direct"):
        a = fqsci.loads(data).values
        if rows is not None:
            a = a[[rows] if np.ndim(rows) == 0 and not isinstance(rows, slice) else rows]
        expected = np.ma.dot(a, x) if np.ma.isMaskedArray(a) else a @ x
        report = {}
        self.same(matmul(data, x, rows=rows, report=report), expected)
        self.assertEqual((report["route"], report["reason"]), ("full", "requested"))
        self.same(matmul(data, x, rows=rows, report=report, validation="selected"), expected)
        route = "selected" if reason == "direct" else "full"
        self.assertEqual((report["route"], report["reason"]), (route, reason))

    def test_dense_selection(self):
        rng = np.random.default_rng(441)
        a = rng.normal(size=(29, 37))
        for dtype in ("f4", "f8", "c8", "c16"):
            field = a if dtype[0] == "f" else a + 1j * rng.normal(size=a.shape)
            data = fqsci.dumps(field.astype(dtype), level=16)
            for rows in (None, -1, [], [7, 0, 7, -29], slice(3, 16), np.arange(1, 9, dtype="u8"),
                         slice(None, None, -1), slice(6, 2), slice(19, 2, -3)):
                self.compare(data, rows, np.arange(37))
                self.compare(data, rows, np.ones((37, 4), "c16")[:, ::2])
            self.compare(data, [4], np.empty((37, 0)))
        tiny = fqsci.dumps(np.array([[3.0]]), 64)
        self.compare(tiny, [0, -1], np.array([5.0]))
        self.compare(tiny, np.array([], dtype="u8"), np.ones((1, 2)))

    def test_mixed_levels_and_tail(self):
        a = np.arange(41 * 101).reshape(41, 101)
        obj = fqsci.prepare((a + 1j * a[:, ::-1]).astype("c8"))
        bill = obj.plan()
        data = obj.dumps(cap=(bill["minimum"] + bill["maximum"]) // 2)
        with open_field(data) as view:
            self.assertGreater(len(view.levels), 1)
        self.compare(data, [40, 0, 1, 20, 40], np.ones((101, 7), "f4"))

    def test_only_selected_packets_once(self):
        a = np.arange(41 * 101).reshape(41, 101)
        data = fqsci.dumps((a + 1j * a[::-1]).astype("c8"), 32)
        x = np.ones(101)
        rows = [40, 0, 40]
        expected = fqsci.loads(data).values[rows] @ x
        unit, width, _ = TARIFF[32]
        with open_field(data) as view:
            start = view.header_bytes + view.descriptor_bytes
        packets = sorted({(base + i * 101 + j) // unit
                          for base in (0, a.size) for i in rows for j in range(101)})
        expected_raw = b"".join(data[start + p * width:start + (p + 1) * width] for p in packets)
        with patch.object(_codec, "decode", wraps=_codec.decode) as decode:
            self.same(matmul(data, x, rows=rows, validation="selected"), expected)
            self.assertEqual(b"".join(c.args[0] for c in decode.call_args_list), expected_raw)
            decode.reset_mock()
            matmul(data, x, rows=[], validation="selected")
            decode.assert_not_called()

    @unittest.skipIf(csr_matrix is None, "requires SciPy")
    def test_csr_row_order_empty_and_nonfinite_rhs(self):
        # Row 0 omits column 1. Row 1 stores it explicitly. Row 2 is empty.
        a = csr_matrix(([1., 0., 1., -1.], [0, 1, 2, 2], [0, 1, 3, 3, 4]), shape=(4, 5))
        for field in (a, a.astype("c8") * (2 - 1j)):
            data = fqsci.dumps(field, 64)
            for rows in (None, [], [2], [2, 2, 0, 3], slice(2, 3), slice(None, None, -2)):
                self.compare(data, rows, np.arange(5))
                self.compare(data, rows, np.ones((5, 3), "c16"))
            x = np.array([1., np.nan, 1., 1., 1.])
            y = matmul(data, x, validation="selected")
            np.testing.assert_array_equal(np.isnan(y), [False, True, False, False])
            self.compare(data, [2, 1, 0, 1], x)
        a.data[0] = np.nan
        self.compare(fqsci.dumps(a), [0, 3], np.ones(5), "nonfinite")

    @unittest.skipIf(csr_matrix is None, "requires SciPy")
    def test_triangular_storage_is_mirrored(self):
        a = np.arange(99, dtype="f4").reshape(11, 9)
        data = fqsci.dumps(csr_matrix(a @ a.T), mode="symmetric")
        self.compare(data, [10, 0, 10], np.eye(11), "transform")

    def test_physical_shape_after_inverse_transform(self):
        a = np.arange(99, dtype="f8").reshape(11, 9)
        for grid, mode in ((a, "wet"), (np.fft.fft2(a), "hermitian")):
            data = fqsci.dumps(grid, mode=mode)
            self.compare(data, [3, 0, 3], np.ones(9, "c8"), "transform")

    def test_mask_and_nan(self):
        a = np.arange(35, dtype="f8").reshape(5, 7)
        a[3, 6] = np.nan
        self.compare(fqsci.dumps(a), [3, 0, 2], np.ones(7), "nonfinite")
        mask = np.zeros_like(a, dtype=bool)
        mask[1, :] = True
        mask[2, 0] = True
        data = fqsci.dumps(np.ma.array(a, mask=mask))
        for x in (np.ones(7), np.ones((7, 3))):
            self.compare(data, [3, 2, 1, 1], x, "mask")
        y = matmul(data, np.ones(7), validation="selected")
        self.assertTrue(np.isnan(y[3]))
        np.testing.assert_array_equal(y.mask, [False, True, False, False, False])

    def test_finite_input_overflow(self):
        # Each term fits in float32, but 8 * 2**127 / sqrt(8) does not.
        for dtype in ("f4", "c8"):
            x = np.full(8, 1 / np.sqrt(8), dtype=dtype)
            a = np.full((2, 8), 2.0**127, dtype=dtype)
            plain = fqsci.dumps(a)
            a[0, :] = np.nan
            mixed = fqsci.dumps(a)
            masked = fqsci.dumps(np.ma.array(a, mask=np.isnan(a)))
            for mode in ("full", "selected"):
                for data in (plain, mixed, masked):
                    with self.assertRaises(FloatingPointError):
                        matmul(data, x, validation=mode)
                    # A legitimate NaN in another column must not hide the overflow.
                    batch = np.column_stack([np.full_like(x, np.nan), x])
                    with self.assertRaises(FloatingPointError):
                        matmul(data, batch, validation=mode)
                self.assertTrue(np.isnan(matmul(mixed, x, rows=0, validation=mode)[0]))
                self.assertTrue(matmul(masked, x, rows=[0], validation=mode).mask[0])

    @unittest.skipIf(csr_matrix is None, "requires SciPy")
    def test_overflow_in_stored_sparse_columns(self):
        # The NaN at column 8 does not participate in this row's sparse dot.
        a = csr_matrix((np.full(8, 2.0**127, "f4"), np.arange(8), [0, 8]), shape=(1, 9))
        data = fqsci.dumps(a)
        x = np.full(9, 1 / np.sqrt(8), "f4")
        x[-1] = np.nan
        for mode in ("full", "selected"):
            with self.assertRaises(FloatingPointError):
                matmul(data, x, validation=mode)

    def test_paths_digest_and_packet_scope(self):
        a = np.arange(1400, dtype="f4").reshape(20, 70)
        data = fqsci.dumps(a, 16)
        digest = hashlib.sha256(data).hexdigest()
        x = np.ones(70)
        expected = fqsci.loads(data).values[[0]] @ x
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a field.fq"
            path.write_bytes(data)
            for src in (path, str(path), memoryview(data), bytearray(data)):
                report = {}
                y = matmul(src, x, rows=0, expected_sha256=digest.upper(),
                           validation="selected", report=report)
                self.same(y, expected)
                self.assertTrue(report["digest_checked"])
        bad = data[:-2] + bytes((0, 124))  # Infinite final packet gain.
        with self.assertRaises(ValueError):
            matmul(bad, x, rows=[0])
        with self.assertRaises(ValueError):
            matmul(bad, x, rows=[-1], validation="selected")
        with self.assertRaises(ValueError):
            matmul(bad, x, rows=[0], validation="selected", expected_sha256=digest)
        self.same(matmul(bad, x, rows=0, validation="selected"), expected)

    def test_slice_normalization(self):
        a = np.arange(35, dtype="f8").reshape(5, 7) + 1
        huge = 10**50
        selectors = (
            slice(huge, -huge, -1), slice(huge, -1, -1), slice(huge, None, -1),
            slice(-huge, -huge, -1), slice(-huge, huge, 2**31 + 1),
            slice(-huge, huge, 2**63), slice(None, None, -huge),
            slice(np.uint64(2**64 - 1), np.int64(-(2**63)), -2),
            slice(-2, -5, -1), slice(-2, -6, -1),
        )
        for field in ([a] if csr_matrix is None else [a, csr_matrix(a)]):
            data = fqsci.dumps(field)
            physical = fqsci.loads(data).values
            x = np.arange(7)
            for rows in selectors:
                # Python lists accept unbounded integer steps. Sparse native
                # slicing may overflow even though all selected rows fit.
                expected = physical[list(range(5))[rows]] @ x
                for mode in ("full", "selected"):
                    self.same(matmul(data, x, rows=rows, validation=mode), expected)

    def test_invalid_inputs(self):
        flat = fqsci.dumps(np.ones(7))
        data = fqsci.dumps(np.ones((3, 7)))
        x = np.ones(7)
        for mode in ("full", "selected"):
            for rows in (True, [0, True], [np.ma.masked], slice(None, True), [1.5],
                         np.array([], "f4"), np.array([[1]]), np.ma.array([0], mask=True)):
                with self.assertRaises(TypeError):
                    matmul(data, x, rows=rows, validation=mode)
            for rows in (-4, 3, [0, 3], np.array([2**64 - 1], "u8")):
                with self.assertRaises(IndexError):
                    matmul(data, x, rows=rows, validation=mode)
            for bad in ("x", np.ones(7, bool), np.ma.array(x), [np.ma.masked] * 7):
                with self.assertRaises(TypeError):
                    matmul(data, bad, validation=mode)
            for bad in (1.0, np.empty((1, 7)), np.empty((7, 1, 2))):
                with self.assertRaises(ValueError):
                    matmul(data, bad, validation=mode)
            with self.assertRaises(ValueError):
                matmul(flat, x, validation=mode)
            with self.assertRaises(ValueError):
                matmul(data, x, rows=slice(None, None, 0), validation=mode)
            with self.assertRaises(ValueError):
                matmul(data[:-1], x, rows=[], validation=mode)


if __name__ == "__main__":
    unittest.main()
