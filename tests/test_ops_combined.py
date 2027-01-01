"""Synthetic problems for sparse/dense batches and paired grid operators."""

import unittest

import numpy as np

import fqsci
from fqsci import coalesced, combined, grid_queries, products
from fqsci.query import take
from fqsci.windows import open_field


class JointTests(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertEqual(np.ma.getmaskarray(a).tobytes(), np.ma.getmaskarray(b).tobytes())
        self.assertEqual(np.ma.getdata(a).tobytes(), np.ma.getdata(b).tobytes())

    def test_grid(self):
        a = np.sin(np.arange(72 * 97).reshape(72, 97))
        pts = np.array([[0, 0], [3, 14], [18, 1], [3, 14], [71, 96]])
        for d in (16, 32, 64):
            b = fqsci.dumps(a, d)
            for boundary in ("zero", "periodic"):
                ref = [
                    f(b, pts, boundary=boundary)
                    for f in (grid_queries.gradient_at, grid_queries.laplacian_at)
                ]
                for method in (combined.via_tiles_at, combined.gradient_laplacian_at):
                    for mode in ("checked", "selected", "full"):
                        y = method(b, pts, boundary=boundary, validation=mode)
                        for got, z in zip(y, ref, strict=True):
                            self.same(got, z)

    def test_mask_and_long_grid_query(self):
        a = np.cos(np.arange(31 * 53).reshape(31, 53))
        pts = np.resize(np.array([[2, 1], [25, 17], [18, 12]]), (9344, 2))
        for v in (a, np.ma.array(a, mask=(a < 0))):
            b = fqsci.dumps(v)
            ref = [f(b, pts) for f in (grid_queries.gradient_at, grid_queries.laplacian_at)]
            y = combined.gradient_laplacian_at(b, pts, validation="selected")
            for got, z in zip(y, ref, strict=True):
                self.same(got, z)

    def test_complex_uneven_and_sparse(self):
        from scipy.sparse import csr_matrix

        a = np.exp(1j * np.arange(137 * 129).reshape(137, 129) / 37)
        a[a.real < 0] = 0.0
        k = np.arange(129 * 3, dtype="f8").reshape(129, 3)
        for v in (a, csr_matrix(a)):
            for d in (16, 32, 64):
                b = fqsci.dumps(v, d)
                for rows in (
                    np.array([5, 9, 134, 1, 5]),
                    slice(None, None, -11),
                    [],
                    np.array([99] * 321),
                ):
                    x = products.matmul(b, k, rows=rows)
                    y = coalesced.matmul(b, k, rows=rows, validation="selected")
                    self.same(x, y)
                pos = np.array([[0, 9, 137, 550, 139], [9, v.size - 1, 2015, 2398, 3921]])
                with open_field(b) as reader:
                    self.same(coalesced.gather(reader, pos), reader.gather(pos)())
                self.same(take(b, pos), take(b, pos, validation="selected"))
                with self.assertRaises(ValueError):
                    coalesced.gather(reader, [0, 3])

    def test_changed_unselected_vs_global(self):
        x = np.arange(13009, dtype="f4")
        raw = fqsci.dumps(x, 64)
        damaged = raw[:-2] + b"\x00\x7c"
        self.same(take(raw, 0), take(damaged, 0, validation="selected"))
        for i, mode in ((0, "checked"), (13008, "selected"), (0, "full")):
            with self.assertRaises(ValueError):
                take(damaged, i, validation=mode)
