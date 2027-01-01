"""Reject nested boolean or masked inputs before dtype promotion."""

import unittest

import numpy as np

import fqsci
from fqsci.coalesced import gather
from fqsci.combined import gradient_laplacian_at, via_tiles_at
from fqsci.grid_queries import gradient_at, laplacian_at
from fqsci.photometry import aperture
from fqsci.query import take
from fqsci.windows import open_field


class IndexErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = fqsci.dumps(np.arange(360, dtype="f4").reshape(18, 20))
        cls.invalid = (
            [np.ma.array([1, 2], mask=[True, False])],
            [[np.array(True), 1]],
            [[True, 2]],
            [np.array([True, False]), np.array([1, 2])],
            [[1, np.ma.array(1, mask=True)]],
        )

    def test_grid_and_aperture(self):
        for policy in ("full", "checked", "selected"):
            for q in self.invalid:
                for op in (gradient_at, laplacian_at, gradient_laplacian_at, via_tiles_at):
                    with self.assertRaises(TypeError):
                        op(self.b, q, validation=policy)
                with self.assertRaises(TypeError):
                    aperture(self.b, q, 0, validation=policy)

    def test_flat_and_bound(self):
        with open_field(self.b) as v:
            for q in self.invalid:
                with self.assertRaises(TypeError):
                    take(self.b, q)
                with self.assertRaises(TypeError):
                    gather(v, q)
                with self.assertRaises(ValueError):
                    v.gather(q)
            with self.assertRaises(TypeError):
                v.window(np.ma.array(1, mask=True), 9)
            self.assertEqual(
                v.gather([np.array([1, 2])])().tobytes(), take(self.b, [[1, 2]]).tobytes()
            )

    def test_cycles(self):
        lst = []
        lst.append(lst)
        with self.assertRaises(TypeError):
            take(self.b, lst)
        with self.assertRaises(TypeError):
            gradient_laplacian_at(self.b, lst)
