"""Stable structural sequences. Original suite and calibration are unchanged."""

from array import array
from collections import UserList, deque
import unittest

import numpy as np

import fqsci
from fqsci import products, coalesced
from fqsci.combined import gradient_laplacian_at, via_tiles_at
from fqsci.grid_queries import gradient_at, laplacian_at
from fqsci.photometry import aperture
from fqsci.query import take
from fqsci.windows import open_field


class ArrayLike:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        return self.data[key]

    def __len__(self):
        return len(self.data)


class SequenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = fqsci.dumps(np.arange(360, dtype="f4").reshape(18, 20))
        cls.policies = ("full", "checked", "selected")
        m = np.ma.array([7, 8], mask=[True, False])
        cls.invalid = (
            deque([m]),
            [deque([True, 2])],
            UserList([UserList([np.bool_(False), 2])]),
            ArrayLike([[np.array(True), 2]]),
            [array("l", [2, 3]), ArrayLike([3, np.ma.masked])],
            ArrayLike([deque([m])]),
            [memoryview(np.array([True, False])), array("i", [8, 3])],
        )

    def test_structural_rejection(self):
        for policy in self.policies:
            for value in self.invalid:
                for op in (take, gradient_at, laplacian_at, gradient_laplacian_at, via_tiles_at):
                    with self.assertRaises(TypeError):
                        op(self.b, value, validation=policy)
                with self.assertRaises(TypeError):
                    aperture(self.b, value, 0, validation=policy)

    def test_unchanged_coordinates(self):
        sample = [[7, 8], [4, 2]]
        for p in self.policies:
            for value in (deque(sample), UserList(sample), ArrayLike(sample), memoryview(np.array(sample))):
                for op in (take, gradient_at, laplacian_at):
                    x = op(self.b, sample, validation=p)
                    y = op(self.b, value, validation=p)
                    np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(
                    aperture(self.b, value, 0, validation=p), aperture(self.b, sample, 0, validation=p)
                )

    def test_bound_gather(self):
        with open_field(self.b) as v:
            for x in self.invalid:
                with self.assertRaises(TypeError):
                    coalesced.gather(v, x)
                with self.assertRaises(ValueError):
                    v.gather(x)
            for x in (array("i", range(9)), range(9), deque(range(9))):
                np.testing.assert_array_equal(v.gather(x)(), take(self.b, np.arange(9)))

    def test_structural_cycles(self):
        for node in (deque(), UserList()):
            node.append(node)
            with self.assertRaises(TypeError):
                take(self.b, node)
            with self.assertRaises(TypeError):
                products.matmul(self.b, node)

    def test_rhs_with_mask(self):
        for p in self.policies:
            for op in (products.matmul, coalesced.matmul):
                for seq in (deque, UserList, ArrayLike):
                    x = seq([np.ma.array([i, i + 1], mask=[i == 0, False]) for i in range(20)])
                    with self.assertRaises(TypeError):
                        op(self.b, x, validation=p)
                    a = [[i, complex(i, -i)] for i in range(20)]
                    np.testing.assert_array_equal(
                        op(self.b, seq(a), validation=p), op(self.b, np.asarray(a), validation=p)
                    )

    def test_bool_in_rhs_before_promotion(self):
        data = fqsci.dumps(np.ones((1, 2)))
        for op in (products.matmul, coalesced.matmul):
            for x in ([True, 2], [memoryview(np.array([True])), [2]], [np.array(False), 2]):
                with self.assertRaises(TypeError):
                    op(data, x)
            np.testing.assert_array_equal(op(data, [1, 2]), [3.0])
