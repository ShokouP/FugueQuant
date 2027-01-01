"""Logical windows test the output contract without any downloaded files."""

import unittest

import numpy as np

import fuguequant as fq
from fuguequant.batch import read_ranges
from fuguequant.intervals import IntervalPlan, field_windows, table_windows
from fuguequant.progressive import field_ranges


class Intervals(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7023)

    def same(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b, strict=True):
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(x.dtype, y.dtype)
            self.assertEqual(x.tobytes(), y.tobytes())
        for i, x in enumerate(a):
            for y in a[:i]:
                self.assertFalse(np.shares_memory(x, y))

    def test_plan_validation(self):
        self.assertEqual(IntervalPlan(0, []).covered, 0)
        self.assertEqual(IntervalPlan(17, [(1, 17), (2, 16), (0, 2)]).covered, 17)
        for n in (-1, 1.0, True):
            with self.assertRaises(ValueError):
                IntervalPlan(n, [])
        for bad in ([(3, 2)], [(-1, 2)], [(2, 12)], [(True, 3)], [(4.0, 5)], [(1, 1, 2)]):
            with self.assertRaises(ValueError):
                IntervalPlan(10, bad)
        with self.assertRaises(TypeError):
            table_windows(None, "x", [])
        with self.assertRaises(TypeError):
            field_windows(None, [])

    def test_overlaps_and_gaps(self):
        ranges = [(324, 399), (7, 256), (12, 20), (399, 422), (7, 256), (1025, 1031)]
        plan = IntervalPlan(1031, iter(ranges))
        self.assertEqual(plan.covered, 249 + 98 + 6)
        x = self.rng.normal(size=1031)
        for raw, d in ((x.astype("<f2"), 16), (fq.bf16_bits(x), 64), (x.astype("<f4"), 32)):
            with fq.Reader(fq.dumps({"x": raw}, roles={"x": d})) as r:
                for native in (True, False):
                    expected = [r.read("x", i, j - i, native=native) for i, j in ranges]
                    self.same(plan.read(r, "x", native=native), expected)
                    self.same(table_windows(r, "x", iter(ranges), native=native), expected)

    def test_table_empty_and_uncompressed(self):
        x = np.arange(507, dtype="<i4")
        with fq.Reader(fq.dumps({"x": x}, roles={"x": 0})) as r:
            for spans in ([], [(0, 0)], [(11, 11), (2, 18), (507, 507), (18, 22)]):
                self.same(table_windows(r, "x", spans), read_ranges(r, "x", spans))
            with self.assertRaises(ValueError):
                IntervalPlan(506, []).read(r, "x")

    def test_progressive_and_protected(self):
        spans = [(3, 13), (181, 190), (182, 202), (9, 9), (8, 11), (0, 3), (19, 23)]
        plan = IntervalPlan(319, spans)
        for g in (None, 17):
            for _ in range(2):
                x = self.rng.normal(size=(11, 29))
                x[0, 7] = 19.0
                data = fq.encode_field(x, layers=(128, 64, 32, 16), group_size=g, outliers=5)
                with fq.FieldReader(data) as r:
                    for levels in (1, 2, 3, 4):
                        a = r.read(layers=levels).ravel()
                        expected = [a[i:j] for i, j in spans]
                        self.same(plan.field(r, layers=levels), expected)
                        self.same(field_windows(r, spans, layers=levels), expected)
                    self.same(field_windows(r, []), [])
                    with self.assertRaises(ValueError):
                        plan.field(r, layers=0)
                    with self.assertRaises(ValueError):
                        IntervalPlan(318, spans).field(r)

    def test_random_against_previous(self):
        n = 1067
        x = self.rng.normal(size=n)
        data = fq.encode_field(x, layers=(64, 16), group_size=51, outliers=3)
        with fq.FieldReader(data) as r:
            for _ in range(10):
                pairs = self.rng.integers(0, n + 1, size=(18, 2))
                spans = [tuple(sorted(map(int, a))) for a in pairs]
                self.same(field_windows(r, spans), field_ranges(r, spans))
