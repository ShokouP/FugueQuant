"""Exhaustive oracles on small independent integer instances."""

from itertools import product
from random import Random
from unittest import TestCase

from fuguequant.allocation import Infeasible, by_bytes, solve


def exhaustive(rows, prices, lo, hi):
    best = None
    for x in product(range(3), repeat=len(rows)):
        cost = sum(prices[t] for t in x)
        if lo <= cost <= hi:
            value = sum(row[t] for row, t in zip(rows, x))
            candidate = (value, -cost)
            if best is None or best < candidate:
                best = candidate
    return best


class TestIntegerAllocation(TestCase):
    def test_oracle(self):
        rng = Random(60673)
        for _ in range(560):
            n = rng.randrange(0, 7)
            b = rng.randrange(2, 27)
            a = rng.randrange(1, b)
            prices = (0, a, b)
            rows = [tuple(rng.randrange(-30, 31) for _ in range(3)) for i in range(n)]
            hi = rng.randrange(-1, n * b + 2)
            lo = None if rng.getrandbits(1) else hi - rng.randrange(b)
            target = exhaustive(rows, prices, 0 if lo is None else lo, hi)
            if target is None:
                with self.assertRaises(Infeasible):
                    solve(rows, hi, lo, prices)
            else:
                answer = solve(rows, hi, lo, prices)
                self.assertEqual((answer.value, -answer.cost), target)
                self.assertEqual(sum(prices[l] for l in answer.levels), answer.cost)
                self.assertEqual(sum(row[l] for row, l in zip(rows, answer.levels)), answer.value)

    def test_real_prices(self):
        rows = [(0, 7, 8), (-5, 3, 9), (10, 9, -8), (0, 1, 50)]
        overhead = 139
        base = overhead + 258 * len(rows)
        for window in (True, False):
            for cap in range(base - 17, overhead + len(rows) * 1032 + 610, 19):
                best = exhaustive(
                    rows, (258, 520, 1032), cap - overhead - 511 if window else 0, cap - overhead
                )
                if best is None:
                    with self.assertRaises(Infeasible):
                        by_bytes(rows, base, cap, window=window)
                else:
                    q = by_bytes(rows, base, cap, window=window)
                    self.assertEqual((q.value, -(base + 2 * q.cost - overhead)), best)

    def test_constraints(self):
        with self.assertRaises(ValueError):
            solve([(0, False, 1)], 0)
        with self.assertRaises(ValueError):
            solve([(0, 1, 2)], 3, prices=(0, 1, 1))
        with self.assertRaises(ValueError):
            solve([(0, 1, 2)], 3, 0, (0, 1, 2))
        with self.assertRaises(ValueError):
            by_bytes([(0, 1, 2)], 10, 20, window=1)
        with self.assertRaises(Infeasible):
            solve([(0, 1, 2)], 2, 2, (0, 1, 3))
        self.assertEqual(by_bytes([(1, 1, 1)], 258, 1032).levels, (0,))
        self.assertEqual(by_bytes([(1, 1, 1)], 258, 1032, window=True).levels, (2,))
        self.assertEqual(solve([], 0).levels, ())
