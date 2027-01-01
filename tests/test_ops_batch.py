"""No network, model files, compiler or GPU needed."""

import hashlib
import unittest

import numpy as np

import fqsci
import fuguequant as fq
from fqsci.windows import open_field
from fuguequant.archive import plan
from fuguequant.batch import iter_budgets, read_ranges
from fuguequant.progressive import field_products, field_ranges


class _Trace(fq.Reader):
    def __init__(self, source):
        self.spans = []
        super().__init__(source)

    def _read(self, pos, length):
        self.spans.append((pos, pos + length))
        return super()._read(pos, length)


def _ranges(n):
    return [(n - 1, n), (3, min(n, 129)), (0, 3), (3, 4), (n, n), (3, 4), (0, n)]


class Batches(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(18)

    def test_alternative_residual_dtypes_use_official_fallback(self):
        from fqsci.codec import DATA, META

        original = fqsci.dumps(fqsci.Field(self.rng.normal(size=(27, 37)).astype("<f4")))
        with fq.Reader(original) as source:
            side = source.tensor(META, native=True)
            residual = source.tensor(DATA)
        pick = np.array([0, 128, 257, 998, 3, 3])
        for data in (residual.astype("<f2"), fq.bf16_bits(residual)):
            for d in (16, 32, 64):
                buf = fq.dumps({META: side, DATA: data}, roles={META: 0, DATA: d})
                expected = fqsci.loads(buf).values.ravel()
                with open_field(buf) as field:
                    self.assertFalse(field.short_header)
                    sample = field.gather(pick)
                    full = field.window(0, 999)
                np.testing.assert_array_equal(sample(), expected[pick])
                np.testing.assert_array_equal(full(), expected)

    def test_mixed_budget_byte_identity_and_fields(self):
        s = {"w": self.rng.normal(size=(25, 128)).astype("<f4"), "r": np.arange(25)}
        roles = {"w": 16, "r": 0}
        layout = plan(s, roles=roles)
        budgets = [layout.cost(i) for i in range(layout.total + 1)]
        budgets += [(None, None), (None, budgets[0][1])]
        with self.assertRaises(ValueError):
            list(iter_budgets(s, [(budgets[0][0] - 1, None)], roles=roles))
        for lim in (0, 3200, 2**18):
            hit = 0
            for (b, r), (cap, fields) in zip(
                iter_budgets(s, budgets, roles=roles, cache_bytes=lim), budgets, strict=True
            ):
                self.assertEqual(fq.dumps(s, cap=cap, field_cap=fields, roles=roles), b)
                self.assertLessEqual(r["peak_payload_bytes"], lim)
                hit = r["hits"]
            self.assertEqual(lim == 0, hit == 0)

    def test_packet_union_both_profiles(self):
        cases = [
            ({"field": self.rng.normal(size=(31, 128)).astype("<f2")}, {"field": 32}, "standard"),
            (
                {
                    "prices": fq.bf16_bits(self.rng.normal(size=(25, 128))),
                    "exp": fq.bf16_bits(self.rng.normal(size=(2, 32, 32))),
                },
                {"prices": 128, "exp": 64},
                "qm41",
            ),
        ]
        for s, roles, prof in cases:
            lay = plan(s, roles=roles, profile=prof)
            caps = [(lay.cost(i)[0], None) for i in range(lay.total + 1)]
            for (blob, _), (cap, _) in zip(
                iter_budgets(s, caps, roles=roles, profile=prof), caps, strict=True
            ):
                self.assertEqual(blob, fq.dumps(s, cap=cap, roles=roles, profile=prof))
                with _Trace(blob) as r:
                    for name, x in s.items():
                        for native in (True, False):
                            pairs = _ranges(x.size)
                            ref = [r.read(name, a, b - a, native=native) for a, b in pairs]
                            r.spans.clear()
                            actual = read_ranges(r, name, pairs, native=native)
                            for y, z in zip(actual, ref, strict=True):
                                self.assertEqual(
                                    (y.dtype, y.shape, y.tobytes()), (z.dtype, z.shape, z.tobytes())
                                )
                            self.assertFalse(np.shares_memory(actual[3], actual[5]))
                            self.assertTrue(all(a[1] <= b[0] for a, b in zip(r.spans, r.spans[1:])))
                    with self.assertRaises(ValueError):
                        read_ranges(r, name, [(False, 1)])

    def test_sparse_requests_do_not_bridge_a_whole_packet(self):
        x = self.rng.normal(size=(32, 128)).astype("f4")
        b = fq.dumps({"x": x}, roles={"x": 64})
        with _Trace(b) as r:
            r.spans.clear()
            q = read_ranges(r, "x", [(4000, 4001), (0, 4), (2, 6), (72, 73)])
            self.assertEqual([len(v) for v in q], [1, 4, 4, 1])
            self.assertEqual([j - i for i, j in r.spans], [258, 258])

    def test_reused_generator_and_narrow_gap(self):
        def intervals():
            pair = [0, 0]
            for j in (2, 128, 255):
                pair[:] = j, j + 1
                yield pair

        x = np.arange(256, dtype=np.float16)
        for v in (x, fq.bf16_bits(x)):
            blob = fq.dumps({"a": v}, roles={"a": 16})
            with _Trace(blob) as reader:
                expected = [reader.read("a", lo, 1, native=True) for lo, _ in intervals()]
                reader.spans.clear()
                got = read_ranges(reader, "a", intervals(), native=True)
                self.assertEqual(len(reader.spans), 1)
                self.assertEqual([t.tobytes() for t in got], [t.tobytes() for t in expected])

    def test_raw_and_no_requests(self):
        b = fq.dumps({"z": np.arange(88, dtype="<i4")})
        with _Trace(b) as r:
            self.assertEqual(read_ranges(r, "z", []), [])
            r.spans.clear()
            q = read_ranges(r, "z", [(3, 5), (0, 1), (3, 5)])
            self.assertEqual([j - i for i, j in r.spans], [4, 8])
            self.assertEqual(q[0].tolist(), [3, 4])
            with self.assertRaises(ValueError):
                read_ranges(r, "z", [(3, 2)])

    def test_windows_mixed_complex(self):
        x = self.rng.normal(size=1235)
        x = (x + 1j * x[::-1]).astype("<c8")
        x[7] = np.nan
        p = fqsci.prepare(x)
        b = p.dumps(32, cap=p.plan(32)["minimum"])
        ref = fqsci.loads(b).values
        with open_field(b, expected_sha256=hashlib.sha256(b).hexdigest()) as r:
            self.assertGreater(len(set(r.levels)), 1)
            ids = np.array([[2, 1222, 2], [45, 61, 402]])
            query = r.gather(ids)
            ids.fill(0)
            segment = r.window(127, r.n)
            self.assertEqual(r.window(0, 0)().shape, (0,))
            self.assertEqual(r.gather(np.array([], np.int64))().shape, (0,))
            for bad in ([7], [-1], [len(x)], [1.5], [True]):
                with self.assertRaises(ValueError):
                    r.gather(bad)
        self.assertEqual(query().tobytes(), ref[[2, 1222, 2, 45, 61, 402]].tobytes())
        self.assertEqual(segment().tobytes(), ref[np.isfinite(ref)][127:].tobytes())
        with self.assertRaises(ValueError):
            r.window(0, 1)
        with self.assertRaises(ValueError):
            open_field(b, expected_sha256="0" * 64)

    def test_header_equivalence_and_short_f64(self):
        b = fqsci.dumps(np.arange(1231, dtype=np.float64), level=32)
        with open_field(b) as x, open_field(b, fast_header=False) as y:
            self.assertTrue(x.short_header)
            self.assertFalse(y.short_header)
            self.assertEqual(x.levels, y.levels)
            self.assertEqual(x.gather([])().shape, (0,))
            self.assertEqual(x.window(0, 1)().base, None)
            self.assertEqual(x.window(1002, 1231)().tobytes(), y.window(1002, 1231)().tobytes())

    def test_window_mask_and_local_validation(self):
        x = np.ma.array(np.arange(1701, dtype="<f4"), mask=np.arange(1701) == 91)
        b = fqsci.dumps(x, level=16)
        with open_field(b) as r:
            with self.assertRaises(ValueError):
                r.gather([90, 91])
            q = r.gather([2, 9, 90, 92, 2])
            self.assertEqual(q.packet_count, 1)
            self.assertEqual(q.packet_bytes, 258)
        self.assertEqual(q().tobytes(), fqsci.loads(b).values[[2, 9, 90, 92, 2]].tobytes())
        with open_field(b[:-2] + bytes.fromhex("007c")) as r:
            self.assertEqual(r.gather([2])()[0], q()[0])
            with self.assertRaises(ValueError):
                r.window(r.n - 1, r.n)()

    def test_progressive(self):
        x = self.rng.normal(size=(20, 59))
        v = self.rng.normal(size=(3, 59))
        for g in (None, 37):
            b = fq.encode_field(x, layers=(128, 64, 32, 16), group_size=g, outliers=5)
            with fq.FieldReader(b) as f:
                for i in (1, 2, 3, 4):
                    expected = f.read(layers=i).ravel()
                    ranges = _ranges(expected.size)
                    ya = field_ranges(f, ranges, layers=i)
                    for y, (a, h) in zip(ya, ranges, strict=True):
                        self.assertEqual(y.tobytes(), expected[a:h].tobytes())
                    z = np.stack([f.matvec(w, layers=i) for w in v])
                    self.assertEqual(field_products(f, v, layers=i).tobytes(), z.tobytes())
                with self.assertRaises(ValueError):
                    field_products(f, v, layers=5)
                with self.assertRaises(ValueError):
                    field_products(f, v[:, :-1])
                with self.assertRaises(ValueError):
                    field_ranges(f, [(0, x.size + 1)])


if __name__ == "__main__":
    unittest.main()
