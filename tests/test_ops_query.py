"""General gather, validation scope and reference fallback tests."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fqsci
from fqsci.query import NeedFull, run, take


class QueryTests(unittest.TestCase):
    def same(self, x, y):
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(x.dtype, y.dtype)
        self.assertEqual(np.ma.getmaskarray(x).tobytes(), np.ma.getmaskarray(y).tobytes())
        self.assertEqual(np.ma.getdata(x).tobytes(), np.ma.getdata(y).tobytes())

    def test_gather_real_complex_and_tail(self):
        rng = np.random.default_rng(8245)
        for dtype in ("<f4", "<f8", "<c8", "<c16"):
            a = rng.normal(size=(29, 37))
            if "c" in dtype:
                a = a + 1j * rng.normal(size=a.shape)
            for d in (16, 32, 64):
                blob = fqsci.dumps(a.astype(dtype), d)
                expected = fqsci.loads(blob).values.reshape(-1)
                for idx in (
                    [],
                    0,
                    [[0, 128, 127], [1024, a.size - 1, 127]],
                    np.empty((3, 0), np.uint64),
                    np.arange(1010, -1, -31),
                ):
                    query = np.asarray(idx, dtype=np.int64)
                    wanted = expected[query.reshape(-1)].reshape(query.shape)
                    rep = {}
                    self.same(take(blob, idx, report=rep), wanted)
                    self.assertEqual(rep["route"], "full")
                    self.same(take(blob, idx, validation="selected", report=rep), wanted)
                    self.assertEqual(rep["route"], "selected")

    def test_mixed_budget(self):
        a = np.arange(16001, dtype="f8")
        obj = fqsci.prepare(a)
        bill = obj.plan()
        blob = obj.dumps(cap=(bill["minimum"] + bill["maximum"]) // 2)
        probe = np.arange(0, a.size, 51)
        self.same(take(blob, probe), take(blob, probe, validation="selected"))

    def test_use_physical_coordinates(self):
        from scipy.sparse import csr_matrix

        a = np.arange(399, dtype="<f4").reshape(19, 21)
        data = csr_matrix(a @ a.T)
        blob = fqsci.dumps(data, mode="symmetric")
        rep = {}
        pos = [0, 21, 51, data.size - 1]
        result = take(blob, pos, validation="selected", report=rep)
        self.same(result, fqsci.loads(blob).values.data[pos])
        self.assertEqual((rep["route"], rep["reason"]), ("full", "transform"))

    def test_mask_and_nonfinite_values(self):
        a = np.arange(406, dtype="f4")
        a[22] = np.nan
        a[101] = np.inf
        x = np.ma.array(a, mask=np.arange(406) % 8 == 0)
        for field, cause in [(a, "nonfinite"), (x, "mask")]:
            blob = fqsci.dumps(field)
            for idx in (0, 22, [22, 22, 101, 16, 3, 0]):
                rep = {}
                y = take(blob, idx, validation="selected", report=rep)
                self.same(y, take(blob, idx))
                self.assertEqual((rep["reason"], rep["route"]), (cause, "full"))

    def test_typed_indices(self):
        b = fqsci.dumps(np.arange(15, dtype="f4"))
        for policy in ("full", "selected"):
            for err in (
                False,
                [True, 0],
                [[0, 1], [2, np.bool_(False)]],
                [1.2],
                np.ma.array([0, 1], mask=[False, True]),
                np.array([], np.float64),
            ):
                with self.assertRaises(TypeError):
                    take(b, err, validation=policy)
            for err in (-1, [15], np.array([2**64 - 1], np.uint64)):
                with self.assertRaises(IndexError):
                    take(b, err, validation=policy)
        with self.assertRaises(ValueError):
            take(b, [0], validation="try")
        with self.assertRaises(TypeError):
            take(b, [0], report=[])

    def test_path_change_and_digest(self):
        a = fqsci.dumps(np.zeros(205, "f4"))
        b = fqsci.dumps(np.ones(205, "f4"))
        pin = hashlib.sha256(a).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a space 数据.fq"
            path.write_bytes(a)
            for src in (path, str(path), a, bytearray(a), memoryview(a)):
                for policy in ("full", "selected"):
                    rep = {}
                    v = take(src, 4, validation=policy, expected_sha256=pin.upper(), report=rep)
                    self.assertTrue(rep["digest_checked"])
                    self.assertEqual(v.item(), 0.0)
            path.write_bytes(b)
            for policy in ("full", "selected"):
                self.assertEqual(take(path, 4, validation=policy).item(), 1.0)
                with self.assertRaises(ValueError):
                    take(path, 4, validation=policy, expected_sha256=pin)

    def test_damaged_packet_and_untouched_packet(self):
        b = fqsci.dumps(np.arange(1337, dtype="f4"), 16)
        bad = b[:-2] + bytes((0, 124))  # final half-precision gain is now infinite
        with self.assertRaises(ValueError):
            take(bad, 0)
        with self.assertRaises(ValueError):
            take(bad, 1336, validation="selected")
        with self.assertRaises(ValueError):
            take(bad, 0, validation="selected", expected_sha256=hashlib.sha256(b).hexdigest())
        self.same(take(bad, 0, validation="selected"), take(b, 0))
        for policy in ("full", "selected"):
            for short in (b[:-1], b[1:], b"", b + b"xx"):
                with self.assertRaises(ValueError):
                    take(short, 0, validation=policy)

    def test_explicit_fallback_only(self):
        b = fqsci.dumps(np.arange(113, dtype="f8"))
        rep = {}

        def local(view):
            raise NeedFull("test fallback")

        def error(view):
            raise ArithmeticError("no silent error masking")

        def full(field):
            return field.values

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.fq"
            p.write_bytes(b)
            self.same(run(p, full, local, validation="selected", report=rep), fqsci.loads(b).values)
            self.assertEqual((rep["route"], rep["reason"]), ("full", "test fallback"))
            with self.assertRaises(ArithmeticError):
                run(p, full, error, validation="selected")
            self.same(run(p, full, error), fqsci.loads(b).values)

    def test_csr_storage(self):
        from scipy.sparse import csr_matrix

        x = csr_matrix(np.diag(np.arange(1, 44, dtype="f4")))
        b = fqsci.dumps(x)
        pos = [3, 0, x.nnz - 1]
        self.same(take(b, pos, validation="selected"), fqsci.loads(b).values.data[pos])
        with self.assertRaises(IndexError):
            take(b, x.nnz, validation="selected")
