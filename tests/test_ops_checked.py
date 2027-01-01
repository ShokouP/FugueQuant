"""Tests of the opt-in full check and of the fallback for physical values."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fqsci
from fqsci.query import NeedFull, run, take


class TestChecked(unittest.TestCase):
    def test_finite_packet_can_overflow_projection(self):
        # The independent review supplied this legal, deliberately extreme archive.
        x = np.zeros(256, dtype="<f4")
        x[128:] = (-1.0) ** np.arange(128) * np.finfo("<f4").max
        b = fqsci.dumps(x, level=16)
        pin = hashlib.sha256(b).hexdigest()
        for policy in ("full", "checked"):
            with self.assertRaises(FloatingPointError):
                take(b, [0], validation=policy, expected_sha256=pin)
        # A pin authenticates the bytes, not the range of every projected coordinate.
        with self.assertRaises(FloatingPointError):
            take(b, [128], validation="selected", expected_sha256=pin)

    def same(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertEqual(np.ma.isMaskedArray(a), np.ma.isMaskedArray(b))
        self.assertEqual(np.ma.getmaskarray(a).tobytes(), np.ma.getmaskarray(b).tobytes())
        self.assertEqual(np.ma.getdata(a).tobytes(), np.ma.getdata(b).tobytes())

    def test_policies_and_digest(self):
        x = np.random.default_rng(13018).normal(size=4117)
        for a in (x.astype("f4"), x, (x + 1j * x[::-1]).astype("c8"), x + 1j * x[::-1]):
            for d in (16, 32, 64):
                blob = fqsci.dumps(a, d)
                pin = hashlib.sha256(blob).hexdigest().upper()
                for source in (blob, bytearray(blob), memoryview(blob)):
                    q = [[0, 18, 4116], [4096, 100, 18]]
                    report = {}
                    self.same(
                        take(source, q, validation="checked", expected_sha256=pin, report=report),
                        take(blob, q),
                    )
                    self.assertEqual(report["reason"], "single-pass")
                    self.assertTrue(report["digest_checked"])
                    with self.assertRaises(ValueError):
                        take(source, q, validation="checked", expected_sha256="1" * 64)

    def test_protection_through_all_policies(self):
        from scipy.sparse import csr_matrix

        a = np.arange(1099, dtype="<f8")
        a[0] = -np.inf
        a[510] = np.nan
        c = a.astype("c16")
        c[1098] = complex(3, float("nan"))
        mask = np.arange(c.size) % 59 == 1
        for values in (
            a,
            c,
            np.ma.array(c, mask=mask),
            np.ma.array(a, mask=False),
            csr_matrix(c.reshape(7, -1)),
        ):
            original = fqsci.Field(values, {"units": "test"}, {"axis": np.arange(11, dtype="i4")})
            for d in (16, 32, 64):
                b = fqsci.dumps(original, d)
                ref = fqsci.loads(b)
                for policy in ("checked", "selected"):
                    z = run(b, lambda f: f, lambda v: self.fail("expected full"), validation=policy)
                    self.assertEqual(z.attrs, ref.attrs)
                    self.same(z.aux["axis"], ref.aux["axis"])
                    if getattr(values, "format", None) == "csr":
                        for obj in ("indices", "indptr", "data"):
                            self.same(getattr(z.values, obj), getattr(ref.values, obj))
                    else:
                        self.same(z.values, ref.values)

    def test_symmetric(self):
        from scipy.sparse import csr_matrix

        a = np.arange(11 * 27, dtype="f4").reshape(11, -1)
        with self.assertRaises(ValueError):
            fqsci.dumps(a @ a.T, mode="symmetric")
        for v, transform in [(np.fft.fftn(a), "hermitian"), (csr_matrix(a @ a.T), "symmetric")]:
            raw = fqsci.dumps(v, mode=transform)
            for mode in ("full", "checked", "selected"):
                self.same(take(raw, [0, 1, 14, 38], validation=mode), take(raw, [0, 1, 14, 38]))

    def test_fallback_mixed(self):
        p = fqsci.prepare(np.random.default_rng(129).normal(size=24040))
        info = p.plan()
        b = p.dumps(cap=(info["minimum"] + info["maximum"]) // 2)
        r = {}
        self.same(take(b, [0, 98, 24039], validation="checked", report=r), take(b, [0, 98, 24039]))
        self.assertEqual(r["reason"], "official-layout")

    def test_invalid_tail_and_directory(self):
        b = fqsci.dumps(np.arange(7651, dtype="<f4"), 16)
        for invalid in (
            b[:-2] + b"\x00\x7c",
            b[:-1],
            b + b"0",
            b.replace(b"descriptor", b"descriptOr", 1),
            b.replace(b'"format":1', b'"format":0', 1),
            b.replace(b"F32", b"F64", 1),
        ):
            for mode in ("full", "checked"):
                with self.assertRaises(ValueError):
                    take(invalid, 0, validation=mode)
        with self.assertRaises(ValueError):
            take(b, 1, validation="try")

    def test_fallback_on_invalid_tail(self):
        a = np.arange(16301, dtype="<f4")
        a[1] = np.nan
        for d in (16, 32, 64):
            b = fqsci.dumps(a, d)
            for mode in ("full", "checked", "selected"):
                with self.assertRaises(ValueError):
                    take(b[:-2] + b"\x00\x7c", 5, validation=mode)

    def test_no_state_after_callback(self):
        b = fqsci.dumps(np.arange(1552, dtype="f8"))

        def reject(v):
            v._mu[:] = 123.0
            raise NeedFull("re-read input")

        result = run(b, lambda f: f.values, reject, validation="selected")
        self.same(result, fqsci.loads(b).values)

    def test_replace_file_between_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "f.fq"
            last = None
            for shift in (0.0, 7.0):
                b = fqsci.dumps(shift + np.arange(911, dtype="f4"))
                path.write_bytes(b)
                for mode in ("full", "checked", "selected"):
                    self.same(take(path, 11, validation=mode), take(b, 11))
                    if last:
                        with self.assertRaises(ValueError):
                            take(path, 11, validation=mode, expected_sha256=last)
                last = hashlib.sha256(b).hexdigest()

    def test_decode_full_count(self):
        from fuguequant import _codec

        class Counter:
            def __init__(self):
                self.calls = []

            def decode(self, data, d, books):
                self.calls.append((len(data), d))
                return _codec.decode(data, d, books)

        for d in (16, 32, 64):
            b = fqsci.dumps(np.arange(65537, dtype="<f4"), d)
            first, second = Counter(), Counter()
            self.same(take(b, 0, backend=first), take(b, 0, backend=second, validation="checked"))
            self.assertGreater(len(second.calls), 0)
            self.assertEqual(first.calls, second.calls * 2)
