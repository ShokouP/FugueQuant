"""Reference, native and mixed-layout compressed matrix products."""

import os
import struct
import unittest
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant import _codec
from fuguequant.layout import TARIFF, settings
from fuguequant.native import Native

LIBRARY = os.environ.get("FQ_TEST_LIBRARY")


def backends():
    yield None
    if LIBRARY:
        yield Native(LIBRARY)


class MatrixProducts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(199)
        self.books = settings("qm41")

    def assert_product(self, got, a, x):
        # Account for FP32 inverse Walsh, the different summation order
        # and cancellation. Test against the decoded matrix, not its source.
        x = np.asarray(x, dtype="f4")
        ref = a.astype(np.float64) @ x
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.shape, (len(a),))
        np.testing.assert_allclose(got, ref, atol=8e-5, rtol=2e-5)

    def test_bind_all_packet_rates_including_padding(self):
        for d in TARIFF:
            payload = fq.encode_group(self.rng.normal(size=1024).astype("f4"), d)
            flat = fq.decode_group(payload, d)
            unit, width, _ = TARIFF[d]
            for rows, cols in ((1, 1024), (16, 64), (32, 32), (64, 16), (5, 111), (1, 1)):
                n = rows * cols
                raw = bytearray(payload[: (n + unit - 1) // unit * width])
                x = self.rng.normal(size=2 * cols)[::2]
                y = flat[:n].reshape(rows, cols)
                for backend in backends():
                    bound = fq.bind_packets(memoryview(raw), d, [rows, cols], backend=backend)
                    self.assertEqual(bound.nbytes, len(raw))
                    self.assert_product(bound @ x, y, x)
                    self.assert_product(bound.matvec(-x), y, -x)
                    if backend is not None:
                        self.assert_product(backend.matvec(raw, d, (rows, cols), x), y, x)
                raw[:] = b"\xff" * len(raw)
                self.assert_product(bound @ x, y, x)

    def test_mixed_precision_crosses_rows_and_survives_close(self):
        a = self.rng.standard_normal((51, 96), dtype=np.float32)
        state = {"w": a}
        layout = fq.plan(state, roles={"w": 32})
        buf = fq.dumps(state, roles={"w": 32}, cap=layout.cost(2)[0])
        ref = fq.unpack(buf)["w"]
        x = self.rng.normal(size=96)
        for backend in backends():
            with fq.Reader(buf, backend=backend) as f:
                self.assertEqual([r.d for r in f.runs["w"]], [32, 64, 32])
                with (
                    patch.object(f, "tensor", side_effect=AssertionError),
                    patch.object(f, "read", side_effect=AssertionError),
                ):
                    b = f.bind("w")
                    self.assertEqual(b.shape, a.shape)
                    self.assert_product(f.matvec("w", x), ref, x)
            # Binding is independent of the file. No repeat validation, no
            # call through the ordinary decode entry point, even on tails.
            with (
                patch.object(_codec, "validate", side_effect=AssertionError),
                patch.object(_codec, "decode", side_effect=AssertionError),
            ):
                self.assert_product(b @ x, ref, x)

    def test_expert_slices_cross_packet_boundaries(self):
        for profile, shape in (("standard", (4, 9, 37)), ("qm41", (3, 16, 128))):
            state = {"e": fq.bf16_bits(self.rng.normal(size=shape))}
            opt = {"roles": {"e": 64}, "profile": profile}
            layout = fq.plan(state, **opt)
            buf = fq.dumps(state, cap=layout.cost(1)[0], **opt)
            x = self.rng.normal(size=shape[-1])
            ref = fq.unpack(buf)["e"]
            for backend in backends():
                with fq.Reader(buf, backend=backend) as r:
                    for i in range(shape[0]):
                        self.assert_product(r.bind("e", expert=i) @ x, ref[i], x)
                        self.assert_product(r.matvec("e", x, expert=i), ref[i], x)
                        selected = slice(1, -2)
                        self.assert_product(
                            r.bind("e", expert=i, rows=selected) @ x, ref[i, selected], x
                        )
                        self.assert_product(
                            r.matvec("e", x, expert=i, rows=selected), ref[i, selected], x
                        )
                    for bad in (1, slice(4, 3), slice(None, None, 2)):
                        with self.assertRaises(ValueError):
                            r.bind("e", expert=0, rows=bad)
                    for bad in (None, True, -1, shape[0]):
                        with self.assertRaises(ValueError):
                            r.bind("e", expert=bad)

    def test_read_two_rows_requests_only_one_packet(self):
        name = "expert"
        x = self.rng.standard_normal((2, 16, 512))
        data = fq.dumps({name: fq.bf16_bits(x)}, roles={name: 64}, profile="qm41")
        v = self.rng.standard_normal(512)
        for backend in backends():
            with fq.Reader(data, backend=backend) as r:
                ref = r.read(name, 16 * 512 + 1024, 1024).reshape(2, 512)
                offset = r.runs[name][0].offset + 9 * 258
                with patch.object(r, "_read", wraps=r._read) as read:
                    op = r.bind(name, expert=1, rows=slice(2, 4))
                    read.assert_called_once_with(offset, 258)
                    self.assertEqual(op.nbytes, 258)
                    self.assert_product(op @ v, ref, v)
                    self.assert_product(op @ -v, -ref, v)
                    self.assertEqual(read.call_count, 1)

    def test_raw_and_qm41(self):
        x = self.rng.normal(size=128)
        state = {
            "p": fq.bf16_bits(self.rng.normal(size=(12, 128))),
            "i": np.ones((2, 128), "i2"),
            "x": fq.bf16_bits(self.rng.normal(size=(4, 128))),
        }
        buf = fq.dumps(state, roles={"p": 128, "x": 0}, profile="qm41")
        for backend in backends():
            with fq.Reader(buf, backend=backend) as r:
                for k in state:
                    self.assert_product(r.matvec(k, x), r.tensor(k), x)
                    self.assert_product(r.bind(k) @ x, r.tensor(k), x)

    def test_reject_invalid_query_and_packets(self):
        p = fq.encode_group(np.zeros(1024, "f4"), 64)
        matrix = fq.bind_packets(p, 64, (32, 32))
        for invalid in (np.ones((1, 32)), np.ones(33), np.full(32, np.nan), np.ones(32, "c8")):
            with self.assertRaises(ValueError):
                matrix @ invalid
        for shape in ((0, 1), (-1, 1), (1, 1025), (True, 1), (4,), (), (2, 2.0)):
            with self.assertRaises(ValueError):
                fq.bind_packets(p, 64, shape)
        for d, (span, width, _) in TARIFF.items():
            q = int(self.books[str(d)]["q"])
            valid = bytes(width)
            for bad in (
                valid[:-1],
                valid[:-2] + b"\x00\xfc",
                valid[:-2] + b"\x00\xbc",
                q.to_bytes(16, "little") + valid[16:],
                b"\xff" * 16 + valid[16:],
            ):
                for backend in backends():
                    with self.assertRaises(ValueError):
                        fq.bind_packets(bad, d, (1, span), backend=backend)
                    if backend:
                        with self.assertRaises(ValueError):
                            backend.decode(bad, d, self.books)

    @unittest.skipUnless(LIBRARY, "optional CPU backend")
    def test_random_legal_words_and_seams(self):
        lib = Native(LIBRARY)
        for d, (span, width, _) in TARIFF.items():
            q = int(self.books[str(d)]["q"])
            words = [0, 1, q // 2 - 1, q // 2, q // 2 + 1, q - 1]
            words += [int.from_bytes(self.rng.bytes(16), "little") % q for _ in range(8192)]
            packets = []
            for i in range(257):
                start = i * (span // d)
                gain = (0, -0.0, 2**-24, 1.0, 65504)[i % 5]
                body = b"".join(k.to_bytes(16, "little") for k in words[start : start + span // d])
                packets.append(body + struct.pack("<e", gain))
            data = b"".join(packets)
            self.assertEqual(len(data), 257 * width)
            expected = _codec.decode(data, d, self.books)
            got = lib.decode(data, d, self.books)
            self.assertEqual(got.tobytes(), expected.tobytes())

    @unittest.skipUnless(LIBRARY, "optional CPU backend")
    def test_interleaved_dot_rows_and_odd_last_row(self):
        from fuguequant.native import _table

        lib = Native(LIBRARY)
        # Cover many rows per packet, packets crossing row boundaries,
        # and an odd number of rows with several packets per row.
        for d in (64, 128):
            span, width, _ = TARIFF[d]
            table, beta, _ = _table(d)
            data = fq.bf16_bits(self.rng.standard_normal(7 * 3072))
            payload = lib.encode(data.tobytes(), d, self.books)
            for cols in sorted({d, 2 * d, 3 * d, 512, 1024, 3072}):
                n = 7 * 3072 // cols
                packets = n * cols // span
                buf = payload[: packets * width]
                x = self.rng.standard_normal(cols, dtype=np.float32)
                rot = lib._rotate(x)
                expected = np.empty(n, dtype="<f4")
                # The original ABI contracts whole rows in the Walsh basis.
                rc = lib._lib.read35(
                    d,
                    packets,
                    cols,
                    buf,
                    table.ctypes.data,
                    beta,
                    expected.ctypes.data,
                    rot.ctypes.data,
                )
                self.assertEqual(rc, 0)
                actual = lib.bind(buf, d, (n, cols)) @ x
                if lib.fused:
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                dense = _codec.decode(buf, d, self.books).reshape(n, cols)
                self.assert_product(actual, dense, x)

    @unittest.skipUnless(LIBRARY, "optional CPU backend")
    def test_long_run_stream_alignment_and_no_dense_path(self):
        lib = Native(LIBRARY)
        if not lib.fused:
            self.skipTest("pre-extension CPU library")
        for d in TARIFF:
            rows, cols = (1024, 128) if d == 128 else (229, 320)
            x = self.rng.normal(size=cols)
            a = fq.bf16_bits(self.rng.normal(size=(rows, cols)))
            prof = "qm41" if d == 128 else "standard"
            buf = fq.dumps({"m": a}, roles={"m": d}, profile=prof, backend=lib)
            with fq.Reader(buf, backend=lib) as r:
                ref = r.tensor("m")
                with patch.object(lib, "decode", side_effect=AssertionError):
                    self.assert_product(r.matvec("m", x), ref, x)
                    bound = r.bind("m")
                    with patch.object(lib, "_validate", side_effect=AssertionError):
                        self.assert_product(bound @ x, ref, x)
                        self.assert_product(bound @ (-x), ref, -x)
