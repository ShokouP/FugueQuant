"""Opt-in conformance checks for the public packet ABI. No model inputs."""

import ctypes as ct
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant import _codec
from fuguequant.layout import settings

BOOKS = settings("qm41")
PACKETS = {16: (256, 258), 32: (256, 130), 64: (1024, 258), 128: (128, 18)}
LIBRARY = os.environ.get("FQ_ABI_LIBRARY")


def _ordered_dot(weights, x):
    # Explicit additions mirror the C loop. Python 3.12's sum is compensated.
    total = 0.0
    for a, b in zip(weights, x, strict=True):
        total += float(a) * float(b)
    return total


class NativeConstants(unittest.TestCase):
    def test_codebook(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "native" / "generate_tables.py"
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(script)], check=True, capture_output=True
        )


@unittest.skipUnless(LIBRARY, "set FQ_ABI_LIBRARY to a trusted, locally built packet library")
class PacketABI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = lib = ct.CDLL(str(Path(LIBRARY).resolve(strict=True)))
        size, u32, ptr = ct.c_size_t, ct.c_uint32, ct.c_void_p
        lib.fq_abi_version.argtypes = []
        lib.fq_abi_version.restype = u32
        lib.fq_status_string.argtypes = [ct.c_int]
        lib.fq_status_string.restype = ct.c_char_p
        for f in (lib.fq_packet_bytes, lib.fq_packet_values):
            f.argtypes = [u32]
            f.restype = size
        for f in (lib.fq_decode_f32, lib.fq_decode_bf16, lib.fq_dot_f32):
            f.argtypes = [ptr, size, size, u32, size, size, ptr]
            f.restype = ct.c_int
        lib.fq_dot_f32.argtypes = [ptr, size, size, u32, size, size, ptr, ct.POINTER(ct.c_double)]

    def _slice(self, data, offset, d, first, seq):
        n = len(seq)
        sig = (data, len(data), offset, d, first, n)
        for kind, fn, ref in (
            ("<u4", self.lib.fq_decode_f32, seq.view("<u4")),
            ("<u2", self.lib.fq_decode_bf16, fq.bf16_bits(seq)),
        ):
            out = np.full(n + 2, 0xABCD, kind)
            self.assertEqual(fn(*sig, out[1:].ctypes.data), 0)
            self.assertEqual((int(out[0]), int(out[-1])), (0xABCD, 0xABCD))
            np.testing.assert_array_equal(out[1:-1], ref)
        x = np.random.default_rng(123 + n).standard_normal(n).astype("<f4")
        dot = ct.c_double(-1)
        self.assertEqual(self.lib.fq_dot_f32(*sig, x.ctypes.data, ct.byref(dot)), 0)
        self.assertEqual(dot.value, _ordered_dot(seq, x))

    def test_metadata(self):
        self.assertEqual(self.lib.fq_abi_version(), 1)
        for d, (n, b) in PACKETS.items():
            self.assertEqual(self.lib.fq_packet_values(d), n)
            self.assertEqual(self.lib.fq_packet_bytes(d), b)
        for d in (0, 7, 31, 256):
            self.assertEqual(self.lib.fq_packet_bytes(d), 0)
            self.assertEqual(self.lib.fq_packet_values(d), 0)
        self.assertEqual(self.lib.fq_status_string(0), b"success")
        for code in range(1, 7):
            self.assertNotEqual(self.lib.fq_status_string(code), self.lib.fq_status_string(-1))

    def test_python_encoder_and_unaligned_offsets(self):
        rng = np.random.default_rng(792)
        for d, (unit, _) in PACKETS.items():
            for data in (np.zeros(1024, "<f4"), rng.normal(size=1024).astype("<f4")):
                encoded = fq.encode_group(data, d)
                buf = b"odd" + encoded + encoded
                seq = np.tile(fq.decode_group(encoded, d), 2)
                for start, stop in ((0, 1024), (unit - 3, unit + 7), (1027, 2021), (2047, 2048)):
                    with self.subTest(d=d, start=start):
                        self._slice(buf, 3, d, start, seq[start:stop])

    def test_code_domain_boundaries_gains_and_centered_wrap(self):
        rng = np.random.default_rng(113)
        for d, (unit, width) in PACKETS.items():
            q = int(BOOKS[str(d)]["q"])
            words = [0, 1, q - 1, q // 2, q // 2 + 1]
            words.extend(int.from_bytes(rng.bytes(16), "little") % q for _ in range(70))
            packets = []
            for i, g in enumerate((0x3C00, 0, 0x8000, 1, 0x03FF, 0x0400, 0x7BFF, 0x3555)):
                w = [words[(i + j) % len(words)] for j in range((width - 2) // 16)]
                packets.append(
                    b"".join(v.to_bytes(16, "little") for v in w) + g.to_bytes(2, "little")
                )
            payload = b"".join(packets)
            reference = _codec.decode(payload, d, BOOKS)
            self.assertEqual(reference.size, unit * len(packets))
            self._slice(payload, 0, d, 0, reference)

    def test_real_archive_runs_tails_and_split_rows(self):
        rng = np.random.default_rng(418)
        weights = rng.standard_normal((5, 701)).astype("<f4")
        roles = {"w": 32}
        layout = fq.Layout.from_specs({"w": ("F32", weights.shape)}, roles=roles)
        buf = fq.dumps({"w": weights}, roles=roles, cap=layout.cost(1)[0])
        with fq.Reader(buf) as r:
            ref = r.read("w")
            self.assertEqual([p.d for p in r.runs["w"]], [32, 64, 32])
            for part in r.runs["w"]:
                self._slice(buf, part.offset, part.d, 0, ref[part.pos : part.pos + part.n])
            x = rng.normal(size=701).astype("<f4")
            for row in range(5):
                start = row * len(x)
                end = start + len(x)
                total = expected = 0.0
                for part in r.runs["w"]:
                    a, b = max(start, part.pos), min(end, part.pos + part.n)
                    if a >= b:
                        continue
                    v = x[a - start : b - start]
                    out = ct.c_double()
                    rc = self.lib.fq_dot_f32(
                        buf,
                        len(buf),
                        part.offset,
                        part.d,
                        a - part.pos,
                        b - a,
                        v.ctypes.data,
                        ct.byref(out),
                    )
                    self.assertEqual(rc, 0)
                    expected += _ordered_dot(ref[a:b], v)
                    total += out.value
                self.assertEqual(total, expected)
        table = fq.bf16_bits(rng.standard_normal((11, 128)))
        buf = fq.dumps({"w": table}, roles={"w": 128}, profile="qm41")
        with fq.Reader(buf) as r:
            self.assertEqual([p.n for p in r.runs["w"]], [1024, 384])
            for part in r.runs["w"]:
                self._slice(buf, part.offset, part.d, 0, r.read("w", part.pos, part.n))

    def test_invalid_ranges_codes_and_vectors_do_not_commit_output(self):
        lib = self.lib
        data = bytes(36)
        dest = np.full(1024, -9.0, "<f4")
        huge = ct.c_size_t(-1).value
        for args, code in (
            ((None, 36, 0, 128, 0, 1), 1),
            ((data, 36, 0, 128, 0, 0), 1),
            ((data, 36, 0, 0, 0, 1), 2),
            ((data, 36, huge, 128, 0, 1), 3),
            ((data, 36, 0, 128, huge, 7), 3),
            ((data, 36, 0, 128, 0, huge), 3),
            ((data, 36, 1, 128, 127, 2), 3),
            ((data, 36, 0, 128, 256, 1), 3),
        ):
            self.assertEqual(lib.fq_decode_f32(*args, dest.ctypes.data), code)
        self.assertEqual(lib.fq_decode_bf16(data, 36, 0, 128, 0, 1, None), 1)
        for d, (unit, width) in PACKETS.items():
            q = int(BOOKS[str(d)]["q"])
            for last_word, gain, code in (
                (q, 0, 4),
                (2**127, 0, 4),
                (0, 0x7C00, 5),
                (0, 0xFC00, 5),
                (0, 0x8001, 5),
                (0, 0x7FFF, 5),
            ):
                bad = (
                    bytes(2 * width - 18)
                    + last_word.to_bytes(16, "little")
                    + gain.to_bytes(2, "little")
                )
                args = (bad, len(bad), 0, d, unit - 1, 2)
                self.assertEqual(lib.fq_decode_f32(*args, dest.ctypes.data), code)
                self.assertEqual(lib.fq_decode_bf16(*args, dest.ctypes.data), code)
                dot = ct.c_double(37)
                self.assertEqual(lib.fq_dot_f32(*args, dest.ctypes.data, ct.byref(dot)), code)
                self.assertEqual(dot.value, 37)
        self.assertTrue((dest == -9).all())
        for invalid in (np.nan, np.inf, -np.inf):
            vec = np.array([1, invalid], "<f4")
            dot = ct.c_double(42)
            self.assertEqual(
                lib.fq_dot_f32(data, 36, 0, 128, 0, 2, vec.ctypes.data, ct.byref(dot)), 6
            )
            self.assertEqual(dot.value, 42)


if __name__ == "__main__":
    unittest.main()
