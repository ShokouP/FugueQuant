"""Packed inference tests. The optional interpreter requires no GPU."""

import importlib.util
import os
import unittest
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant.layout import settings

HAS_TORCH = importlib.util.find_spec("torch") is not None


def matrix(d, *, shape=None):
    if shape is None:
        shape = (9, 128) if d == 128 else (4, 311)
    values = np.random.default_rng(948 + d).normal(size=shape).astype("f4")
    if d == 128:
        return fq.dumps({"w": fq.bf16_bits(values)}, roles={"w": d}, profile="qm41")
    return fq.dumps({"w": values}, roles={"w": d})


def seam_matrix(d):
    blob = bytearray(matrix(d, shape=(2, 128)))
    q = int(settings("qm41")[str(d)]["q"])
    with fq.open(blob) as reader:
        (r,) = reader.runs["w"]
    for j in range((r.size - 2) // 16):
        h = (q // 2 + (j % 2)).to_bytes(16, "little")
        off = r.offset + 16 * j
        blob[off : off + 16] = h
    blob[-2:] = b"\x00\x3c"
    return bytes(blob)


def padded_pair(d):
    # The final 25 Walsh lanes of a must affect its last 7 real values,
    # without changing the sign of the corresponding lanes in b.
    arrays = {k: np.arange(39, dtype="f4").reshape(3, 13) for k in ("a", "b")}
    blob = bytearray(fq.dumps(arrays, roles={"a": d, "b": d}))
    q = int(settings("qm41")[str(d)]["q"])
    with fq.open(blob) as r:
        (span,) = r.runs["a"]
    for j in range(64 // d):
        off = span.offset + 16 * j
        blob[off : off + 16] = (q // 2 + j % 2).to_bytes(16, "little")
    blob[span.offset + span.size - 2 : span.offset + span.size] = b"\x00\x3c"
    return bytes(blob)


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestPacked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from fuguequant.runtime import PackedLinear

        cls.torch = torch
        cls.factory = PackedLinear

    def check_matrix(self, data, names, **kwargs):
        t = self.torch
        with fq.open(data) as reader:
            ref = t.cat([t.from_numpy(reader.tensor(k)) for k in names], dim=0).float()
            op = self.factory.from_archive(reader, names, **kwargs)
            self.assertEqual(op.packed.numel(), sum(r.size for k in names for r in reader.runs[k]))
        self.assertFalse(list(op.parameters()))
        self.assertEqual(op.packed_bytes, op.packed.numel() + 8 * op.flips.numel())
        x = t.linspace(-0.9, 1.2, ref.shape[1] * 4).reshape(2, 2, -1).transpose(0, 1)
        b = t.linspace(-1.5, 0.2, ref.shape[0])
        # Calling the dense reader after binding would violate the test contract.
        with patch.object(fq.Reader, "tensor", side_effect=AssertionError("dense read")):
            result = op(x, b)
        goal = (x.double() @ ref.double().T).float() + b
        t.testing.assert_close(result, goal, atol=3e-5, rtol=1e-5)
        self.assertEqual(op(x[:0]).shape, (0, 2, ref.shape[0]))
        self.assertEqual(op(x[0, 0]).shape, (ref.shape[0],))
        return op

    def test_four_tiers_and_tails(self):
        for d in (16, 32, 64, 128):
            with self.subTest(d=d):
                self.check_matrix(matrix(d), ["w"])

    def test_mixed_runs_concat_and_boundary(self):
        r = np.random.default_rng(89)
        arrays = {k: r.normal(size=(n, 97)).astype("f4") for k, n in (("a", 23), ("b", 7))}
        roles = {"a": 32, "b": 16}
        p = fq.plan(arrays, budget=0, roles=roles)
        data = fq.dumps(arrays, cap=p.minimum_bytes + 262, roles=roles)
        op = self.check_matrix(data, ["b", "a"])
        self.assertGreater(len({x.d for x in op.spans}), 1)

    def test_lift_cut(self):
        for d in (16, 32):
            op = self.check_matrix(seam_matrix(d), ["w"])
            self.assertGreater(op.flips.numel(), 0)
            op = self.check_matrix(padded_pair(d), ["a", "b"])
            self.assertEqual(op.spans[1].flip_start, 64)
            self.assertTrue(any(39 <= i < 64 for i in op.flips.tolist()))

    def test_cpu_and_half_inputs(self):
        t = self.torch
        data = matrix(64)
        op = self.factory.from_archive(data, "w", kernel="cpu")
        x = t.ones(311)
        for dtype in t.float16, t.bfloat16:
            t.testing.assert_close(op(x.to(dtype)), op(x).to(dtype), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            op(x.requires_grad_())
        with self.assertRaises(ValueError):
            op(t.zeros(3))
        with self.assertRaises(ValueError):
            op(t.ones(311), t.zeros(7))

    @unittest.skipUnless(
        os.getenv("FQ_ABI_LIBRARY"), "set FQ_ABI_LIBRARY to the local ABI-1 library"
    )
    def test_abi(self):
        for d in (16, 32, 64, 128):
            self.check_matrix(matrix(d), ["w"], library=os.environ["FQ_ABI_LIBRARY"])

    def test_reject_invalid(self):
        raw = fq.dumps({"w": np.zeros((8, 16), "f4")}, roles={"w": 0})
        for blob, names in [
            (raw, "w"),
            (matrix(64), ["w", "w"]),
            (matrix(64)[:-2] + b"\x00\x7e", "w"),
        ]:
            with self.assertRaises(ValueError):
                self.factory.from_archive(blob, names)

    @unittest.skipUnless(
        os.getenv("TRITON_INTERPRET") == "1" and importlib.util.find_spec("triton") is not None,
        "set TRITON_INTERPRET=1 to run on the CPU interpreter",
    )
    def test_kernel_cpu_interpreter(self):
        t = self.torch
        initialized = t.cuda.is_initialized()
        for d in (16, 32, 64, 128):
            with self.subTest(d=d):
                self.check_matrix(matrix(d), ["w"], kernel="triton")
        for d in (16, 32):
            self.check_matrix(seam_matrix(d), ["w"], kernel="triton")
            self.check_matrix(padded_pair(d), ["a", "b"], kernel="triton")
        # Two different coders on the same output row, plus a non-packet-aligned join.
        rng = np.random.default_rng(26)
        a = {
            "q": rng.standard_normal((2, 73)).astype("f4"),
            "k": rng.standard_normal((2, 73)).astype("f4"),
        }
        self.check_matrix(fq.dumps(a, roles={"q": 16, "k": 64}), ["k", "q"], kernel="triton")
        shapes = {"w": rng.standard_normal((2, 1057)).astype("f4")}
        roles = {"w": 32}
        cap = fq.plan(shapes, budget=0, roles=roles).minimum_bytes + 262
        m = self.check_matrix(fq.dumps(shapes, cap=cap, roles=roles), ["w"], kernel="triton")
        self.assertEqual({s.d for s in m.spans}, {32, 64})
        self.assertEqual(initialized, t.cuda.is_initialized())
