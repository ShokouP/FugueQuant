"""Small, CPU-only checks for the public torch interface."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import fuguequant as fq


@unittest.skipUnless(find_spec("torch"), "optional PyTorch adapter")
class TorchIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "module.fq"

    def module(self, dtype, device="cpu"):
        t = self.torch
        m = t.nn.Module()
        m.input = t.nn.Embedding(32, 64, dtype=dtype, device=device)
        m.output = t.nn.Linear(64, 32, bias=False, dtype=dtype, device=device)
        m.output.weight = m.input.weight
        m.register_buffer("num_batches", t.tensor(7, dtype=t.int64, device=device))
        return m

    def test_shared_bf16_and_meta_plan(self):
        t = self.torch
        m = self.module(t.bfloat16)
        with t.no_grad():
            m.input.weight.copy_(t.arange(2048, device="cpu").view(32, 64) / 512 - 2)
        plan = fq.plan(m, budget=4100)
        self.assertEqual(plan.receipt()["aliases"], {"output.weight": "input.weight"})
        self.assertEqual(plan.source_bytes, 4104)
        meta = self.module(t.bfloat16, "meta")
        self.assertEqual(fq.plan(meta, budget=4100).receipt(), plan.receipt())
        with self.assertRaisesRegex(ValueError, "meta"):
            fq.compress(meta, self.output, budget=4100)
        self.assertFalse(self.output.exists())
        info = fq.compress(m, self.output, budget=4100)
        path2 = self.output.with_name("state.fq")
        fq.torch.compress(m.state_dict(), path2, budget=4100)
        self.assertEqual(self.output.read_bytes(), path2.read_bytes())
        state = fq.load_state_dict(self.output, aliases=info["aliases"])
        self.assertIs(state["input.weight"], state["output.weight"])
        target = self.module(t.bfloat16)
        self.assertIs(fq.load_into(target, self.output), target)
        self.assertIs(target.input.weight, target.output.weight)
        self.assertEqual(target.output.weight.dtype, t.bfloat16)
        self.assertTrue(t.equal(target.output.weight, state["input.weight"]))
        self.assertEqual(int(target.num_batches), 7)
        self.assertEqual(set(target.state_dict()), set(state))
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            fq.load_into(self.module(t.float32), self.output)

    def test_state_and_linear(self):
        t = self.torch
        m = t.nn.Linear(128, 32, device="cpu")
        with t.no_grad():
            m.weight.copy_(t.arange(m.weight.numel(), device="cpu").view_as(m.weight) / 10000)
        receipt = fq.compress(m, budget="5kB", output=self.output)
        target = t.nn.Linear(128, 32, device="cpu")
        fq.load_into(target, self.output, expected_sha256=receipt["sha256"])
        restored = fq.torch.load_state_dict(self.output)
        with t.no_grad():
            x = t.ones(1, 128, device="cpu")
            self.assertTrue(t.equal(target(x), t.nn.functional.linear(x, **restored)))
        self.assertFalse(t.cuda.is_initialized())

    def test_strided_and_scalar(self):
        t = self.torch
        state = {}
        for dtype in (
            t.int8,
            t.uint8,
            t.int16,
            t.int32,
            t.int64,
            t.bool,
            t.bfloat16,
            t.float16,
            t.float32,
            t.float64,
        ):
            state[str(dtype)] = t.arange(36, device="cpu").view(6, 6).t()[:, ::2].to(dtype)
        state["bf_scalar"] = t.tensor(-0.0, dtype=t.bfloat16, device="cpu")
        fq.compress(state, self.output)
        restored = fq.load_state_dict(self.output)
        for name, value in state.items():
            self.assertEqual(restored[name].dtype, value.dtype)
            self.assertEqual(restored[name].shape, value.shape)
            self.assertTrue(t.equal(restored[name], value))
        self.assertTrue(t.signbit(restored["bf_scalar"]))

    def test_refuse_overlaps_and_conflicting_aliases(self):
        t = self.torch
        x = t.arange(16, dtype=t.float32, device="cpu")
        with self.assertRaisesRegex(ValueError, "overlapping views"):
            fq.compress({"a": x[3:9], "b": x[:5]}, self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "overlapping"):
            fq.plan({"b": x.as_strided((2, 2), (1, 1))})
        dst = t.nn.Module()
        dst.register_buffer("w", t.zeros(3, device="cpu").as_strided((2, 2), (1, 1)))
        fq.compress({"w": x[:4].view(2, 2)}, self.output)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            fq.load_into(dst, self.output)
        self.assertEqual(int(t.count_nonzero(dst.w)), 0)
        other = self.output.with_name("tie.fq")
        target = t.nn.Module()
        target.register_buffer("a", t.ones(1, device="cpu"))
        target.register_buffer("b", target.a)
        fq.compress(
            {"a": t.tensor([0.0], device="cpu"), "b": t.tensor([-0.0], device="cpu")}, other
        )
        with self.assertRaisesRegex(ValueError, "conflicting"):
            fq.load_into(target, other)
        self.assertEqual(float(target.a[0]), 1.0)

    def test_inference_guard(self):
        t = self.torch
        obj = t.nn.Module()
        obj.x = t.nn.Parameter(t.tensor([1.0], device="cpu"))
        with t.inference_mode():
            obj.register_buffer("y", t.tensor([2.0], device="cpu"))
        fq.compress(
            {"x": t.tensor([7.0], device="cpu"), "y": t.tensor([8.0], device="cpu")}, self.output
        )
        with self.assertRaisesRegex(ValueError, "inference_mode"):
            fq.load_into(obj, self.output)
        self.assertEqual((obj.x.item(), obj.y.item()), (1.0, 2.0))
        with t.inference_mode():
            fq.load_into(obj, self.output)
        self.assertEqual((obj.x.item(), obj.y.item()), (7.0, 8.0))

    def test_bad_state_cleanup(self):
        t = self.torch
        for bad in (
            t.tensor([float("nan")], device="cpu"),
            t.ones(1, dtype=t.complex64, device="cpu"),
            t.tensor([2], dtype=t.uint16, device="cpu"),
        ):
            with self.assertRaises(ValueError):
                fq.compress({"x": bad}, self.output)
            self.assertFalse(self.output.exists())
