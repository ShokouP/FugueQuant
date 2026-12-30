"""Optional CPU integration checks."""

import contextlib
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant import adapters
from fuguequant.__main__ import main
from fuguequant.qwen4 import LAST, LOGICAL, STORED, _header, _physical_shape, _save_shard, _shards


def has(*packages):
    return all(find_spec(m) for m in packages)


def weights():
    x = np.random.default_rng(71).normal(size=(32, 64)).astype("f4")
    return {"weight": x, "bias": np.arange(32, dtype="<f4") / 31}


class Adapters(unittest.TestCase):
    @unittest.skipUnless(has("torch"), "install the torch extra")
    def test_torch(self):
        import torch

        m = torch.nn.Linear(64, 32, device="cpu")
        source = weights()
        m.load_state_dict({k: torch.from_numpy(v) for k, v in source.items()})
        raw = fq.dumps(adapters.from_torch(m.state_dict()))
        self.assertEqual(raw, fq.dumps(source))
        m.load_state_dict(adapters.to_torch(raw), strict=True)
        x = torch.ones(2, 64, device="cpu")
        out = m(x).detach().numpy()
        expected = x.numpy() @ fq.unpack(raw)["weight"].T + source["bias"]
        np.testing.assert_allclose(out, expected, atol=1e-5)
        w = m.weight
        with self.assertRaises(ValueError):
            adapters.from_torch({"a": w, "b": w.T})
        m = m.to(torch.bfloat16)
        back = adapters.to_torch(fq.dumps(adapters.from_torch(m.state_dict())))
        self.assertEqual(back["weight"].dtype, torch.bfloat16)
        m.load_state_dict(back)

    @unittest.skipUnless(has("jax"), "install the jax extra")
    def test_jax(self):
        import jax
        import jax.numpy as jnp

        with jax.default_device(jax.devices("cpu")[0]):
            w = {k: jnp.asarray(v) for k, v in weights().items()}
            raw = fq.dumps(adapters.from_jax(w))
            self.assertEqual(raw, fq.dumps(weights()))
            back = adapters.to_jax(raw)
            out = jnp.ones((2, 64)) @ back["weight"].T + back["bias"]
            np.testing.assert_allclose(
                out, np.ones((2, 64)) @ fq.unpack(raw)["weight"].T + weights()["bias"], atol=1e-5
            )
            bits = fq.dumps(adapters.from_jax({"x": w["weight"].astype(jnp.bfloat16)}))
            self.assertEqual(adapters.to_jax(bits)["x"].dtype, jnp.bfloat16)

    @unittest.skipUnless(has("onnx", "onnxruntime"), "install the onnx extra")
    def test_onnx(self):
        import onnx
        import onnxruntime as rt
        from onnx import TensorProto as T
        from onnx import helper as h
        from onnx import numpy_helper as nh

        w = weights()
        g = h.make_graph(
            [h.make_node("Gemm", ["x", "weight", "bias"], ["y"], transB=1)],
            "toy",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 64])],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 32])],
            [nh.from_array(v, k) for k, v in w.items()],
        )
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 15)], ir_version=8)
        original = m.SerializeToString()
        raw = fq.dumps(adapters.from_onnx(m))
        self.assertEqual(raw, fq.dumps(w))
        restored = adapters.to_onnx(m, raw)
        self.assertEqual(original, m.SerializeToString())
        opts = rt.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        session = rt.InferenceSession(
            restored.SerializeToString(), opts, providers=["CPUExecutionProvider"]
        )
        x = np.ones((2, 64), "f4")
        np.testing.assert_allclose(
            session.run(None, {"x": x})[0], x @ fq.unpack(raw)["weight"].T + w["bias"], atol=1e-5
        )
        with self.assertRaises(ValueError):
            adapters.to_onnx(m, fq.dumps({"other": w["bias"]}))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "in.onnx").write_bytes(original)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["pack", str(p / "in.onnx"), str(p / "w.fq")]), 0)
                self.assertEqual(
                    main(
                        [
                            "unpack",
                            str(p / "w.fq"),
                            str(p / "out.onnx"),
                            "--graph",
                            str(p / "in.onnx"),
                        ]
                    ),
                    0,
                )
            onnx.checker.check_model(str(p / "out.onnx"))

    @unittest.skipUnless(has("safetensors", "ml_dtypes"), "install the safetensors extra")
    def test_safetensors(self):
        import ml_dtypes
        from safetensors.numpy import save_file

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            w = weights()
            w["weight"] = w["weight"].astype(ml_dtypes.bfloat16)
            w["indices"] = np.array([2**50 + 1, 2**62 - 1], dtype="<i8")
            save_file(w, str(p / "in.safetensors"))
            opts = [str(p / "in.safetensors"), str(p / "weights.fq")]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["pack", *opts]), 0)
                self.assertEqual(main(["unpack", opts[1], str(p / "out.safetensors")]), 0)
            restored = adapters.load_arrays(p / "out.safetensors")
            self.assertEqual(str(restored["weight"].dtype), "bfloat16")
            np.testing.assert_array_equal(restored["indices"], w["indices"])
            self.assertEqual(
                restored["weight"].tobytes(), fq.unpack(opts[1], native=True)["weight"].tobytes()
            )

    def test_streaming_output(self):
        entries = {"x": ("BF16", (1024,)), "y": ("I64", (2,)), "z": ("BF16", (17,))}
        data = {
            "x": bytes(2048),
            "y": np.array([1, 2**62 - 1], dtype="<i8").tobytes(),
            "z": bytes(34),
        }
        groups = list(_shards(entries, 100))
        self.assertEqual(list(map(len, groups)), [1, 2])
        self.assertEqual(_physical_shape(LAST, LOGICAL), STORED)
        with TemporaryDirectory() as tmp:
            for i, g in enumerate(groups):
                p = Path(tmp) / (str(i) + ".safetensors")
                _save_shard(p, g, lambda k: (data[k][:1], data[k][1:]))
                for key, (dt, shape, offset, n) in _header(p).items():
                    self.assertEqual((dt, shape), entries[key])
                    self.assertEqual(p.read_bytes()[offset : offset + n], data[key])


class Commands(unittest.TestCase):
    def test_copy_paste(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "local"
            start = [str(p / "weights.npz")]
            end = str(p / "small.fq")
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["demo", str(p)]), 0)
                self.assertEqual(main(["plan", *start, "--bytes", "10000"]), 0)
                self.assertEqual(main(["pack", *start, end, "--bytes", "10000"]), 0)
                self.assertEqual(Path(end).stat().st_size, 9786)
                self.assertEqual(main(["inspect", end, "--list"]), 0)
                self.assertEqual(main(["verify", end]), 0)
                self.assertEqual(main(["verify", end, "--sha256", "1" * 64]), 2)
                self.assertEqual(main(["unpack", end, str(p / "out.npz")]), 0)
                self.assertEqual(main(["pack", *start, end, "--bpw", "8"]), 2)
                self.assertEqual(main(["plan", *start, "--bytes", "1"]), 2)
