"""PyTorch loading and plugin protocol tests. These never start a serving engine."""

import hashlib
import importlib
import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant.engines import Options, PackedMethod, bind_linears, iter_weights
from fuguequant.vllm import plugin, register

HAS_TORCH = importlib.util.find_spec("torch") is not None


class Unpacked:
    pass


def _layer_base(t):
    class Linear(t.nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.quant_method = Unpacked()
            self.weight = t.nn.Parameter(t.empty(shape), requires_grad=False)
            self.tp_size = 1

        def forward(self, x, bias=None):
            return self.quant_method.apply(self, x, bias=bias)

    return Linear


def _model(t, base):
    class Model(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = base((9, 73))
            self.out = base((4, 73))

        def load_weights(self, weights):
            data = dict(weights)
            self.qkv.weight.data.copy_(t.cat([data[k] for k in ("q", "k", "v")]))
            self.out.weight.data.copy_(data["out"])
            return {"qkv.weight", "out.weight"}

    return Model()


@contextmanager
def _protocols(base):
    # Isolated substitutes for optional engine classes. Real weight mapping,
    # wrapper methods, tensors, packet readers, and multiplication stay active.
    imports = {}

    def make(name, **attrs):
        mod = imports.setdefault(name, ModuleType(name))
        if "." in name:
            parent, _, child = name.rpartition(".")
            setattr(make(parent), child, mod)
        vars(mod).update(attrs)
        return mod

    def register_class(mapping):
        def reg(name):
            def decorator(cls):
                mapping[name] = cls
                return cls

            return decorator

        return reg

    class Default:
        def __init__(self, config):
            self.load_config = config

    class VLoader(Default):
        def load_weights(self, model, model_config):
            if not self.load_config.model_loader_extra_config["enable_weights_track"]:
                raise AssertionError("weight tracking disabled")
            model.load_weights(self.get_all_weights(model_config, model))

    class SLoader(Default):
        def load_weights(self, *, model, model_config, device_config):
            if self.load_config.model_loader_extra_config:
                raise AssertionError("extra options leaked")
            self.load_weights_and_postprocess(
                model, self._get_all_weights(model_config, model), device_config.device
            )
            return model.eval()

        @staticmethod
        def load_weights_only(model, weights, target_device):
            model.load_weights(weights)

        @staticmethod
        def postprocess_weights(model, target_device):
            for layer in model.children():
                if not isinstance(layer.quant_method, Unpacked):
                    layer.quant_method.process_weights_after_loading(layer)

    loaders = {}
    methods = {}
    config = SimpleNamespace(load_config=SimpleNamespace(load_format="fuguequant"))
    make("vllm.config", get_current_vllm_config_or_none=lambda: config)
    make(
        "vllm.model_executor.model_loader",
        _LOAD_FORMAT_TO_MODEL_LOADER=loaders,
        register_model_loader=register_class(loaders),
    )
    make("vllm.model_executor.model_loader.default_loader", DefaultModelLoader=VLoader)
    make(
        "vllm.model_executor.layers.linear",
        LinearBase=base,
        LinearMethodBase=object,
        UnquantizedLinearMethod=Unpacked,
    )
    make(
        "vllm.model_executor.layers.quantization",
        QUANTIZATION_METHODS=[],
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG=methods,
        register_quantization_config=register_class(methods),
    )
    make("vllm.model_executor.layers.quantization.base_config", QuantizationConfig=object)
    make("sglang.srt.configs.load_config", LoadConfig=SimpleNamespace)
    make("sglang.srt.model_loader.loader", DefaultModelLoader=SLoader)
    make("sglang.srt.layers.linear", LinearBase=base)
    make("sglang.srt.layers.quantization.base_config", LinearMethodBase=object)
    make("sglang.srt.layers.quantization.unquant", UnquantizedLinearMethod=Unpacked)
    # Restore the parent attributes Python creates during import too.
    with patch.dict(vars(fq)), patch.dict(sys.modules, imports):
        for name in ("fuguequant.sglang", "fuguequant._vllm_impl"):
            sys.modules.pop(name, None)
        yield loaders, methods, config


@unittest.skipUnless(HAS_TORCH, "requires torch")
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.t = torch
        cls.base = _layer_base(torch)
        rng = np.random.default_rng(904)
        cls.data = fq.dumps(
            {
                k: rng.normal(size=(n, 73)).astype("f4")
                for k, n in [("q", 5), ("k", 2), ("v", 2), ("out", 4)]
            },
            roles={"q": 16, "k": 32, "v": 64, "out": 16},
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "proj.fq"
        self.path.write_bytes(self.data)
        self.options = {
            "path": str(self.path),
            "sha256": hashlib.sha256(self.data).hexdigest(),
            "linears": {"qkv": ["q", "k", "v"], "out": "out"},
            "kernel": "cpu",
        }
        self.model = _model(self.t, self.base)

    def test_stream_and_alias(self):
        values = dict(iter_weights(self.path, aliases={"tie": "out"}, cast="bfloat16"))
        self.assertIs(values["out"], values["tie"])
        self.assertEqual(values["q"].dtype, self.t.bfloat16)
        with self.assertRaises(ValueError):
            list(iter_weights(self.path, expected_sha256="0" * 64))
        with self.assertRaises(ValueError):
            list(iter_weights(self.path, aliases={"q": "k"}))

    def test_strict_options(self):
        for key, value in [
            ("linears", {"qkv": []}),
            ("linears", {"a": "q", "b": "q"}),
            ("path", None),
            ("sha256", "bad"),
            ("cast", "float8"),
            ("aliases", {3: "out"}),
            ("kernel", "other"),
            ("typo", "ignored"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                Options.parse({**self.options, key: value})

    def _bind(self, options):
        with options.open() as r:
            return bind_linears(
                self.model,
                r,
                options,
                linear_base=self.base,
                unquantized=Unpacked,
                method_factory=PackedMethod,
            )

    def test_validation_precedes_changes(self):
        self.model.load_weights(iter_weights(self.path))
        bad = {**self.options, "linears": {"qkv": ["q", "k", "v"], "out": "out"}}
        self.model.out.weight.data[0, 0] += 2
        with self.assertRaisesRegex(ValueError, "row order"):
            self._bind(Options.parse(bad))
        self.assertIsNotNone(self.model.qkv.weight)
        self.assertFalse(hasattr(self.model.qkv, "_fq_matrix"))
        self.model.load_weights(iter_weights(self.path))
        bad["linears"]["qkv"] = ["q", "v", "k"]
        with self.assertRaisesRegex(ValueError, "row order"):
            self._bind(Options.parse(bad))

    def test_shared_storage_and_tp(self):
        self.model.load_weights(iter_weights(self.path))
        opt = Options.parse(self.options)
        self.model.out.tp_size = 2
        with self.assertRaisesRegex(ValueError, "local"):
            self._bind(opt)
        self.model.out.tp_size = 1
        self.model.register_buffer("also", self.model.out.weight.detach())
        with self.assertRaisesRegex(ValueError, "shared"):
            self._bind(opt)

    def _compute(self, model, receipts):
        t = self.t
        self.assertEqual([x[0] for x in receipts], ["qkv", "out"])
        self.assertFalse(list(model.parameters()))
        x = t.arange(146, dtype=t.float32).view(2, 73) / 100
        with fq.open(self.data) as r:
            w = t.cat([t.from_numpy(r.tensor(k)) for k in ("q", "k", "v")])
        target = (x.double() @ w.double().T).float() + 1
        actual = t.empty_like(target)
        b = t.ones(9)
        self.assertIs(model.qkv.quant_method.apply_into(model.qkv, x, actual, b), actual)
        t.testing.assert_close(actual, target, atol=1e-5, rtol=1e-5)
        t.testing.assert_close(model.qkv(x, b), actual)

    def test_vllm_opt_in_and_projection(self):
        with _protocols(self.base) as (loaders, methods, config):
            with patch.dict(os.environ, FQ_ENABLE_VLLM="0"):
                plugin()
            self.assertFalse(loaders)
            with patch.dict(os.environ, FQ_ENABLE_VLLM="1"):
                plugin()
            cls = register()
            self.assertIs(cls, loaders["fuguequant"])
            quant = methods["fuguequant"].from_config({})
            self.assertIsInstance(quant.get_quant_method(self.model.out, "out"), Unpacked)
            config.load_config.load_format = "other"
            with self.assertRaises(ValueError):
                quant.get_quant_method(self.model.out, "out")
            cfg = SimpleNamespace(model_loader_extra_config=self.options)
            loader = cls(cfg)
            self.assertEqual(cfg.model_loader_extra_config, self.options)
            loader.download_model(None)
            with self.assertRaises(ValueError):
                loader.load_weights(self.model, SimpleNamespace(quantization=None))
            mc = SimpleNamespace(quantization="fuguequant")
            loader.load_weights(self.model, mc)
            self._compute(self.model, loader.fq_bound)
            with self.assertRaises(ValueError):
                loader.load_weights(self.model, mc)
            loaders["fuguequant"] = object()
            with self.assertRaises(ValueError):
                register()

    def test_sglang_explicit_loader(self):
        with _protocols(self.base):
            s = importlib.import_module("fuguequant.sglang")
            cfg = s.make_load_config(**self.options)
            loader = cfg.load_format(cfg)
            device = SimpleNamespace(device="cpu")
            for denied in [{"modelopt_quant": True}, {"quantization": "fp8"}]:
                with self.assertRaises(ValueError):
                    loader.load_model(model_config=SimpleNamespace(**denied), device_config=device)
            result = loader.load_weights(
                model=self.model, model_config=SimpleNamespace(), device_config=device
            )
            self._compute(result, loader.fq_bound)

    def test_dense_staging(self):
        with _protocols(self.base):
            cls = register()
            loader = cls(SimpleNamespace(model_loader_extra_config={"path": str(self.path)}))
            loader.load_weights(self.model, SimpleNamespace(quantization=None))
            self.assertEqual(loader.fq_bound, [])
            self.assertEqual(len(list(self.model.parameters())), 2)
            with self.assertRaises(ValueError):
                loader.load_weights(self.model, SimpleNamespace(quantization="fp8"))
