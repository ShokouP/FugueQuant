"""Offline source-contract test. Only exact pinned, locally supplied files are accepted.

Run in a fresh Python process. Extract selected upstream methods unchanged
without importing CUDA extensions. The runtime and distributed environment
are test doubles. This is not a server or installed-engine test.
"""

from __future__ import annotations

import abc
import argparse
import ast
import contextlib
import functools
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

import fuguequant as fq

# vllm-project/vllm 770a0d5eab903ce8c34f7fd24334cb190dabae94
# sgl-project/sglang 48602b700b00aab999a28a1925c8012bec4c604a
PINS = {
    "v/model_executor/layers/linear.py": "086d7846cbe362d96f90276641462bde294f5c4af19c3f20fc3a79a8503cace0",
    "v/model_executor/layers/quantization/base_config.py": "bf221f17d43c7646b0712e961b2f90b9f1a7e785f2439924c247a72b9a191705",
    "v/model_executor/layers/quantization/__init__.py": "94c605123de23a038392239304d3a2a40db0cb45c03f87a801fcfaa91240386e",
    "v/model_executor/model_loader/default_loader.py": "c49bc9199bdbba4b8370912fb923e1eaaf9cdb73897f270dee504be7396533eb",
    "v/model_executor/model_loader/__init__.py": "21af459da0d798b41dbd5d90d51a9864879568bd110b47386c599b4e64542b50",
    "s/srt/layers/linear.py": "bc71bc65935862871ca9458648dac8ca6e63ad4035ccbe3947a1df889dc7e66d",
    "s/srt/layers/quantization/base_config.py": "d3adcb9ab8fe00570e7fa81acab83cc41e4099a716a26f84b26dec86d8bd9588",
    "s/srt/model_loader/loader.py": "49692dea11f97b60c1654bca178ac99331b734be5da5e3d07ea1ce7261d716cd",
}


def select(root, path, **parts):
    # Whole files are checked before parsing. No unpinned code is run.
    data = (root / path[2:]).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError("wrong revision for " + path)
    got = []
    for node in ast.parse(data).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in parts:
            members = parts[node.name]
            if members is not None:
                node.body = [
                    n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in members
                ]
                if set(members) != {n.name for n in node.body}:
                    raise ValueError("method set mismatch " + path)
            got.append(node)
    if set(parts) != {n.name for n in got}:
        raise ValueError("declaration mismatch " + path)
    return got


def module(name, **kwargs):
    if name not in sys.modules:
        sys.modules[name] = ModuleType(name)
        if "." in name:
            pkg, _, child = name.rpartition(".")
            setattr(module(pkg), child, sys.modules[name])
    mod = sys.modules[name]
    vars(mod).update(kwargs)
    return mod


class BaseLoader:
    def __init__(self, load_config):
        self.load_config = load_config

    def _init_ep_weight_filter(self, *args):
        pass

    def _init_mm_encoder_only_weight_filter(self, *args):
        pass


class Dummy:
    pass


class Plain:
    pass


class Fixture:
    def __init__(self, root, is_v):
        self.v = is_v
        prefix = "v/model_executor" if is_v else "s/srt"
        self.pkg = "vllm.model_executor" if is_v else "sglang.srt"
        self.root = root
        self.prefix = prefix
        self.env = {
            "torch": torch,
            "nn": torch.nn,
            "time": time,
            "PluggableLayer": SimpleNamespace(register=lambda name: lambda cls: cls),
            "instrument": lambda **kwargs: lambda fn: fn,
            "abstractmethod": abc.abstractmethod,
            "ABC": abc.ABC,
            "BaseModelLoader": BaseLoader,
            "LinearBase": torch.nn.Module,
            "partial": functools.partial,
            "apply_flattened": lambda fun, x: fun(x),
            "logger": SimpleNamespace(
                info_once=lambda *a: None,
                info=lambda *a: None,
                debug=lambda *a: None,
                warning=lambda *a: None,
            ),
        }
        self.extract("layers/linear.py", ReplicatedLinear=["forward"])
        self.linear = self.env["ReplicatedLinear"]
        if is_v:
            self.vllm()
        else:
            self.sglang()

    def extract(self, path, **parts):
        code = select(self.root, self.prefix + "/" + path, **parts)
        # Only definitions from the pinned local files. Defer type annotations.
        tree = compile(ast.Module(body=code, type_ignores=[]), path, "exec")
        exec(tree, self.env)  # noqa: S102 - fixed digest per file, isolated test only

    def vllm(self):
        e = self.env
        e.update(
            _LOAD_FORMAT_TO_MODEL_LOADER={},
            QUANTIZATION_METHODS=[],
            _CUSTOMIZED_METHOD_TO_QUANT_CONFIG={},
            _CONFIG_BUILT_PARAMS=set(),
            StackedColumnParallelLinear=Dummy,
            BaseKVCacheMethod=Dummy,
            current_platform=SimpleNamespace(supported_quantization=[]),
        )
        self.extract(
            "layers/quantization/base_config.py", QuantizeMethodBase=None, QuantizationConfig=None
        )
        self.extract("layers/linear.py", LinearMethodBase=None)
        self.extract("layers/quantization/__init__.py", register_quantization_config=None)
        self.extract(
            "model_loader/default_loader.py",
            DefaultModelLoader=["__init__", "load_weights", "track_weights_loading"],
        )
        self.extract(
            "model_loader/__init__.py",
            register_model_loader=None,
            get_model_loader=None,
            get_model_loader_cls=None,
        )
        module(
            "vllm.config",
            get_current_vllm_config_or_none=lambda: SimpleNamespace(
                load_config=SimpleNamespace(load_format="fuguequant")
            ),
        )
        self.export("model_loader", "_LOAD_FORMAT_TO_MODEL_LOADER", "register_model_loader")
        self.export("model_loader.default_loader", "DefaultModelLoader")
        self.export(
            "layers.quantization",
            "_CUSTOMIZED_METHOD_TO_QUANT_CONFIG",
            "QUANTIZATION_METHODS",
            "register_quantization_config",
        )
        self.export("layers.quantization.base_config", "QuantizationConfig")
        self.export(
            "layers.linear",
            "LinearMethodBase",
            LinearBase=self.linear,
            UnquantizedLinearMethod=Plain,
        )

    def sglang(self):
        self.env.update(
            LoadFormat=SimpleNamespace(
                **{
                    x: x
                    for x in [
                        "DUMMY",
                        "INSTANTTENSOR",
                        "AUTO",
                        "SAFETENSORS",
                        "MISTRAL",
                        "FLASH_RL",
                        "FASTSAFETENSORS",
                    ]
                }
            ),
            _FullWeightLoadValidatedModel=Dummy,
            is_cuda_alike=lambda: False,
            QuantizedRLModelLoader=SimpleNamespace(is_reload_scenario=lambda m: False),
            monokernel_weights_iterator=lambda model, weights: weights,
            set_default_torch_dtype=contextlib.nullcontext,
            device_loading_context=lambda *a: contextlib.nullcontext(),
            finalize_gfx115_weight_padding=lambda model: None,
        )
        self.extract(
            "layers/quantization/base_config.py", QuantizeMethodBase=None, LinearMethodBase=None
        )
        self.extract(
            "model_loader/loader.py",
            get_model_loader=None,
            _modules_with_quant_method=None,
            _validate_default_loader_extra_config=None,
            DefaultModelLoader=[
                "__init__",
                "load_weights",
                "load_weights_only",
                "postprocess_weights",
            ],
        )
        self.export("model_loader.loader", "DefaultModelLoader")
        self.export("configs.load_config", LoadConfig=SimpleNamespace)
        self.export("layers.linear", LinearBase=self.linear)
        self.export("layers.quantization.base_config", "LinearMethodBase")
        self.export("layers.quantization.unquant", UnquantizedLinearMethod=Plain)
        self.export("lora.layers", BaseLayerWithLoRA=Dummy)

    def export(self, suffix, *symbols, **extras):
        module(self.pkg + "." + suffix, **{name: self.env[name] for name in symbols}, **extras)

    def check(self, path):
        options = {"path": str(path), "linears": {"target": ["q", "k", "v"]}, "kernel": "cpu"}
        if self.v:
            from fuguequant.vllm import register

            register()
            cfg = SimpleNamespace(load_format="fuguequant", model_loader_extra_config=options)
        else:
            from fuguequant.sglang import make_load_config

            cfg = make_load_config(**options)
        loader = self.env["get_model_loader"](cfg)
        layer = self.linear()
        layer.skip_bias_add = False
        layer.return_bias = True
        layer.bias = None
        layer.tp_size = 1
        layer.weight = torch.nn.Parameter(torch.empty(9, 73), requires_grad=False)
        if self.v:
            qc = self.env["_CUSTOMIZED_METHOD_TO_QUANT_CONFIG"]["fuguequant"]()
            layer.quant_method = qc.get_quant_method(layer, "target")
        else:
            layer.quant_method = Plain()

        class Model(torch.nn.Module):
            def load_weights(self, weights):
                data = dict(weights)
                self.target.weight.data.copy_(torch.cat([data[k] for k in ("q", "k", "v")]))
                return {"target.weight"}

        model = Model()
        model.target = layer
        mc = SimpleNamespace(quantization="fuguequant" if self.v else None, dtype=torch.float32)
        if self.v:
            loader.load_weights(model, mc)
        else:
            loader.load_weights(
                model=model, model_config=mc, device_config=SimpleNamespace(device="cpu")
            )
        if layer.weight is not None or not loader.fq_bound:
            raise AssertionError("staged weight still resident")
        x = torch.linspace(-0.2, 0.75, 73 * 3).reshape(3, 73)
        with fq.open(path) as archive:
            w = torch.cat([torch.from_numpy(archive.tensor(k)) for k in ("q", "k", "v")])
        actual, bias = layer(x)
        expected = (x.double() @ w.double().T).float()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        if bias is not None:
            raise AssertionError("unexpected bias")
        return {
            "bound": loader.fq_bound,
            "values": actual.numel(),
            "max_abs": (actual - expected).abs().max().item(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_package", type=Path)
    parser.add_argument("sglang_package", type=Path)
    args = parser.parse_args()
    if {"vllm", "sglang"} & sys.modules.keys():
        raise RuntimeError("start a new Python process")
    torch.set_num_threads(1)
    rng = np.random.default_rng(123)
    weights = {k: rng.normal(size=(n, 73)).astype("f4") for k, n in [("q", 5), ("k", 2), ("v", 2)]}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "three.fq"
        path.write_bytes(fq.dumps(weights, roles={"q": 16, "k": 32, "v": 64}))
        result = {
            label: Fixture(root, v).check(path)
            for label, root, v in [
                ("vllm", args.vllm_package, True),
                ("sglang", args.sglang_package, False),
            ]
        }
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
