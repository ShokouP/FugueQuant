"""Restore local FQ weights into an independently supplied Transformers architecture."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

from .archive import _CHUNK
from .io import open as open_archive
from .layout import need
from .torch import TorchSource

_FLOATS = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64"}


def _local(path, label):
    need(isinstance(path, (str, os.PathLike)) and bool(path), f"expected a local {label} path")
    p = Path(path)
    need(p.is_file() or p.is_dir(), f"missing local {label}: {p}")
    return p


def _config(config):
    from transformers import AutoConfig, PretrainedConfig

    if isinstance(config, PretrainedConfig):
        return deepcopy(config)
    p = _local(config, "configuration")
    need(
        (p / "config.json").is_file() if p.is_dir() else p.suffix.lower() == ".json",
        "expected a local configuration JSON or directory with config.json",
    )
    return AutoConfig.from_pretrained(str(p), local_files_only=True, trust_remote_code=False)


def load_tokenizer(path):
    """Load a separate local tokenizer directory, with remote code disabled."""
    from transformers import AutoTokenizer

    p = _local(path, "tokenizer")
    need(p.is_dir(), "expected a local tokenizer directory")
    return AutoTokenizer.from_pretrained(str(p), local_files_only=True, trust_remote_code=False)


def _dtype(dtype, by):
    import torch

    labels = {label for label, _, _ in by.values() if label in _FLOATS}
    if dtype is None or dtype == "auto":
        return getattr(torch, _FLOATS[labels.pop()]) if len(labels) == 1 else None
    if isinstance(dtype, str):
        need(dtype in _FLOATS.values(), "expected auto, float16, bfloat16, float32 or float64")
        dtype = getattr(torch, dtype)
    need(isinstance(dtype, torch.dtype) and dtype.is_floating_point, "invalid floating dtype")
    need(any(dtype == getattr(torch, name) for name in _FLOATS.values()), "unsupported dtype")
    return dtype


def _bindings(model, reader):
    """Match the complete physical inventory before copying any parameters."""
    target = TorchSource(model)
    groups = {key: [key] for key in target.specs}
    for alias, key in target.aliases.items():
        groups[key].append(alias)
    available = reader.layout.by
    extra = available.keys() - groups.keys() - target.aliases.keys()
    if extra:
        raise ValueError(f"unexpected FQ tensor {min(extra)!r}")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    need(parameters.keys() <= groups.keys() | target.aliases.keys(), "incomplete native state")
    native = parameters | dict(model.named_buffers(remove_duplicate=False))
    bindings = []
    for key, names in groups.items():
        tensor = target.tensors[key]
        need(
            tensor.device.type == "cpu" and native.get(key) is tensor and not tensor.is_neg(),
            f"{key}: expected a native CPU parameter or buffer",
        )
        stored = [k for k in names if k in available]
        need(stored, f"missing FQ tensor {key!r}")
        for name in stored:
            need(available[name][:2] == target.specs[key], f"{name}: shape or dtype mismatch")
        bindings.append((tensor, stored))
    return bindings


def _restore(model, reader):
    import torch

    with torch.no_grad():
        for tensor, stored in _bindings(model, reader):
            # Compare *native bytes* for aliases, including BF16 and signed zeros.
            dst = tensor.detach()
            if dst.dtype == torch.bfloat16:
                dst = dst.view(torch.uint16)
            flat = dst.view(-1) if dst.is_contiguous() else None
            for start in range(0, dst.numel(), _CHUNK):
                n = min(_CHUNK, dst.numel() - start)
                block = reader.read(stored[0], start, n, native=True)
                for name in stored[1:]:
                    other = reader.read(name, start, n, native=True)
                    need(block.tobytes() == other.tobytes(), f"{name}: conflicting tied weights")
                if flat is not None:
                    flat[start : start + n].copy_(torch.from_numpy(block))
                else:
                    dst.numpy().flat[start : start + n] = block
            if flat is None:
                torch.autograd.graph.increment_version(tensor)


def from_pretrained(
    source, *, config, dtype=None, auto_class=None, expected_sha256=None, backend=None
):
    """Construct a CPU model, restore its native state from local FQ, and return it in eval mode.

    config is a trusted PretrainedConfig, local JSON or local configuration directory.
    auto_class defaults to AutoModelForCausalLM. dtype selects the construction dtype
    and never authorizes conversion of a mismatched stored tensor. The default infers
    a uniform floating dtype and uses the supplied configuration for mixed archives.
    Config and tokenizer are outside the archive and its optional SHA-256 check.
    """
    import torch
    from transformers import AutoModelForCausalLM

    if not isinstance(source, (bytes, bytearray, memoryview)):
        source = _local(source, "FQ archive")
        need(source.is_file(), "expected a single local FQ file")
    cls = AutoModelForCausalLM if auto_class is None else auto_class
    need(callable(getattr(cls, "from_config", None)), "expected a Transformers Auto class")
    cfg = _config(config)
    need(getattr(cfg, "quantization_config", None) is None, "use a native, dense configuration")
    with open_archive(source, expected_sha256=expected_sha256, backend=backend) as reader:
        weight_dtype = _dtype(dtype, reader.layout.by)
        options = {}
        if weight_dtype is not None:
            # Transformers 5 calls this dtype. Versions 4.x may only have torch_dtype.
            key = "dtype" if hasattr(cfg, "dtype") else "torch_dtype"
            options[key] = weight_dtype
            setattr(cfg, key, weight_dtype)
        # Avoid advancing the caller's CPU RNG while the temporary initial values are built.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = cls.from_config(cfg, trust_remote_code=False, **options)
            model.tie_weights()
        _restore(model, reader)
    return model.eval()
