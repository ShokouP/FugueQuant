"""Local checkpoint streaming and opt-in replacement of verified linear projections."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .archive import _CHUNK
from .io import _digest
from .io import open as open_fq
from .layout import need
from .torch import _tensor


def _key(x):
    return isinstance(x, str) and x and x.isprintable() and not x.startswith(".")


@dataclass(frozen=True)
class Options:
    path: Path
    sha256: str | None
    aliases: dict
    linears: dict
    kernel: str
    cast: str

    @classmethod
    def parse(cls, extra):
        """Parse user-supplied options, never a model repository configuration."""
        need(isinstance(extra, Mapping), "provide model_loader_extra_config as a dictionary")
        need(
            not set(extra) - {"path", "sha256", "aliases", "linears", "kernel", "cast"},
            "unknown FQ loader option",
        )
        path = extra.get("path")
        need(
            isinstance(path, (str, os.PathLike)) and Path(path).is_file(),
            "path must be a readable local FQ file",
        )
        sha = extra.get("sha256")
        aliases = extra.get("aliases", {})
        need(
            isinstance(aliases, Mapping) and all(_key(k) and _key(v) for k, v in aliases.items()),
            "aliases must map an extra checkpoint key to a stored key",
        )
        rows = extra.get("linears", {})
        need(isinstance(rows, Mapping), "linears must map layer names to matrix names")
        linears = {}
        for k, value in rows.items():
            v = [value] if isinstance(value, str) else value
            need(
                _key(k) and isinstance(v, (tuple, list)) and v and all(_key(name) for name in v),
                "invalid linear projection",
            )
            linears[k] = tuple(v)
        flattened = [name for v in linears.values() for name in v]
        need(len(set(flattened)) == len(flattened), "multiple uses of a packed matrix")
        kernel = extra.get("kernel", "auto")
        need(
            kernel in ("auto", "cpu", "triton") and (linears or kernel == "auto"),
            "invalid FQ kernel or no target layers",
        )
        cast = extra.get("cast", "native")
        need(cast in ("native", "bfloat16", "float16", "float32"), "invalid staging dtype")
        return cls(
            Path(path).resolve(strict=True),
            _digest(sha) if sha is not None else None,
            dict(aliases),
            linears,
            kernel,
            cast,
        )

    def check(self, reader):
        keys = reader.layout.by
        need(
            not self.aliases.keys() & keys.keys() and set(self.aliases.values()) <= keys.keys(),
            "unknown or conflicting FQ aliases",
        )
        for names in self.linears.values():
            for key in names:
                need(
                    key in keys and len(keys[key][1]) == 2 and keys[key][2],
                    f"{key}: expected a coded projection",
                )

    def open(self):
        return open_fq(self.path, expected_sha256=self.sha256)

    def weights(self, reader):
        import torch

        self.check(reader)
        ties = {}
        for alias, name in self.aliases.items():
            ties.setdefault(name, []).append(alias)
        for key in reader:
            t = _tensor(reader, key)
            if self.cast != "native" and t.is_floating_point():
                t = t.to(getattr(torch, self.cast))
                need(torch.isfinite(t).all().item(), f"{key}: overflow on staging cast")
            yield key, t
            for alias in ties.get(key, ()):
                yield alias, t


def iter_weights(path, *, expected_sha256=None, aliases=None, cast="native"):
    """Yield CPU tensors by checkpoint key. The caller owns architecture mapping."""
    options = Options.parse(
        {
            "path": path,
            "sha256": expected_sha256,
            "aliases": {} if aliases is None else aliases,
            "cast": cast,
        }
    )
    with options.open() as reader:
        yield from options.weights(reader)


def _compare(layer, reader, names, cast):
    import torch

    w = layer.weight
    need(
        w.ndim == 2
        and w.device.type in ("cpu", "cuda")
        and w.is_contiguous()
        and w.dtype in (torch.float16, torch.bfloat16, torch.float32),
        "expected unmodified, contiguous dense projection",
    )
    rows, cols = w.shape
    flat = w.detach().view(-1)
    offset = 0
    for key in names:
        dt, shape, _ = reader.layout.by[key]
        need(
            shape[1] == cols and offset + shape[0] * cols <= rows * cols,
            "incompatible packed projection dimensions",
        )
        for start in range(0, shape[0] * cols, _CHUNK):
            count = min(_CHUNK, shape[0] * cols - start)
            ref = torch.from_numpy(reader.read(key, start, count, native=True))
            if dt == "BF16":
                ref = ref.view(torch.bfloat16)
            if cast != "native":
                ref = ref.to(getattr(torch, cast))
            ref = ref.to(w.dtype)
            need(
                torch.isfinite(ref).all().item()
                and torch.equal(ref, flat[offset + start : offset + start + count].cpu()),
                f"{key}: loaded weight, precision or row order differs from FQ",
            )
        offset += shape[0] * cols
    need(offset == flat.numel(), "incomplete row fusion")


def bind_linears(model, reader, options, *, linear_base, unquantized, method_factory):
    """Install only explicit, verified full projections. Eager, inference-only TP=1."""
    from .runtime import PackedLinear

    if not options.linears:
        return []
    options.check(reader)

    def storage(p):
        return (p.device, p.untyped_storage().data_ptr())

    shares = Counter(
        storage(p)
        for _, p in model.named_parameters(remove_duplicate=False)
        if not p.is_meta and p.numel()
    )
    shares.update(
        storage(p)
        for _, p in model.named_buffers(remove_duplicate=False)
        if not p.is_meta and p.numel()
    )
    jobs = []
    seen = set()
    for target, names in options.linears.items():
        layer = model.get_submodule(target)
        need(id(layer) not in seen, "duplicate projection through a module alias")
        seen.add(id(layer))
        need(
            isinstance(layer, linear_base)
            and isinstance(layer.quant_method, unquantized)
            and getattr(layer, "tp_size", 1) == 1
            and not hasattr(layer, "_fq_matrix"),
            "only untouched, local unquantized linear layers are supported",
        )
        w = layer._parameters.get("weight")
        need(
            w is not None and not w.is_meta and shares[storage(w)] == 1,
            f"{target}: missing, shared or packed weight",
        )
        need(
            options.kernel == "auto"
            or (options.kernel == "cpu" and w.device.type == "cpu")
            or (options.kernel == "triton" and w.device.type == "cuda"),
            "kernel/device mismatch",
        )
        _compare(layer, reader, names, options.cast)
        op = PackedLinear.from_archive(reader, names, device=w.device, kernel=options.kernel)
        jobs.append((target, layer, op, method_factory()))
    # No module changes until every mapping and byte range has passed.
    for _, layer, op, method in jobs:
        layer.add_module("_fq_matrix", op)
        layer.quant_method = method
        layer.register_parameter("weight", None)
    return [(name, op.packed_bytes) for name, _, op, _ in jobs]


class LoaderMixin:
    """Share the same checked file handle across parameter staging and packing."""

    def _init_fq(self, config):
        self._fq = Options.parse(config.model_loader_extra_config)
        self._reader = None
        self.fq_bound = []

    def _check_load(self, model_config):
        need(not getattr(model_config, "modelopt_quant", None), "incompatible online quantization")
        need(not self.fq_bound and self._reader is None, "FQ does not support packed reloads")

    def download_model(self, model_config):
        # FQ weights are already local. Never fall through to a hub downloader.
        with self._fq.open() as archive:
            self._fq.check(archive)

    def _iter_fq(self, model_config, model):
        need(not getattr(model, "secondary_weights", None), "secondary weight sources unsupported")
        need(not getattr(model_config, "modelopt_quant", None), "incompatible online quantization")
        need(
            getattr(model_config, "quantization", None) in (None, "fuguequant"),
            "cannot stack another quantizer with this loader",
        )
        ctx = nullcontext(self._reader) if self._reader is not None else self._fq.open()
        with ctx as reader:
            yield from self._fq.weights(reader)


class PackedMethod:
    """Shared implementation of the engine apply hook, independent of its TP wrappers."""

    def create_weights(self, *args, **kwargs):
        raise RuntimeError("FQ packing is installed once after checkpoint mapping")

    def process_weights_after_loading(self, layer):
        need(hasattr(layer, "_fq_matrix"), "unbound FQ method")

    def apply(self, layer, x, bias=None):
        return layer._fq_matrix(x, bias)

    def apply_into(self, layer, x, output, bias=None):
        result = self.apply(layer, x, bias)
        need(
            output.shape == result.shape
            and output.device == result.device
            and output.dtype == result.dtype,
            "unexpected linear output buffer",
        )
        output.copy_(result)
        return output
