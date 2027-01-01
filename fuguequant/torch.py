"""Optional PyTorch adapter. Loading never unpickles or imports model code."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise

from .layout import need
from .numpy import ArraySource

_LABELS = {
    "torch.bfloat16": "BF16",
    "torch.float16": "F16",
    "torch.float32": "F32",
    "torch.float64": "F64",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.int16": "I16",
    "torch.int32": "I32",
    "torch.int64": "I64",
    "torch.bool": "BOOL",
}


def _state(obj):
    import torch

    if isinstance(obj, torch.nn.Module):
        obj = obj.state_dict(keep_vars=True)
    need(isinstance(obj, Mapping) and obj, "expected nn.Module or a nonempty state dict")
    need(all(isinstance(k, str) and k and "\0" not in k for k in obj), "invalid state key")
    return obj


def _version(t):
    try:
        return t._version
    except RuntimeError:  # Inference tensors do not track version counters.
        return None


class TorchSource:
    """Describe exact ties once, and expose bounded CPU slices on demand."""

    def __init__(self, model):
        import torch

        state = _state(model)
        self.tensors, self.specs, self.aliases = {}, {}, {}
        self._versions = {}
        spans, names = [], {}
        for key in sorted(state):
            t = state[key]
            need(
                isinstance(t, torch.Tensor)
                and t.layout == torch.strided
                and t.device.type in ("cpu", "meta")
                and not t.is_quantized,
                f"{key}: need a dense CPU tensor (meta is planning only)",
            )
            need(t.numel() > 0 and str(t.dtype) in _LABELS, f"{key}: unsupported dtype or shape")
            dims, strides = tuple(t.shape), tuple(t.stride())
            # Sufficient non-overlap condition, including transposes and regular
            # slices. Positive strides alone do not exclude as_strided aliases.
            length = 1
            for stride, dim in sorted(zip(strides, dims, strict=True)):
                if dim == 1:
                    continue
                need(
                    stride >= length,
                    f"{key}: possibly overlapping tensor; make a contiguous copy first",
                )
                length += (dim - 1) * stride
            meta = t.device.type == "meta"
            base = id(t) if meta else t.data_ptr()
            sig = (meta, base, t.dtype, dims, strides, t.is_neg(), t.is_conj())
            if sig in names:
                self.aliases[key] = names[sig]
                continue
            names[sig] = key
            if not meta:
                spans.append((base, base + length * t.element_size(), key))
            self.tensors[key] = t
            self.specs[key] = (_LABELS[str(t.dtype)], dims)
            self._versions[key] = _version(t)
        spans.sort()
        for prev, cur in pairwise(spans):
            need(
                prev[1] <= cur[0],
                f"overlapping views {prev[2]!r}, {cur[2]!r}; "
                "make independent contiguous copies or tie identical tensors",
            )
        self._name = self._array = None

    def read(self, name, start, count):
        import torch

        if self._name != name:
            t = self.tensors[name]
            need(t.device.type == "cpu", f"{name}: meta tensors have no data")
            t = t.detach().resolve_neg().resolve_conj()
            if t.dtype == torch.bfloat16:
                t = t.view(torch.uint16)
            self._array = ArraySource({name: t.numpy()})
            self._name = name
        return self._array.read(name, start, count)

    def check_stamps(self):
        for key, t in self.tensors.items():
            need(_version(t) == self._versions[key], f"{key}: tensor changed while encoding")


def compress(model, output, *, budget=None, **kwargs):
    """Encode a CPU module or state dict. See fq.compress for options."""
    from .sdk import compress as _compress

    return _compress(model, output=output, budget=budget, **kwargs)


def _tensor(reader, name):
    import torch

    t = torch.from_numpy(reader.tensor(name, native=True))
    return t.view(torch.bfloat16) if reader.layout.by[name][0] == "BF16" else t


def load_state_dict(source, *, aliases=None, **kwargs):
    """Return physical CPU tensors. Optional receipt aliases restore exact ties."""
    from .io import open as open_archive

    with open_archive(source, **kwargs) as reader:
        state = {name: _tensor(reader, name) for name in reader}
        if aliases is not None:
            need(isinstance(aliases, Mapping), "aliases must be a tensor name map")
            for key, other in aliases.items():
                need(
                    isinstance(key, str)
                    and key
                    and "\0" not in key
                    and key not in state
                    and isinstance(other, str)
                    and other in reader.layout.by,
                    f"invalid alias {key!r}",
                )
                state[key] = state[other]
    return state


def load_into(model, source, **kwargs):
    """Strictly restore a trusted CPU module, inferring ties from the target.

    The caller provides the architecture. Decode and check the complete state
    before calling load_state_dict. No missing key is silently initialized.
    """
    import torch

    from .io import open as open_archive

    need(isinstance(model, torch.nn.Module), "expected an instantiated PyTorch module")
    target = TorchSource(model)
    need(all(t.device.type == "cpu" for t in target.tensors.values()), "expected a CPU module")
    need(
        torch.is_inference_mode_enabled()
        or not any(torch.is_inference(t) for t in target.tensors.values()),
        "load into inference tensors under torch.inference_mode()",
    )
    groups = {k: [k] for k in target.specs}
    for alias, name in target.aliases.items():
        groups[name].append(alias)
    with open_archive(source, **kwargs) as reader:
        available = reader.layout.by
        need(set(available) <= set(groups) | set(target.aliases), "unexpected FQ tensor names")
        state = {}
        for key, names in groups.items():
            stored = [k for k in names if k in available]
            need(stored, f"missing FQ tensor {key!r}")
            for k in stored:
                need(available[k][:2] == target.specs[key], f"{k}: shape or dtype mismatch")
            tensor = _tensor(reader, stored[0])
            for k in stored[1:]:
                # A tied destination must never silently select one of two different weights.
                a = tensor.reshape(-1).view(torch.uint8)
                b = _tensor(reader, k).reshape(-1).view(torch.uint8)
                need(torch.equal(a, b), f"{k}: conflicting tied weights")
            state.update(dict.fromkeys(names, tensor))
    model.load_state_dict(state, strict=True)
    return model
