"""Optional framework adapters. Importing the native codec needs only NumPy."""

from __future__ import annotations

import itertools
import re
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from .archive import Reader
from .layout import need


def from_torch(state):
    """Convert a dense CPU state dict, refusing overlaps instead of double billing."""
    import torch

    arrays = {}
    ranges = []
    for key, t in state.items():
        need(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and not t.is_quantized
            and t.device.type == "cpu",
            f"{key}: expected a dense CPU tensor",
        )
        # Check source spans before making contiguous copies. This is conservative
        # for interleaved views. Explicitly clone a view if stored independently.
        need(t.numel() > 0, f"{key}: empty tensor")
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
        ranges.append((t.data_ptr(), t.data_ptr() + span * t.element_size(), key))
        t = t.detach().resolve_conj().resolve_neg().contiguous()
        arrays[key] = t.view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
    ranges.sort()
    for a, b in itertools.pairwise(ranges):
        need(
            a[1] <= b[0],
            f"overlapping storage: {a[2]!r}, {b[2]!r}. Store shared weights only once.",
        )
    return arrays


def to_torch(source, *, expected_sha256=None):
    """Return a CPU state dict, including real bfloat16 tensors for BF16 sources."""
    import torch

    result = {}
    with Reader(source, expected_sha256=expected_sha256) as r:
        for k, (dt, _, _) in r.layout.by.items():
            t = torch.from_numpy(r.tensor(k, native=True))
            result[k] = t.view(torch.bfloat16) if dt == "BF16" else t
    return result


def from_jax(state):
    """Convert an already flattened mapping of JAX arrays. Names are preserved."""
    return {name: np.asarray(x) for name, x in state.items()}


def to_jax(source, *, expected_sha256=None):
    """Return a flat JAX mapping. Refuse silent 64-to-32 bit narrowing."""
    import jax.numpy as jnp

    result = {}
    with Reader(source, expected_sha256=expected_sha256) as r:
        for k, (dt, _, _) in r.layout.by.items():
            a = r.tensor(k, native=True)
            t = jnp.asarray(a)
            need(np.dtype(t.dtype) == a.dtype, f"{k}: enable JAX x64 before loading 64-bit weights")
            result[k] = t.view(jnp.bfloat16) if dt == "BF16" else t
    return result


def from_onnx(model):
    """Extract dense embedded floating top-level initializers from an ONNX ModelProto."""
    from onnx import TensorProto, numpy_helper

    arrays = {}
    names = set()
    need(not model.graph.sparse_initializer, "sparse initializers are unsupported")
    for t in model.graph.initializer:
        need(t.name and t.name not in names, "empty or duplicate initializer")
        names.add(t.name)
        need(
            not t.external_data and t.data_location != TensorProto.EXTERNAL,
            "external ONNX data must be materialized by the caller",
        )
        if t.data_type in (
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.BFLOAT16,
            TensorProto.DOUBLE,
        ):
            a = numpy_helper.to_array(t)
            arrays[t.name] = a.view(np.uint16) if t.data_type == TensorProto.BFLOAT16 else a
    need(arrays, "no floating initializers")
    return arrays


def to_onnx(model, source, *, expected_sha256=None, backend=None):
    """Copy a trusted graph and replace its floating initializers by exact name."""
    from onnx import TensorProto, numpy_helper

    expected = from_onnx(model)
    dst = deepcopy(model)
    with Reader(source, expected_sha256=expected_sha256, backend=backend) as r:
        need(set(expected) == set(r.keys()), "ONNX initializer names differ")
        for t in dst.graph.initializer:
            if t.name not in expected:
                continue
            a = r.tensor(t.name, native=True)
            old = expected[t.name]
            need(
                a.shape == old.shape and a.dtype == old.dtype,
                "ONNX initializer shape or dtype differs",
            )
            if t.data_type == TensorProto.BFLOAT16:
                import ml_dtypes

                a = a.view(ml_dtypes.bfloat16)
            replacement = numpy_helper.from_array(a, t.name)
            need(replacement.data_type == t.data_type, "unexpected initializer type")
            t.CopyFrom(replacement)
    return dst


def _member(key):
    # JAX uses names with forward slashes. Avoid ambiguous or unsafe ZIP entries.
    need(
        isinstance(key, str)
        and "\0" not in key
        and "\\" not in key
        and not re.match("^[A-Za-z]:", key)
        and all(x not in ("", ".", "..") for x in key.split("/")),
        "unsafe NPZ member name",
    )
    return key + ".npy"


def load_arrays(path):
    """Load a local NPZ, single safetensors file or self-contained ONNX file.

    No downloads, network-loaded code, pickle, or ONNX external data.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with zipfile.ZipFile(path) as z:
            state = {}
            for member in z.infolist():
                key = member.filename[:-4]
                need(
                    member.filename == _member(key) and key not in state,
                    "invalid or duplicate NPZ member",
                )
                with z.open(member) as handle:
                    a = np.lib.format.read_array(handle, allow_pickle=False)
                    need(not handle.read(1), "trailing data in NPY member")
                state[key] = a
            return state
    if suffix == ".safetensors":
        import ml_dtypes  # noqa: F401 - registers bfloat16 with NumPy
        from safetensors import safe_open

        with safe_open(str(path), framework="numpy") as f:
            return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 - safe_open accessor
    if suffix == ".onnx":
        import onnx

        return from_onnx(onnx.load(str(path), load_external_data=False))
    raise ValueError("expected .npz, .safetensors or .onnx")


def save_npz(state, path):
    """Create an NPZ without pickle. Names such as 'file' remain valid keys."""
    entries = [(_member(k), a) for k, a in state.items()]
    path = Path(path)
    f = path.open("xb")
    try:
        with f, zipfile.ZipFile(f, "w") as z:
            for name, a in entries:
                item = zipfile.ZipInfo(name)
                with z.open(item, mode="w", force_zip64=True) as handle:
                    np.lib.format.write_array(handle, np.asarray(a), allow_pickle=False)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
