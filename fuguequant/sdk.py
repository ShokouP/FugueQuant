"""Public SDK surface. All source kinds feed the same byte planner and packet writer."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .archive import Reader
from .archive import plan as array_layout
from .core import source_bytes, write_file
from .gguf import GgufSource
from .hub import _HUB, HubSource
from .layout import Layout, need
from .numpy import ArraySource, SignalSource
from .onnx import OnnxSource
from .planner import Plan, parse_size
from .safetensors import SafeSource

_UNSET = object()


class SourcePlan(Plan):
    """A plan with provenance, never holding a model, open file or network handle."""

    def __init__(self, layout, source, *, budget=None, field_cap=None):
        super().__init__(layout, budget=budget, field_cap=field_cap)
        self.storage_view_bytes = source_bytes(source.specs)
        self.source_bytes = getattr(source, "original_bytes", self.storage_view_bytes)
        self.aliases = dict(getattr(source, "aliases", {}))
        self.commit = getattr(source, "commit", None)
        self.repo_id = getattr(source, "repo_id", None)
        self.http = getattr(source, "stats", None)

    def receipt(self):
        data = super().receipt()
        data.update(
            source_bytes=self.source_bytes,
            storage_view_bytes=self.storage_view_bytes,
            aliases=self.aliases.copy(),
        )
        if self.commit:
            data.update(repo_id=self.repo_id, commit=self.commit, http=dict(self.http))
        return data


class ArchivePlan(Plan):
    """Distinguish the bytes that exist from an alternative budget projection."""

    def __init__(self, reader, *, budget=None, field_cap=None):
        selected = reader.step if budget is None and field_cap is None else None
        super().__init__(reader.layout, budget=budget, field_cap=field_cap, step=selected)
        self.stored_step, self.stored_bytes = reader.step, reader.size
        self.hypothetical = self.step != self.stored_step
        self.commit = getattr(reader, "commit", None)
        self.http = getattr(reader, "http", None)

    def _stored(self, data):
        data.update(
            stored_step=self.stored_step,
            stored_bytes=self.stored_bytes,
            hypothetical=self.hypothetical,
        )
        if self.commit:
            data["commit"] = self.commit
        if self.http:
            data["http"] = self.http.copy()
        return data

    def receipt(self):
        return self._stored(super().receipt())

    def locate(self, name, group=0):
        return self._stored(super().locate(name, group))


def _make_plan(source, *, budget=None, field_cap=None, roles=None, profile="standard"):
    if roles is not None:
        need(isinstance(roles, Mapping), "roles must be a mapping of tensor names to roles")
        if isinstance(source, SignalSource):
            source.configure(roles)
    assigned = dict(getattr(source, "default_roles", {}))
    if roles is not None:
        assigned.update(roles)
    layout = Layout.from_specs(source.specs, roles=assigned, profile=profile)
    return SourcePlan(layout, source, budget=budget, field_cap=field_cap)


def plan_specs(specs, budget=None, *, field_cap=None, roles=None, profile="standard"):
    """Plan from {name: ('BF16'|'F32'|..., shape)} without any weights."""
    return Plan(
        Layout.from_specs(specs, roles=roles, profile=profile), budget=budget, field_cap=field_cap
    )


def _is_hub(value):
    if not isinstance(value, str):
        return False
    if value.startswith("hf://"):
        return True
    # Explicit Path objects remain local. Do not reinterpret misspelled filenames,
    # absolute paths, relative ./foo paths or arbitrary URLs as Hub repositories.
    return (
        value.count("/") == 1
        and not value.startswith((".", "/"))
        and not value.endswith("/")
        and "\\" not in value
        and ":" not in value
        and not value.lower().endswith(
            (
                ".npz",
                ".npy",
                ".bin",
                ".safetensors",
                ".onnx",
                ".json",
                ".pt",
                ".pth",
                ".fq",
                ".gguf",
            )
        )
        and not Path(value).exists()
    )


@contextmanager
def _source(obj, *, revision="main", subfolder="", endpoint=_HUB, timeout=30):
    if _is_hub(obj):
        with HubSource(
            obj.removeprefix("hf://"),
            revision=revision,
            subfolder=subfolder,
            endpoint=endpoint,
            timeout=timeout,
        ) as src:
            yield src
        return
    need(
        revision == "main" and subfolder == "" and endpoint == _HUB,
        "revision, endpoint and subfolder require a Hub model ID",
    )
    if isinstance(obj, (str, os.PathLike)):
        path = Path(obj)
        if path.is_dir() or path.suffix.lower() in (".safetensors", ".json"):
            with SafeSource(path) as src:
                yield src
        elif path.suffix.lower() == ".onnx":
            with OnnxSource(path) as src:
                yield src
        elif path.suffix.lower() == ".gguf":
            with GgufSource(path) as src:
                yield src
        elif path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            need(isinstance(array, np.memmap), "expected a memory-mappable NPY file")
            try:
                yield SignalSource(array)
            finally:
                array._mmap.close()
        else:
            from .adapters import load_arrays

            yield ArraySource(load_arrays(path))
    elif isinstance(obj, np.ndarray):
        yield SignalSource(obj)
    elif isinstance(obj, Mapping) and all(isinstance(v, np.ndarray) for v in obj.values()):
        yield ArraySource(obj)
    elif isinstance(obj, (HubSource, SafeSource, OnnxSource, GgufSource)):
        # The caller retains ownership when reusing one open snapshot.
        yield obj
    elif "onnx" in sys.modules and isinstance(obj, sys.modules["onnx"].ModelProto):
        with OnnxSource(obj) as src:
            yield src
    else:
        torch = sys.modules.get("torch")
        need(
            torch is not None and isinstance(obj, (torch.nn.Module, Mapping)),
            "expected CPU weights, a NumPy array, a local checkpoint or a public Hub ID",
        )
        from .torch import TorchSource

        yield TorchSource(obj)


def _limits(budget, field_cap):
    need(
        field_cap is None or (type(field_cap) is int and field_cap >= 0),
        "field_cap must be a nonnegative integer",
    )
    return parse_size(budget) if budget is not None else None


def plan(
    state,
    budget=_UNSET,
    *,
    field_cap=None,
    roles=None,
    profile="standard",
    revision="main",
    subfolder="",
    endpoint=_HUB,
    timeout=30,
    s3_client=None,
    s3_version_id=None,
    s3_region="us-east-1",
):
    """Choose the longest feasible path prefix. Inspect .feasible before packing.

    For compatibility fq.plan(numpy_mapping) still returns the v0.2 Layout.
    Use budget=None explicitly to request the anchor as a queryable Plan.
    """
    s3 = isinstance(state, str) and state.startswith("s3://")
    need(
        s3 or (s3_client is None and s3_version_id is None and s3_region == "us-east-1"),
        "S3 options require an s3:// archive",
    )
    if (
        budget is _UNSET
        and field_cap is None
        and isinstance(state, Mapping)
        and all(isinstance(v, np.ndarray) for v in state.values())
        and revision == "main"
        and not subfolder
        and endpoint == _HUB
    ):
        return array_layout(state, roles=roles, profile=profile)
    limit = _limits(None if budget is _UNSET else budget, field_cap)
    if (
        s3
        or isinstance(state, (Layout, Reader))
        or isinstance(state, (str, os.PathLike))
        and (str(state).lower().endswith(".fq") or str(state).startswith(("https://", "http://")))
    ):
        need(
            roles is None and profile == "standard",
            "an existing layout already fixes roles and profile",
        )
        if isinstance(state, Layout):
            return Plan(state, budget=limit, field_cap=field_cap)
        if isinstance(state, Reader):
            return ArchivePlan(state, budget=limit, field_cap=field_cap)
        from .io import open as open_archive

        need(not subfolder, "subfolder requires a Hub checkpoint")
        with open_archive(
            state,
            revision=revision,
            endpoint=endpoint,
            timeout=timeout,
            s3_client=s3_client,
            s3_version_id=s3_version_id,
            s3_region=s3_region,
        ) as reader:
            return plan(reader, budget=limit, field_cap=field_cap)
    with _source(
        state, revision=revision, subfolder=subfolder, endpoint=endpoint, timeout=timeout
    ) as src:
        return _make_plan(src, budget=limit, field_cap=field_cap, roles=roles, profile=profile)


def compress(
    source,
    output,
    *,
    budget=None,
    field_cap=None,
    roles=None,
    profile="standard",
    revision="main",
    subfolder="",
    endpoint=_HUB,
    timeout=30,
    backend=None,
    expected_header_sha256=None,
):
    """Compress to a new file and return an exact byte receipt with SHA-256.

    A public model ID resolves to one immutable revision per call. Supply a
    previous plan's commit and header digest to bind two separate calls.
    """
    limit = _limits(budget, field_cap)
    path = Path(output)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {path}")
    with _source(
        source, revision=revision, subfolder=subfolder, endpoint=endpoint, timeout=timeout
    ) as src:
        p = _make_plan(src, budget=limit, field_cap=field_cap, roles=roles, profile=profile)
        need(
            p.feasible,
            f"infeasible budget: need at least {p.minimum_bytes} bytes "
            f"and {p.minimum_fields} fields",
        )
        if expected_header_sha256 is not None:
            need(
                isinstance(expected_header_sha256, str)
                and p.receipt()["header_sha256"] == expected_header_sha256.lower(),
                "selected FQ header differs from expected plan",
            )
        result = write_file(src, p, path, backend=backend)
        if p.commit:
            result["http"] = src.stats
        return result


def decompress(
    source,
    output,
    *,
    max_shard_size=None,
    graph=None,
    external_data=False,
    template=None,
    names=None,
    private_gguf=False,
    **kwargs,
):
    """Restore a new .safetensors, sharded folder, .npz, .npy, GGUF or ONNX graph."""
    from .io import open as open_archive
    from .safetensors import export

    path = Path(output)
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        need(template is not None, "GGUF output needs a trusted floating GGUF template")
        need(type(private_gguf) is bool, "private_gguf must be boolean")
        need(
            max_shard_size is None and graph is None and not external_data,
            "GGUF output cannot use ONNX or sharding options",
        )
        if private_gguf:
            from .gguf_native import export as write_gguf
        else:
            from .gguf import export as write_gguf
        return write_gguf(source, template, path, names=names, **kwargs)
    need(
        template is None and names is None and private_gguf is False,
        "template, names and private_gguf require a .gguf output",
    )
    if suffix == ".onnx":
        from .onnx import restore

        need(graph is not None, "ONNX output needs a trusted graph template")
        need(max_shard_size is None, "shard size is for safetensors directories")
        return restore(graph, source, path, external_data=external_data, **kwargs)
    need(graph is None and external_data is False, "graph and external_data need ONNX output")
    if suffix in (".npz", ".npy"):
        need(max_shard_size is None, "shard size is for safetensors directories")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {path}")
    if suffix == ".npy":
        from .numpy import decode

        data = decode(source, **kwargs)
        f = path.open("xb")
        try:
            with f:
                np.save(f, data, allow_pickle=False)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return {"output": str(path), "bytes": path.stat().st_size, "tensors": 1}
    with open_archive(source, **kwargs) as f:
        if suffix == ".npz":
            from .adapters import save_npz

            save_npz(f.state(native=True), path)
            return {"output": str(path), "bytes": path.stat().st_size, "tensors": len(f.layout.by)}
        cap = None if max_shard_size is None else parse_size(max_shard_size)
        return export(f, path, max_shard_size=cap)
