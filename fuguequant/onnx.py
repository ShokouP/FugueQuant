"""Dense, top-level floating initializers in a trusted ONNX inference graph."""

from __future__ import annotations

import math
import os
import re
import stat
from contextlib import nullcontext, suppress
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from threading import RLock

import numpy as np

from .adapters import from_onnx
from .archive import _CHUNK, DTYPES, Reader, _finite
from .layout import RAW, need

_DATA = (
    "raw_data",
    "float_data",
    "double_data",
    "int32_data",
    "int64_data",
    "uint64_data",
    "string_data",
)
_MAX_PROTO = (1 << 31) - 1
_DEVICE = re.compile(r"(?i)(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)")


def _stamp(st):
    need(stat.S_ISREG(st.st_mode), "expected a regular ONNX file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink


def _relative(location):
    parts = location.split("/")
    need(
        location.isprintable()
        and not any(c in location for c in '\\:*?"<>|')
        and all(
            part and not part.endswith((".", " ")) and not _DEVICE.match(part) for part in parts
        ),
        "unsafe ONNX external location",
    )
    return parts


def _sidecar(root, parts):
    path = root
    for part in parts:
        path = path / part
        st = path.lstat()
        need(
            not stat.S_ISLNK(st.st_mode)
            and not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            "ONNX external links are unsupported",
        )
    need(
        path.resolve(strict=True).is_relative_to(root) and st.st_nlink == 1,
        "ONNX sidecar must be a regular file with a single link inside the model directory",
    )
    return path, _stamp(st)


def _number(text):
    need(re.fullmatch("[0-9]{1,19}", text) and int(text) < 2**63, "invalid ONNX byte extent")
    return int(text)


def _external(tensor, nbytes):
    fields = {pair.key: pair.value for pair in tensor.external_data}
    need(
        len(fields) == len(tensor.external_data)
        and "location" in fields
        and fields.keys() <= {"location", "offset", "length"},
        "expected only location and optional offset/length in ONNX external data",
    )
    offset = _number(fields.get("offset", "0"))
    if "length" in fields:
        need(_number(fields["length"]) == nbytes, "wrong ONNX external length")
    need(offset + nbytes < 2**63, "ONNX extent too large")
    return _relative(fields["location"]), offset, "length" in fields


def _check_scope(model):
    need(
        model.HasField("graph")
        and not model.functions
        and not model.training_info
        and not model.graph.sparse_initializer,
        "expected a single dense ONNX inference graph without local functions",
    )
    for node in model.graph.node:
        for a in node.attribute:
            need(
                not a.HasField("g")
                and not a.graphs
                and not a.HasField("sparse_tensor")
                and not a.sparse_tensors,
                "nested ONNX graphs and sparse attributes are unsupported",
            )
            for t in (a.t, *a.tensors):
                need(not t.data_location and not t.external_data, "external ONNX attribute tensor")


def _types(t):
    floats = {t.FLOAT: "F32", t.FLOAT16: "F16", t.BFLOAT16: "BF16", t.DOUBLE: "F64"}
    widths = {
        t.BOOL: 1,
        t.UINT8: 1,
        t.INT8: 1,
        t.INT16: 2,
        t.UINT16: 2,
        t.INT32: 4,
        t.UINT32: 4,
        t.INT64: 8,
        t.UINT64: 8,
    }
    typed = {
        t.FLOAT: "float_data",
        t.DOUBLE: "double_data",
        t.INT64: "int64_data",
        t.UINT32: "uint64_data",
        t.UINT64: "uint64_data",
    }
    return floats, widths, typed


class OnnxSource:
    """Source for plan/compress. External data is read only on requested slices.

    The ONNX protobuf is loaded into memory. ModelProto inputs are copied and
    must be self-contained. Integer and boolean initializers stay in the graph.
    """

    def __init__(self, graph, *, _template=False):
        import onnx
        from google.protobuf.message import DecodeError

        self._stamps = {}
        graph_path = None
        if isinstance(graph, (str, os.PathLike)):
            graph_path = Path(graph).resolve(strict=True)
            st = _stamp(graph_path.stat())
            need(0 < st[2] < _MAX_PROTO, "expected a protobuf model smaller than 2 GiB")
            self._stamps[graph_path] = st
            # Explicit protobuf parser. Never let the loader resolve sidecars.
            try:
                self._model = onnx.load(graph_path, format="protobuf", load_external_data=False)
            except DecodeError as exc:
                raise ValueError("invalid ONNX protobuf") from exc
        else:
            need(isinstance(graph, onnx.ModelProto), "expected a local ONNX path or ModelProto")
            self._model = deepcopy(graph)
        _check_scope(self._model)
        self.specs, self._tensors, self._external = {}, {}, {}
        self._lock = RLock()
        self._cache = None
        self.closed = False
        spans = {}
        t = onnx.TensorProto
        floats, widths, typed = _types(t)
        for tensor in self._model.graph.initializer:
            name, kind = tensor.name, tensor.data_type
            need(name and "\0" not in name and name not in self._tensors, "bad ONNX name")
            self._tensors[name] = tensor
            need(not tensor.HasField("segment"), "segmented ONNX initializer")
            need(kind in floats or kind in widths, f"{name}: unsupported ONNX initializer type")
            shape = tuple(tensor.dims)
            numel = math.prod(shape)
            need(
                len(shape) <= 32 and all(d > 0 for d in shape) and numel < 2**60,
                f"{name}: invalid or empty ONNX initializer",
            )
            if kind in floats:
                self.specs[name] = (floats[kind], shape)
                nbytes = numel * RAW[floats[kind]]
            else:
                nbytes = numel * widths[kind]
            payloads = {key for key in _DATA if getattr(tensor, key)}
            if tensor.data_location == t.EXTERNAL:
                need(
                    not payloads and graph_path is not None, "external tensors require a model path"
                )
                parts, offset, explicit = _external(tensor, nbytes)
                # A restore replaces every floating initializer. Its old sidecar
                # can be absent. Non-floating constants are still mandatory.
                if _template and name in self.specs:
                    continue
                path, stamp = _sidecar(graph_path.parent, parts)
                need(path != graph_path and offset + nbytes <= stamp[2], "invalid ONNX file extent")
                need(explicit or offset + nbytes == stamp[2], "ambiguous ONNX length at offset")
                need(self._stamps.setdefault(path, stamp) == stamp, "ONNX sidecar changed")
                self._external[name] = (path, offset, nbytes)
                spans.setdefault(path, []).append((offset, offset + nbytes))
            else:
                need(
                    not tensor.external_data and not tensor.data_location, "ambiguous ONNX storage"
                )
                field = typed.get(kind, "int32_data")
                need(
                    (payloads == {"raw_data"} and len(tensor.raw_data) == nbytes)
                    or (payloads == {field} and len(getattr(tensor, field)) == numel),
                    f"{name}: inconsistent ONNX initializer data",
                )
        need(self.specs, "no floating ONNX initializers")
        for extents in spans.values():
            for first, second in pairwise(sorted(extents)):
                need(first[1] <= second[0], "overlapping ONNX external extents")
        self.check_stamps()

    def check_stamps(self):
        """Detect ordinary replacement, truncation, relinking and modification."""
        with self._lock:
            need(not self.closed, "closed ONNX source")
            for path, stamp in self._stamps.items():
                need(_stamp(path.lstat()) == stamp, "ONNX source changed")

    def _raw(self, name, start, nbytes):
        path, offset, length = self._external[name]
        need(0 <= start <= start + nbytes <= length, "invalid ONNX slice")
        stamp = self._stamps[path]
        with path.open("rb") as f:
            need(_stamp(os.fstat(f.fileno())) == stamp, "ONNX sidecar changed")
            f.seek(offset + start)
            data = f.read(nbytes)
            need(len(data) == nbytes, "short ONNX sidecar read")
            need(_stamp(os.fstat(f.fileno())) == stamp, "ONNX sidecar changed during read")
        return data

    def read(self, name, start, count):
        """Read native C-order elements. BF16 is returned as little-endian uint16 bits."""
        with self._lock:
            need(not self.closed, "closed ONNX source")
            label, shape = self.specs[name]
            size = math.prod(shape)
            need(type(start) is int and 0 <= start <= size, "invalid ONNX start")
            need(type(count) is int and 0 <= count <= size - start, "invalid ONNX count")
            dtype = np.dtype(DTYPES[label])
            if name in self._external:
                raw = self._raw(name, start * dtype.itemsize, count * dtype.itemsize)
                return np.frombuffer(raw, dtype=dtype).copy()
            if self._cache is None or self._cache[0] != name:
                # Keep the existing adapter's typed-field and BF16 semantics,
                # including when other initializers live in external files.
                part = type(self._model)()
                part.graph.initializer.add().CopyFrom(self._tensors[name])
                array = from_onnx(part)[name]
                need(
                    array.shape == shape and array.dtype.newbyteorder("<") == dtype,
                    "ONNX initializer shape or dtype differs",
                )
                self._cache = (name, array.reshape(-1))
            return self._cache[1][start : start + count].astype(dtype, copy=True)

    def close(self):
        with self._lock:
            self._model, self._cache = None, None
            self._tensors.clear()
            self.closed = True

    def __enter__(self):
        need(not self.closed, "closed ONNX source")
        return self

    def __exit__(self, *exc):
        self.close()


def _decoded(reader, key, label, shape):
    n = math.prod(shape)
    for start in range(0, n, _CHUNK):
        count = min(_CHUNK, n - start)
        chunk = reader.read(key, start, count, native=True)
        need(chunk.shape == (count,) and chunk.dtype == DTYPES[label], "bad decoded ONNX slice")
        _finite(chunk, label)
        yield chunk.tobytes()


def _populate(template, reader, sidecar):
    import onnx

    model = template._model
    # Keep tensor names, shapes, type tags, doc strings and metadata. Clear all
    # replaced payloads before constructing the next protobuf.
    for tensor in model.graph.initializer:
        if tensor.name in template.specs or tensor.name in template._external:
            for field in (*_DATA, "data_location", "external_data"):
                tensor.ClearField(field)
    estimate = model.ByteSize()
    for key, (label, shape) in template.specs.items():
        if sidecar is None:
            estimate += math.prod(shape) * RAW[label] + 32
    estimate += sum(extent[2] + 32 for extent in template._external.values())
    need(estimate < _MAX_PROTO, "ONNX graph exceeds protobuf limit, try external_data=True")
    total = 0
    for tensor in model.graph.initializer:
        key = tensor.name
        if key not in template.specs:
            if key in template._external:
                tensor.raw_data = template._raw(key, 0, template._external[key][2])
            continue
        label, shape = template.specs[key]
        nbytes = math.prod(shape) * RAW[label]
        chunks = _decoded(reader, key, label, shape)
        if sidecar is None:
            tensor.raw_data = b"".join(chunks)
        else:
            extent = {
                "location": Path(sidecar.name).name,
                "offset": str(total),
                "length": str(nbytes),
            }
            tensor.data_location = onnx.TensorProto.EXTERNAL
            for field, value in extent.items():
                tensor.external_data.add(key=field, value=value)
            for data in chunks:
                need(sidecar.write(data) == len(data), "short ONNX sidecar write")
            need(sidecar.tell() == total + nbytes, "wrong ONNX sidecar length")
        total += nbytes
    return total


def _write_graph(template, reader, dest, external_data):
    import onnx

    expected = {k: (dt, tuple(shape)) for k, (dt, shape, _) in reader.layout.by.items()}
    need(expected == template.specs, "ONNX initializer names, shapes or dtypes differ")
    sidecar = dest.with_name(dest.name + ".data") if external_data else None
    if sidecar is not None:
        _relative(sidecar.name)
    files = []
    try:
        with sidecar.open("xb") if sidecar else nullcontext() as stream:
            if sidecar:
                files.append(sidecar)
            total = _populate(template, reader, stream)
        template.check_stamps()
        need(template._model.ByteSize() < _MAX_PROTO, "ONNX graph exceeds protobuf limit")
        data = template._model.SerializeToString()
        with dest.open("xb") as f:
            files.append(dest)
            need(f.write(data) == len(data), "short ONNX graph write")
        try:
            onnx.checker.check_model(str(dest))
        except onnx.checker.ValidationError as exc:
            raise ValueError("restored ONNX graph failed validation") from exc
        return {
            "output": str(dest),
            "bytes": len(data) + (total if sidecar else 0),
            "graph_bytes": len(data),
            "external_data": str(sidecar) if sidecar else None,
            "external_bytes": total if sidecar else 0,
            "initializer_bytes": total,
            "tensors": len(expected),
        }
    except BaseException:
        for path in reversed(files):
            with suppress(OSError):
                path.unlink()
        raise


def restore(graph, source, output, *, expected_sha256=None, external_data=False, **reader_options):
    """Restore floating initializers into a copy of a trusted graph and validate.

    source accepts an open FQ Reader or a source supported by fuguequant.open.
    Existing readers remain open. The graph and optional .onnx.data are new
    files. The archive contains no computation graph or non-floating constants.
    """
    from .io import _digest
    from .io import open as open_fq

    dest = Path(output)
    need(dest.suffix.lower() == ".onnx", "expected an .onnx output path")
    need(type(external_data) is bool, "external_data must be boolean")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"refusing to overwrite {dest}")
    with OnnxSource(graph, _template=True) as template:
        if isinstance(source, Reader):
            need(not reader_options, "pass reader options when opening the archive")
            if expected_sha256 is not None:
                digest = _digest(expected_sha256)
                need(source.sha256() == digest, "SHA-256 mismatch")
            return _write_graph(template, source, dest, external_data)
        with open_fq(source, expected_sha256=expected_sha256, **reader_options) as reader:
            return _write_graph(template, reader, dest, external_data)
