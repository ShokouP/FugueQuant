"""Portable profile for small self-contained ONNX graphs with float initializers.

Conversion only. This module never evaluates a graph, imports a custom operator
or accesses external model weights. Use trusted input models and archives.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._frame import MAX_COUNT, Field

LIMIT = 8 << 20


def _check(model):
    import onnx

    if (
        model.functions
        or model.training_info
        or model.graph.sparse_initializer
        or any(a.domain not in ("", "ai.onnx") for a in model.graph.node)
    ):
        raise ValueError("only simple single-graph inference models are supported")
    forbidden = {
        onnx.AttributeProto.TENSOR,
        onnx.AttributeProto.TENSORS,
        onnx.AttributeProto.SPARSE_TENSOR,
        onnx.AttributeProto.SPARSE_TENSORS,
        onnx.AttributeProto.GRAPH,
        onnx.AttributeProto.GRAPHS,
    }
    if any(attr.type in forbidden for n in model.graph.node for attr in n.attribute):
        raise ValueError(
            "embedded constants and nested graphs are outside this profile"
        )
    names = set()
    for t in model.graph.initializer:
        if (
            not t.name
            or t.name in names
            or t.external_data
            or t.data_location != onnx.TensorProto.DEFAULT
            or t.data_type
            not in (
                onnx.TensorProto.FLOAT,
                onnx.TensorProto.INT64,
                onnx.TensorProto.INT32,
            )
        ):
            raise ValueError("unsupported, duplicate or external initializer")
        names.add(t.name)


def from_onnx(path):
    import onnx

    path = Path(path)
    if path.stat().st_size > LIMIT:
        raise ValueError("outside small-graph profile")
    m = onnx.load_model_from_string(path.read_bytes())
    _check(m)
    onnx.checker.check_model(m)
    pieces, layout, fixed = [], [], []
    for t in m.graph.initializer:
        if t.data_type == onnx.TensorProto.FLOAT:
            a = onnx.numpy_helper.to_array(t)
            if a.size == 0 or not np.isfinite(a).all():
                raise ValueError("finite nonempty weights required")
            pieces.append(a.ravel())
            layout.append([t.name, list(a.shape)])
        else:
            fixed.append(t)
    if not pieces or sum(p.size for p in pieces) > MAX_COUNT:
        raise ValueError("no weights or too large")
    del m.graph.initializer[:]
    m.graph.initializer.extend(fixed)
    return Field(
        np.concatenate(pieces),
        {"profile": "onnx-f32", "layout": layout},
        {"graph": np.frombuffer(m.SerializeToString(), "u1").copy()},
    )


def model_bytes(field):
    import onnx

    if field.attrs.get("profile") != "onnx-f32" or set(field.aux) != {"graph"}:
        raise ValueError("ONNX profile required")
    m = onnx.load_model_from_string(field.aux["graph"].tobytes())
    _check(m)
    if any(t.data_type == onnx.TensorProto.FLOAT for t in m.graph.initializer):
        raise ValueError("unexpected embedded floating parameters")
    x = np.asarray(field.values)
    if x.ndim != 1 or x.dtype.str != "<f4" or not np.isfinite(x).all():
        raise ValueError("expected finite F32 weights")
    offset = 0
    for name, shape in field.attrs["layout"]:
        import math

        if type(name) is not str or any(type(u) is not int or u < 1 for u in shape):
            raise ValueError("bad initializer record")
        end = offset + math.prod(shape)
        if end > x.size:
            raise ValueError("truncated weight vector")
        m.graph.initializer.append(
            onnx.numpy_helper.from_array(x[offset:end].reshape(shape), name=name)
        )
        offset = end
    if offset != x.size:
        raise ValueError("unreferenced weights")
    _check(m)
    onnx.checker.check_model(m)
    return m.SerializeToString()


def to_onnx(field, path):
    blob = model_bytes(field)
    with Path(path).open("xb") as stream:
        stream.write(blob)
    return Path(path)
