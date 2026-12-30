"""Run or rebuild three pinned, small FQ models with CPU NumPy.

Network access is opt-in. Only the selected public weight file is fetched.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from . import Reader, dumps
from .adapters import load_arrays
from .layout import need


@dataclass(frozen=True)
class Example:
    repo: str
    digest: str
    size: int
    source: str
    source_hash: str
    source_size: int


MODELS = {
    "cnn": Example(
        "Shokou1/FugueQuant-MNIST-CNN",
        "2883094eeea67104b2111fb9d2541fc8ed8edafdd077d74dc8a42490274a8a9b",
        613987,
        "cmaeti/mnist-cnn/resolve/dd00ea6fffad752ea2dd9cebceebd95fa9cfbc95/mnist-cnn.safetensors",
        "ee8326a4b31466822379c10921f77d2e56dc6dea6a35fc2c49230e3393ae00e2",
        4800128,
    ),
    "mlp": Example(
        "Shokou1/FugueQuant-MNIST-MLP",
        "0e6fc66c8619c4739d9ff4be1db9407cc914c141ea2cc79df40673f83ecd853c",
        141401,
        "dacorvo/mnist-mlp/resolve/7ed1e96d182395fd7380ea8495b9eb2364ce9dc1/model.safetensors",
        "59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec",
        1077824,
    ),
    "gcn": Example(
        "Shokou1/FugueQuant-GCN-Cora",
        "3de5464f9ffb5589291cccaf160eaf8bb9ed5827c8a9eddcedeae6a9f7a45c6c",
        51115,
        "xaitalk/gcn-cora/resolve/dc1f44657e4a80ef5adc76c322c6b2ff42f10c3d/gcn_cora_jax.npz",
        "d2fe17181659b033c06512fa5f24e56ffbfb1467b30696bfd6112575679c193f",
        369266,
    ),
}


def _get(path, size, digest, remote=None):
    if path.exists():
        need(path.stat().st_size == size, "unexpected local length")
        data = path.read_bytes()
    else:
        need(remote is not None, "missing file (pass --download to fetch it)")
        with urlopen("https://huggingface.co/" + remote, timeout=60) as f:
            data = f.read(size + 1)
        need(
            len(data) == size and sha256(data).hexdigest() == digest, "download verification failed"
        )
        with path.open("xb") as f:
            f.write(data)
    need(len(data) == size and sha256(data).hexdigest() == digest, "unexpected file digest")
    return data


def _linear(x, w, key):
    return x @ w[key + ".weight"].T + w[key + ".bias"]


def _conv(x, w, key):
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(-2, -1))
    y = np.einsum("nchwxy,ocxy->nohw", windows, w[key + ".weight"], optimize=True)
    return np.maximum(y + w[key + ".bias"][None, :, None, None], 0)


def digit_logits(kind, w, pixels):
    """Logits for N grayscale digit images, bright ink, shape (N,28,28), range 0..255."""
    x = np.asarray(pixels, dtype="<f4")
    need(
        x.ndim == 3 and x.shape[1:] == (28, 28) and np.all((x >= 0) & (x <= 255)),
        "expected (N,28,28) pixels",
    )
    x = (x / np.float32(255) - np.float32(0.1307)) / np.float32(0.3081)
    if kind == "cnn":
        z = _conv(_conv(x[:, None, :, :], w, "conv1"), w, "conv2")
        z = z.reshape(len(x), 64, 12, 2, 12, 2).max(axis=(3, 5))
        return _linear(np.maximum(_linear(z.reshape(len(x), -1), w, "fc1"), 0), w, "fc2")
    need(kind == "mlp", "expected cnn or mlp")
    z = np.maximum(_linear(x.reshape(len(x), -1), w, "input_layer"), 0)
    z = np.maximum(_linear(z, w, "mid_layer"), 0)
    return _linear(z, w, "output_layer")


def graph_logits(w, features, adjacency):
    """Dense reference for small undirected subgraphs. Pass adjacency without self-loops."""
    x = np.asarray(features, dtype="<f4")
    a = np.asarray(adjacency, dtype="<f4")
    need(x.ndim == 2 and x.shape[1] == 1433 and np.isfinite(x).all(), "expected (N,1433) features")
    need(
        a.shape == (len(x), len(x))
        and (a >= 0).all()
        and np.isfinite(a).all()
        and np.all(a == a.T)
        and np.all(np.diag(a) == 0),
        "expected a symmetric, nonnegative graph with zero diagonal",
    )
    a = a + np.eye(len(x), dtype="<f4")
    scale = np.float32(1) / np.sqrt(a.sum(1))
    op = scale[:, None] * a * scale[None, :]
    for i in range(2):
        x = op @ (x @ w[f"params/JAXGCNLayer_{i}/Dense_0/kernel"])
        if i == 0:
            x = np.maximum(x, 0)
    return x


def demo_logits(kind, weights):
    """A hand-drawn seven, or an invented three-node graph. No benchmark data."""
    if kind == "gcn":
        x = np.zeros((3, 1433), dtype="<f4")
        x[0, [3, 23, 102]] = 1
        x[1, [5, 8, 54]] = 1
        x[2, [8, 99, 322]] = 1
        return graph_logits(weights, x, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    pixels = np.zeros((1, 28, 28), dtype="u1")
    pixels[0, 5:8, 6:22] = 255
    for row in range(7, 24):
        col = 19 - (row - 7) * 10 // 17
        pixels[0, row, col : col + 3] = 255
    return digit_logits(kind, weights, pixels)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("file", type=Path, help="path to model.fq (new output if rebuilding)")
    p.add_argument(
        "--rebuild", type=Path, metavar="ORIGINAL", help="encode a pinned upstream checkpoint"
    )
    p.add_argument(
        "--download", action="store_true", help="fetch the selected input if it is missing"
    )
    a = p.parse_args(argv)
    m = MODELS[a.model]
    try:
        if a.rebuild:
            need(not a.file.exists(), "choose a new output path")
            _get(a.rebuild, m.source_size, m.source_hash, m.source if a.download else None)
            blob = dumps(load_arrays(a.rebuild))
            need(
                sha256(blob).hexdigest() == m.digest,
                "encoded bytes differ from the reference build",
            )
            with a.file.open("xb") as f:
                f.write(blob)
        remote = m.repo + "/resolve/main/model.fq" if a.download else None
        raw = _get(a.file, m.size, m.digest, remote)
        with Reader(raw, expected_sha256=m.digest) as reader:
            logits = demo_logits(a.model, reader.state())
        need(np.isfinite(logits).all(), "nonfinite model output")
        print(f"{a.model}  {m.size:,} bytes  sha256={m.digest}")
        print("Synthetic input, predicted class IDs:", logits.argmax(-1).tolist())
    except (OSError, ValueError, ArithmeticError, ImportError) as exc:
        print(f"fq demo: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
