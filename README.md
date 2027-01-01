# FugueQuant

[中文](README.zh-CN.md) · [Hands-on guide](docs/TUTORIAL.md) · [Qwen4-35B-A3B](docs/QWEN4.md) · [File format](docs/FORMAT.md) · [Releases](https://github.com/ShokouP/FugueQuant/releases)

[![FugueQuant · Qwen4-35B-A3B · 12.70 GB of text weights](docs/assets/qwen4-12-70.webp)](https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4)

<p align="center"><strong><a href="https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4">Try it in your browser</a> &nbsp; · &nbsp; <a href="https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant/resolve/ba99582d20da530502116fa275285b6fdfcdcc92/qwen4-35b-a3b-12.70GB.fq?download=true">Download 12.70 GB</a> &nbsp; · &nbsp; <a href="docs/QWEN4.md">Read one tensor</a></strong></p>

**Start with one expert.** Tap the heatmap to inspect 1,024 weights from the first two rows of a Qwen4 projection. The [browser demo](https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4) runs locally. Reproduce it in [Colab](https://colab.research.google.com/github/ShokouP/FugueQuant/blob/main/examples/qwen4_preview.ipynb) or with the [Python example](examples/qwen4_preview.py). Both request just 258 bytes of model data and run on CPU.

**Give a model a file-size limit in bytes.** FugueQuant (FQ) encodes floating-point weights into structured vector codes and shared gains. The planner accounts for the directory, raw tensors, codes, gains and partial packets before it writes the file. No calibration set, model forward pass or training step is needed to encode weights.

The portable codec runs on CPU with NumPy. Use the same file with PyTorch, JAX or a compatible ONNX graph. The streaming tools handle Qwen4-35B-A3B text weights and Mistral 5 Nano Preview logical tensors. A component tool covers IndexTTS 2.5.

## CPU products and progressive arrays in this checkout

Use [the advanced guide](docs/ADVANCED.md) for matrix-vector products on existing archives, a reusable binding, optional AVX2 kernels, energy-aware search and custom error weights. Scientific arrays can protect a sparse set of exact values, share gains by group, stream residual layers and check physical constraints on read. Install this checkout and run [the offline example](examples/advanced.py) with `python examples/advanced.py`. The tagged v0.2 quickstart below covers the original commands.

```sh
git clone --branch feat/cpu-matvec-progressive --depth 1 https://github.com/ShokouP/FugueQuant.git fq-cpu
cd fq-cpu
python -m pip install .
python examples/advanced.py
```

Try `python examples/qwen4_preview.py --matvec` to query the two public Qwen4 rows twice from a single 258-byte range. The command checks the packet digest before using it.

## Try it

Install from a tagged checkout with Python 3.10 or later.

```sh
git clone --branch v0.2 --depth 1 https://github.com/ShokouP/FugueQuant.git
cd FugueQuant
python -m pip install .
python -m fuguequant demo work
python -m fuguequant pack work/weights.npz work/small.fq --bytes 10000
python -m fuguequant verify work/small.fq
python -m fuguequant unpack work/small.fq work/small.npz
```

The offline demo creates its own arrays. In this example the next upgrade would overshoot the limit.

| Budget | Stored bytes | Unused | Next possible size on this path |
|---:|---:|---:|---:|
| 10,000 B | **9,786 B** | 214 B | 10,298 B |

```python
from fuguequant import Reader

with Reader("work/small.fq") as f:
    print(f.layout.by["layer.out.weight"])       # source dtype, shape, role
    print(f.read("layer.out.weight", 1018, 16))  # decode just the packets touched
```

## Run a real checkpoint

These commands download one small quantized file, check its pinned SHA-256 and run a NumPy forward pass on an invented input. No benchmark data or remote Python code is downloaded.

```sh
python -m fuguequant.play cnn cnn.fq --download
python -m fuguequant.play mlp mlp.fq --download
python -m fuguequant.play gcn gcn.fq --download
```

| Checkpoint | Stored weights | What to try |
|---|---:|---|
| [MNIST CNN](https://huggingface.co/Shokou1/FugueQuant-MNIST-CNN) | 613,987 B | Two convolutions and a dense head |
| [MNIST MLP](https://huggingface.co/Shokou1/FugueQuant-MNIST-MLP) | 141,401 B | A small fully connected classifier |
| [Cora GCN](https://huggingface.co/Shokou1/FugueQuant-GCN-Cora) | 51,115 B | Message passing on a three-node graph |
| [Qwen4-35B-A3B](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant) | 12.70 / 23.81 / 31.72 GB | Text weights including routed experts, phrase tables and MTP. See the [streaming guide](docs/QWEN4.md) before downloading. |
| [IndexTTS 2.5](https://huggingface.co/Shokou1/IndexTTS-2.5-FugueQuant) | 552.40 MB | Four [speech components](docs/INDEXTTS.md), including a separately licensed vocoder. License acceptance required. |
| [Mistral 5 Nano Preview](https://huggingface.co/Shokou1/Mistral-5-Nano-Preview-FugueQuant) | 27.81 GB | Text, vision and MTP. [Logical tensor extraction](docs/NANO.md) |

Browse the [Hugging Face collection](https://huggingface.co/collections/Shokou1/fuguequant-qwen4-35b-a3b-in-1270-gb-6b34c06bfe084ddc03f72cd3) for available files, upstream weights and license terms. [Rebuild a small model from its original checkpoint](docs/TUTORIAL.md#3-rebuild-a-published-model).

## Use your own weights

```python
import numpy as np
import fuguequant as fq

w = {"proj.weight": np.eye(128, dtype=np.float32)}
layout = fq.plan(w)
print(layout.lo, layout.hi)  # (bytes, fields)
receipt = fq.pack(w, "projection.fq", cap=10_000)
restored = fq.unpack("projection.fq", expected_sha256=receipt["sha256"])
print(receipt["bytes"], restored["proj.weight"].shape)
```

| Input | Install from the checkout | Guide |
|---|---|---|
| NumPy arrays or NPZ | `python -m pip install .` | [Control bytes and read slices](docs/TUTORIAL.md#2-choose-a-budget) |
| safetensors | `python -m pip install ".[safetensors]"` | [File commands](docs/TUTORIAL.md#4-safetensors) |
| PyTorch | `python -m pip install ".[torch]"` | [State dict and tied weights](docs/TUTORIAL.md#5-pytorch) |
| JAX | `python -m pip install ".[jax]"` | [Flat named arrays](docs/TUTORIAL.md#6-jax) |
| ONNX | `python -m pip install ".[onnx]"` | [Embedded initializers](docs/TUTORIAL.md#7-onnx) |

## How it works

1. **Classify tensors.** Keep small arrays and integer state in their original types. Assign the others a default role or provide an explicit mapping.
2. **Plan.** The standard path upgrades complete groups of 1,024 positions in a fixed order. The reader reconstructs these choices from a step number. Each upgrade costs 262 or 512 bytes. QM41 also supports a 144-byte level for designated tables.
3. **Encode.** Transform signed blocks, select modular short-vector indices or closed long-vector paths, then store indices and a shared FP16 gain. The decoder needs only the file and the codec.
4. **Check.** Inspect exact component costs, verify a trusted digest and decode the archive. A fixed byte cap controls storage. Quality and inference memory depend on the model, runtime and chosen budget.

The [standalone Allocation V2 solver](docs/ALLOCATION.md) accepts a table of integer utilities. It is a separate API. The default archive planner uses the deterministic prefix path.

## Reproduce and contribute

```sh
python -m unittest discover -s tests -v
```

The offline suite checks reference codewords, budgets, malformed files, partial reads and small integer allocations. Framework tests run when the extras are installed. See [verification and build instructions](docs/VERIFY.md) for the optional native backend.

If you try FQ on another architecture, [open an issue](https://github.com/ShokouP/FugueQuant/issues/new) with the tensor shapes, command, environment and a small synthetic reproduction. Keep private weights and access keys out of issue reports.

## History and license

FugueQuant continues **ATG-Compression**. The [v0.1 example](legacy/atg-v0.1/README.md), [original release](https://github.com/ShokouP/FugueQuant/releases/tag/v0.1) and [public technical report](https://doi.org/10.5281/zenodo.25708317) remain available. The old example has its own format. For this software, see [CITATION.cff](CITATION.cff).

[Apache-2.0](LICENSE) covers this software and original examples. Separately distributed weights, datasets, publications and third-party dependencies have their own terms.
