# From original weights to a running model

[中文流程教程](TUTORIAL.zh-CN.md) · [Project home](../README.md) · [Large-checkpoint guide](QWEN4.md)

## 1. Install and make a toy checkpoint

Use a fresh checkout with Python 3.10+. Commands below run from its root. If Python is named `python3` on your machine, use that name throughout.

```sh
git clone --branch v0.3.0 --depth 1 https://github.com/ShokouP/FugueQuant.git
cd FugueQuant
python -m pip install .
python -m fuguequant --version
python -m fuguequant demo work
```

The demo creates a new `work` directory with original arrays in `weights.npz`, encoded weights in `weights.fq` and reconstructed arrays in `restored.npz`. Choose a new output name when repeating a command. The default build requires only NumPy. A [release wheel](https://github.com/ShokouP/FugueQuant/releases/tag/v0.3.0) is another way to install it.

## 2. Choose a budget

```sh
python -m fuguequant plan work/weights.npz
python -m fuguequant plan work/weights.npz --bytes 10000
python -m fuguequant pack work/weights.npz work/small.fq --bytes 10000
python -m fuguequant inspect work/small.fq --list
python -m fuguequant verify work/small.fq
python -m fuguequant unpack work/small.fq work/small.npz
```

The toy fixture has a minimum of 7,202 B, a default of 13,442 B and a maximum of 19,586 B. At 10,000 B the planner picks step 7. The 2,682 B header, 392 B of raw values, 6,656 B of indices and 56 B of gains add up to **9,786 B**. The next step costs 512 B. Caps below the minimum fail instead of silently overrunning.

- `--bytes` sets a hard whole-file cap in integer bytes. GB here is decimal. For a GiB multiply by 1,073,741,824.
- `--bpw 4.5` instead sets `floor(4.5 × positions / 8)` bytes, including raw positions. The receipt's `bpw` uses the size actually written.
- `--fields` optionally constrains the number of stored fields. See [the ledger](FORMAT.md). When both limits are absent you get the role-based anchor.
- Use `--roles roles.json` with a JSON object such as `{"layer.out.weight": 16, "layer.k_proj.weight": 0}`. Zero means preserve exactly. A nonzero role sets a default precision and promotion order. A byte cap can select different precisions within that tensor.
- A header check cannot detect all changes to valid codewords. Save the SHA-256 returned at write time separately, then pass it to `verify --sha256 HEX` or `Reader(..., expected_sha256=...)` from a trusted source.

The cost covers the FQ file. Tokenizers, a separate network graph and runtime memory have their own costs. Only select trusted, appropriately sized inputs. Loading an NPZ or a full state dict can materialize the entire checkpoint. The Qwen4 utility streams the data.

## 3. Rebuild a published model

Download and verify a small upstream file and encode it locally. The tool compares the resulting bytes to a pinned digest before saving. Then fetch the published FQ checkpoint separately.

```sh
python -m pip install ".[safetensors]"
python -m fuguequant.play cnn work/rebuilt.fq --rebuild work/upstream.safetensors --download
python -m fuguequant.play cnn work/published.fq --download
python -c "from pathlib import Path; assert Path('work/rebuilt.fq').read_bytes() == Path('work/published.fq').read_bytes()"
```

The same interface supports `mlp` with an upstream `.safetensors` file and `gcn` with an upstream `.npz` file. The [exact source URLs and SHA-256s](../fuguequant/play.py) are pinned in the package. Omit `--download` for offline use with existing files. Rebuilding takes a new destination. Keep the upstream suffix.

**Use the weights yourself.** This creates a small input locally. For an actual digit use one or more 28 × 28 grayscale images with bright strokes on a dark background. The helper expects raw pixel values from 0 to 255.

```python
import numpy as np
from fuguequant import unpack
from fuguequant.play import MODELS, digit_logits

weights = unpack("work/published.fq", expected_sha256=MODELS["cnn"].digest)
image = np.zeros((1, 28, 28), dtype=np.uint8)
image[0, 4:24, 13:16] = 255
print(digit_logits("cnn", weights, image).argmax(axis=1))
```

The built-in examples exercise file integrity and inference on synthetic inputs. Their class IDs are not accuracy estimates. For GCN, `graph_logits` accepts a dense binary feature matrix of width 1,433 and a symmetric adjacency matrix with no self-loops. It adds the identity and applies symmetric degree normalization. No graph dataset is shipped.

## 4. Safetensors

With the extra installed above, use a local file named `original.safetensors`. For example, after step 3 use the following commands.

```sh
python -m fuguequant plan work/upstream.safetensors
python -m fuguequant pack work/upstream.safetensors work/own.fq --bytes 700000
python -m fuguequant unpack work/own.fq work/restored.safetensors
```

Keys, shapes and original dtypes are restored. Non-tensor metadata and aliases are outside this representation. Safetensors and ONNX output restore the original dtypes. By default NPZ exports coded values and raw BF16 in FP32. For native dtypes use `--native` with NPZ. Raw BF16 in a NumPy mapping is represented by `uint16` **bit patterns**. Cast ordinary unsigned integer counts to a supported wider integer type before packing.

## 5. PyTorch

Install `python -m pip install ".[torch]"`. Run this from a clean output directory.

```python
import torch
import fuguequant as fq
from fuguequant.adapters import from_torch, to_torch

torch.manual_seed(42)
model = torch.nn.Linear(128, 128).cpu().eval()
weights = from_torch(model.state_dict())
plan = fq.plan(weights)
print("Minimum bytes", plan.lo[0])
receipt = fq.pack(weights, "linear.fq", cap=12_000)
new_model = torch.nn.Linear(128, 128).cpu().eval()
new_model.load_state_dict(to_torch("linear.fq", expected_sha256=receipt["sha256"]), strict=True)
with torch.inference_mode():
    print(new_model(torch.ones(1, 128)).shape)
```

For tied embeddings, select one physical tensor before encoding. Keep a separate mapping of the alias names, populate them with that tensor after decoding and call the model's own tie routine. `from_torch` conservatively rejects overlapping memory. Do not use `strict=False` to hide unexpected missing keys. Architecture, tokenizer and preprocessing stay with the caller.

## 6. JAX

Install `python -m pip install ".[jax]"`. Use a flat mapping. For Flax, flatten the tree with stable names and preserve the inverse mapping locally.

```python
import jax.numpy as jnp
import fuguequant as fq
from fuguequant.adapters import from_jax, to_jax

weights = {"encoder/kernel": jnp.eye(128, dtype=jnp.float32)}
blob = fq.dumps(from_jax(weights), cap=12_000)
restored = to_jax(blob)
print((jnp.ones((1, 128), dtype=jnp.float32) @ restored["encoder/kernel"]).shape)
```

If the model has 64-bit indices, enable JAX x64 before creating arrays. The adapter detects dtype narrowing on restore.

## 7. ONNX

Install `python -m pip install ".[onnx]"`. Use a trusted ONNX file with embedded dense initializers.

```sh
python -m fuguequant plan network.onnx
python -m fuguequant pack network.onnx network.fq
python -m fuguequant unpack network.fq restored.onnx --graph network.onnx
```

The archive holds top-level floating initializers. The supplied graph supplies operators, shapes and other constants. It must match exactly by name, shape and dtype. This adapter rejects external data and sparse initializers. Nested subgraphs and Constant nodes are not rewritten. For a complete, offline Gemm example with ONNX Runtime, run `python -m unittest tests.test_adapters.Adapters.test_onnx` from the checkout.

## 8. Decide whether to use the result

Run the original and reconstructed weights through the same graph, device, precision, preprocessing and evaluation inputs. Compare actual file bytes alongside task metrics. Quantization is lossy. If quality is insufficient, use a larger budget on development data or mark fragile tensors raw. Check peak memory separately when deploying. The decoder can read a slice without materializing all tensors.

```python
from fuguequant import Reader
with Reader("work/small.fq") as f:
    print(f.read("layer.out.weight", start=1018, count=16))
```

Common errors and CPU build checks are in [VERIFY.md](VERIFY.md).
