# Packet projections in PyTorch, vLLM and SGLang

Start with [the offline operator](../examples/packed_linear.py). Its synthetic weights
exercise all four coding dimensions, a mixed-tier row and two inputs that land near
the fixed-point sign boundary. The data and CPU reference need no external weights.

```sh
python -m pip install ".[torch]"
python examples/packed_linear.py
python examples/packed_linear.py --library /absolute/path/to/trusted/packet-abi-1.so
python examples/packed_linear.py --device cuda
```

Choose one of the three example commands. The CUDA case additionally needs
a compatible PyTorch build, GPU and Triton with `tl.gather`. For the CPU
interpreter set `TRITON_INTERPRET=1` **before** starting Python, then use
`--device interpreter`. [Build the optional packet library](SDK-ABI.md) locally.
The Python wheel contains the operator code. It bundles no compiled CUDA,
llama.cpp, vLLM, SGLang or ABI binaries.

## Use a single matrix

```python
import torch
from fuguequant.runtime import PackedLinear

layer = PackedLinear.from_archive("weights.fq", "block.weight", device="cpu")
x = torch.randn(4, layer.in_features)
with torch.inference_mode():
    y = layer(x)
print(y.shape, layer.packed_bytes)
```

An ordered list of names concatenates output rows for Q/K/V or gate/up.
The source must contain coded 2-D FP16, BF16 or FP32 matrices with equal
input widths. The layer validates packets before binding and owns its data.
The owner may close the reader. A local path also accepts `expected_sha256=`.
Select `kernel="auto"`, `"cpu"` or `"triton"`. CPU uses one packet of decoded
weight scratch in the inner loop. The optional `library=` selects ABI 1.
With `device="cuda"`, the Triton kernel reads packet bytes, reconstructs
32-value Walsh groups, and accumulates inner products within a kernel.
It launches ordered grids over spans and batches. The input may have
leading batch dimensions. Bias must have the input dtype and device.

`packed_bytes` counts the packet buffer and sparse sign corrections. Near a
half-turn, rounding the 16 fixed-point digits can flip the sign. Binding
checks the exact integer remainder and records affected positions, including
the padded tail of the last 32-value group. The next matrix starts in a
distinct correction range. The count excludes shared lookup tables, code,
allocator overhead, activation conversion and output buffers. These frozen
buffers are nonpersistent. Keep the source archive and rebind on restart.

The inner product uses the **FP32 decoded coefficients**. CPU accumulates
in FP64 and rounds to FP32. Triton accumulates in FP32. Both return the
activation dtype after bias. An engine that rounds each weight to BF16/FP16
before multiplying can differ. The operator has no training backward.

## Load a local checkpoint

```python
from fuguequant.engines import iter_weights

for name, tensor in iter_weights("weights.fq", cast="bfloat16"):
    print(name, tuple(tensor.shape), tensor.dtype)
```

This emits one physical CPU tensor at a time. Optional `aliases` maps an
additional key to a stored key. Integer buffers retain their dtype. The user
supplies a trusted local configuration, tokenizer and **explicit** mapping.
FQ never reads plugin options from a model repository.

### vLLM

The adapter targets [the vLLM loader
registry](https://docs.vllm.ai/en/latest/api/vllm/model_executor/model_loader/)
and [quantization registry](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/quantization/).
Install the SDK into the engine environment. Enable the general plugin in the
parent and all workers before importing vLLM. If you restrict the plugin
allowlist, include `fuguequant`. This opt-in also works for the dense path.

```python
import os
os.environ["FQ_ENABLE_VLLM"] = "1"

from fuguequant.vllm import register
register()  # idempotent in this process
from vllm import LLM

options = {"path": "/data/model.fq", "cast": "bfloat16"}
engine = LLM(model="/data/local-model-config", load_format="fuguequant",
             model_loader_extra_config=options, tokenizer="/data/local-tokenizer",
             trust_remote_code=False, tensor_parallel_size=1, enforce_eager=True)
```

To use packets after staging, add the explicit `linears` map below **before**
creating the engine, and pass `quantization="fuguequant"` to `LLM`. Leave
quantization unset when no map is given. Check the actual Python submodule
names and stored matrix names. These names illustrate one particular layout.

```python
options["linears"] = {
    "model.layers.0.self_attn.qkv_proj": [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    ],
    "model.layers.0.mlp.down_proj": "model.layers.0.mlp.down_proj.weight",
}
options["kernel"] = "triton"
```

For a local file add `options["sha256"]` from a trusted receipt to verify it
before decoding. The registration code checks the pinned version's registry
tables for name collisions. Recheck those internals when upgrading the engine.

### SGLang

The [pinned Python loader
factory](https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/model_loader/loader.py)
accepts a loader class in the load configuration. Use the initialized
worker's matching model and device configs.

```python
from fuguequant.sglang import make_load_config
from sglang.srt.model_loader.loader import get_model_loader

load_config = make_load_config(**options)
loader = get_model_loader(load_config)
model = loader.load_model(model_config=model_config, device_config=device_config)
print(loader.fq_bound)
```

Use the same options with or without `linears`. Leave SGLang's native
quantization setting unset. This is a Python extension, with no patches to
the CLI or built-in list of format names.

## Boundaries and checks

* Dense staging delegates architecture mapping to the framework. In packet
  mode, the loader compares every selected staged matrix to the mapped FQ
  rows, including casts. It rejects incompatible layouts and shared weight
  storage before replacing any projection. Keep these layers local, eager,
  TP=PP=1. Only use standard linear projections called through their method.
  Exclude tied weights, padded/permuted rows, fused experts, LoRA, graph capture,
  offload, live weight reloads and other quantizers. Avoid model code that reads
  the targeted dense `weight` after binding.
* Binding currently requires room for the initial dense model and transient
  packet storage. It removes dense parameters for selected layers only.
  It does not guarantee a lower peak allocation or a faster server.
* [Pinned method replay](../integrations/engine-check/README.md) gives the exact
  upstream revisions, checks and test doubles. The end-to-end engine examples
  are integration recipes. The tests did not start a vLLM or SGLang server.

中文摘要。普通加载逐个解码张量。需要保留压缩权重时，先让框架按架构装载，
再对选定的线性层逐块核对行序和数值，核对通过后才换成读包乘法。
这个过程依然需要初始的浮点模型空间。实卡小矩阵验证、框架函数复放和整机
服务分别验收，前两项不能代替第三项。
