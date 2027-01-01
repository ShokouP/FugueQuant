# 从原始权重到模型推理

[返回首页](../README.zh-CN.md) · [English](TUTORIAL.md) · [Qwen4 大模型分块处理](QWEN4.zh-CN.md)

## 1. 安装并跑通第一个模型

建议使用 Python 3.10 或更新版本。在一个新目录中运行下列命令。若本机命令名是 `python3`，将下文的 `python` 一并替换。

```sh
git clone --branch v0.4.0 --depth 1 https://github.com/ShokouP/FugueQuant.git
cd FugueQuant
python -m pip install .
python -m fuguequant --version
python -m fuguequant demo work
```

也可以在[发布页](https://github.com/ShokouP/FugueQuant/releases/tag/v0.4.0)下载 wheel。安装后，`demo` 会生成三个文件。

| 文件 | 内容 |
|---|---|
| `work/weights.npz` | 自制浮点矩阵、偏置与整数状态 |
| `work/weights.fq` | 默认精度的压缩文件 |
| `work/restored.npz` | 从压缩文件重新取出的数组 |

程序拒绝覆盖已有文件。重做时另选目录。完成安装后，离线示例不需联网。

## 2. 指定硬预算

```sh
python -m fuguequant plan work/weights.npz
python -m fuguequant plan work/weights.npz --bytes 10000
python -m fuguequant pack work/weights.npz work/small.fq --bytes 10000
python -m fuguequant inspect work/small.fq --list
python -m fuguequant verify work/small.fq
python -m fuguequant unpack work/small.fq work/small.npz
```

这个示例可选范围为 7,202 至 19,586 字节。默认成品 13,442 字节。设上限为 10,000 后，升档路径停在第 7 步，实际文件为 **9,786 字节**。

| 收费项 | 字节 |
|---|---:|
| 文件头和目录 | 2,682 |
| 原样保留的值 | 392 |
| 向量编号 | 6,656 |
| 共享增益 | 56 |

余量 214 字节。下一步增价 512 字节，达到 10,298 字节，超过上限。低于最低可行体积的请求会返回错误。

- `--bytes` 表示整个 FQ 文件的字节上限，必须为整数。1 GB 按十进制 1,000,000,000 字节计，1 GiB 为 1,073,741,824 字节。
- 也可用 `--bpw 4.5`，按 `floor(4.5 × 存储位置总数 / 8)` 换算为整字节，分母包括原样保留的位置。回执中的 `bpw` 由实际体积计算。
- `--fields` 还可以限制字段数量，定义见[格式说明](FORMAT.md)。没有给上限时，按默认档位编码。
- `--roles roles.json` 可以指定分配。例如 `{"layer.out.weight": 16, "layer.k_proj.weight": 0}`。0 表示原样保留。非零数字决定初始档位和升档顺序，指定预算后同一矩阵内可以有多个档位。
- 请另外保存写出时的 SHA-256。从可信来源获得此值后用 `verify --sha256 摘要` 比对。部分位翻转仍可能对应合法编号，仅检查结构不足以发现所有改动。

文件预算只计 FQ 成品。分词器、另存的计算图和运行内存需要单独核算。普通接口可能把输入或输出整个读进内存，超大模型请先看分块工具说明。

## 3. 从上游原件复造发布的模型

以 CNN 为例，第一条推理命令下载锁定版本的上游原件，校验长度和 SHA-256，在本机压成 FQ，验证与发布摘要一致。第二条从 HF 取现成文件。最后一条直接逐字节比较。

```sh
python -m pip install ".[safetensors]"
python -m fuguequant.play cnn work/rebuilt.fq --rebuild work/upstream.safetensors --download
python -m fuguequant.play cnn work/published.fq --download
python -c "from pathlib import Path; assert Path('work/rebuilt.fq').read_bytes() == Path('work/published.fq').read_bytes()"
```

如需换成 MLP 或 GCN，另选文件名。`mlp` 的上游原件用 `.safetensors`，`gcn` 的原件用 `.npz`。已有输入时去掉 `--download` 即可离线运行。[代码中的来源与哈希](../fuguequant/play.py)只涉及公开权重。

将下列代码保存为独立的 Python 文件，在同一工作目录运行。自己的图像应为黑底亮字，尺寸为 28 × 28，输入为 0 到 255 的灰度值。

```python
import numpy as np
from fuguequant import unpack
from fuguequant.play import MODELS, digit_logits

w = unpack("work/published.fq", expected_sha256=MODELS["cnn"].digest)
image = np.zeros((1, 28, 28), dtype=np.uint8)
image[0, 4:24, 13:16] = 255
print(digit_logits("cnn", w, image).argmax(axis=1))
```

示例输出用于确认推理链路，不能据此估计准确率。GCN 的 `graph_logits` 接受每节点 1,433 维特征和无自环的对称邻接矩阵，函数内部添加自环、做对称归一化。未打包数据集。

## 4. 单个 safetensors 文件

安装上述依赖后，直接把第 3 步的输入换成自己的单文件模型，先查看最低和最高体积，再选上限。

```sh
python -m fuguequant plan work/upstream.safetensors
python -m fuguequant pack work/upstream.safetensors work/own.fq --bytes 700000
python -m fuguequant unpack work/own.fq work/restored.safetensors
```

读回时恢复键名、形状和原始数据类型。原文件的附加文本元数据和权重绑定关系要另行保留。NPZ 默认把有损张量和原始 BF16 展开为 FP32，指定 `--native` 可保留原类型。在 NumPy 接口中 `uint16` 专用于 BF16 的**位表示**。真正的无符号 16 位计数必须先无损转换到更宽的整数。

## 5. PyTorch

在仓库目录安装 `python -m pip install ".[torch]"`，使用 CPU 参数字典。

```python
import torch
import fuguequant as fq
from fuguequant.adapters import from_torch, to_torch

torch.manual_seed(42)
model = torch.nn.Linear(128, 128).cpu().eval()
weights = from_torch(model.state_dict())
print(fq.plan(weights).lo)
receipt = fq.pack(weights, "linear.fq", cap=12_000)
restored = torch.nn.Linear(128, 128).cpu().eval()
restored.load_state_dict(to_torch("linear.fq", expected_sha256=receipt["sha256"]), strict=True)
with torch.inference_mode():
    print(restored(torch.ones(1, 128)).shape)
```

如果嵌入和输出层共享权重，编码前保留一份物理张量并单独保存别名映射。解码后把别名指向同一个张量，加载后再调用模型自身的权重绑定方法。接口会保守拒绝内存重叠的视图。不要用 `strict=False` 跳过缺失项。网络结构、分词器和预处理由调用方提供。

## 6. JAX

安装 `python -m pip install ".[jax]"`。使用扁平的键名映射。若来自 Flax，请先展平参数树，并保留恢复树结构的方法。

```python
import jax.numpy as jnp
import fuguequant as fq
from fuguequant.adapters import from_jax, to_jax

w = {"encoder/kernel": jnp.eye(128, dtype=jnp.float32)}
blob = fq.dumps(from_jax(w), cap=12_000)
back = to_jax(blob)
print((jnp.ones((1, 128), dtype=jnp.float32) @ back["encoder/kernel"]).shape)
```

如果包含 64 位整数，创建输入前先开启 JAX x64。回读接口会检查是否发生静默降精度。

## 7. ONNX

安装 `python -m pip install ".[onnx]"`。使用可信的、本身内嵌稠密权重的计算图。

```sh
python -m fuguequant plan network.onnx
python -m fuguequant pack network.onnx network.fq
python -m fuguequant unpack network.fq restored.onnx --graph network.onnx
```

FQ 档案保存顶层浮点初始值。输入图提供算子、形状、非浮点常量，恢复时名称、形状和数据类型必须匹配。外置权重和稀疏初始值会被拒绝，嵌套子图和 Constant 节点不改写。如果还没有 ONNX 模型，运行 `python -m unittest tests.test_adapters.Adapters.test_onnx` 即可自建一个 Gemm 图并用 ONNX Runtime 验证。

## 8. 回读和部署判断

```python
from fuguequant import Reader
with Reader("work/small.fq") as f:
    print(f.read("layer.out.weight", start=1018, count=16))
```

这是局部读取，只解码覆盖所选区间的包。实际部署前，请在相同网络、输入、精度和预处理下分别运行原模型与恢复模型，同时记录文件体积、质量和内存占用。FQ 属于有损压缩，若质量不够，可在开发数据上评估更高预算或将敏感张量保留原样。更多排查方法见[验证说明](VERIFY.md)。
