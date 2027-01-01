# FugueQuant（赋格量化）

[English](README.md) · [下载 v0.4.0](https://github.com/ShokouP/FugueQuant/releases/tag/v0.4.0) · [第一次运行](#第一次运行) · [中文流程教程](docs/TUTORIAL.zh-CN.md) · [格式规范](docs/FORMAT.md) · [Qwen4 大模型操作](docs/QWEN4.zh-CN.md)

**按预算写文件，按位置读数据，再核对关心的量。** v0.4.0 增加科学查询和 CPU 批处理。原有权重编码器、字节规划和文件格式保持不变。新接口请从 [v0.4.0 标签](https://github.com/ShokouP/FugueQuant/tree/v0.4.0) 获取。默认分支保留原有版本。

| 操作 | 安装后运行的离线示例 | 说明 |
|---|---|---|
| 计算孔径净通量、谱线红移、梯度与矩阵乘积 | `python examples/observables.py` | [科学查询指南](docs/QUERIES.zh-CN.md) |
| 查看预算账和下一次升档的位置 | `python examples/sdk_offline.py` | [SDK 中文指南](docs/SDK.zh-CN.md) |
| 在压缩权重上做矩阵向量乘法、保护异常值、逐层读残差 | `python examples/advanced.py` | [进阶教程](docs/ADVANCED.zh-CN.md) |
| 调整指定包的增益、给合法邻码打分、按约束回退 | `python examples/refine_archive.py` | [同长修订指南](docs/REFINE.zh-CN.md) |
| 保存网格、坐标和单位，在同一上限下比较两种表示 | `python examples/science_grid.py` | [科学字段](docs/SCIENCE-PROFILES.md) |
| 在读回数据上保护指定观测量，同时约束全场误差 | `python examples/science_refit.py` | [物理量与读回](docs/OBSERVABLES.md) |

以上示例使用自制输入，只需 CPU 和 NumPy。默认权重编码免校准。编辑现有文件时，如果用户提供目标观测量参与选择，这一步属于**离线定向校准**。保住总量仍可能出现负值，单一指标改善也可能伴随其他物理量退化。请独立核对应用要求的每个量。

[Hub](docs/SDK-HUB.md) · [Safetensors](docs/SDK-SAFETENSORS.md) · [Transformers](docs/SDK-TRANSFORMERS.md) · [lm-eval](docs/SDK-LM-EVAL.md) · [S3](docs/SDK-S3.md) · [ONNX](docs/SDK-ONNX.md) · [C/C++](docs/SDK-ABI.md) · [科学数组](docs/SDK-SCIENCE.md) · [GGUF](docs/SDK-GGUF.md) · [llama.cpp 扩展](integrations/llama-smoke/README.md) · [Triton 与推理框架](docs/SDK-ENGINES.md) · [验收与限制](docs/SDK-INTEGRATIONS.md)

[![FugueQuant · Qwen4-35B-A3B · 12.70 GB 文字侧权重](docs/assets/qwen4-12-70.webp)](https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4)

<p align="center"><strong><a href="https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4">浏览器里看 1,024 个权重</a> &nbsp; · &nbsp; <a href="https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant/resolve/ba99582d20da530502116fa275285b6fdfcdcc92/qwen4-35b-a3b-12.70GB.fq?download=true">下载 12.70 GB 权重</a> &nbsp; · &nbsp; <a href="docs/QWEN4.zh-CN.md">按需读取张量</a></strong></p>

**先看一个专家的前两行。** 打开[双语体验页](https://huggingface.co/spaces/Shokou1/FugueQuant-Qwen4)，点选热力图，就能查看 Qwen4 的 1,024 个权重、对应编号和共享增益。想自己复现，可以运行 [Colab 笔记本](https://colab.research.google.com/github/ShokouP/FugueQuant/blob/v0.4.0/examples/qwen4_preview.ipynb)或 [Python 脚本](examples/qwen4_preview.py)。两者都只请求 258 字节的模型数据，无需显卡。

**给定字节上限，直接压缩模型权重。** FugueQuant（FQ）先核算文件目录、原样保存的张量、编号、共享增益和末尾不完整的包，再决定每组精度。编码过程不需要校准样本、原模型前向传播或训练。

基础实现只需要 CPU 和 NumPy。PyTorch、JAX 和 ONNX 可以使用同一套编码。Qwen4-35B-A3B 另有分块处理工具。

## 第一次运行

安装 Python 3.10 或更新版本，执行下面的命令。也可以从 [发布页](https://github.com/ShokouP/FugueQuant/releases/tag/v0.4.0) 下载 wheel 安装。

```sh
git clone --branch v0.4.0 --depth 1 https://github.com/ShokouP/FugueQuant.git
cd FugueQuant
python -m pip install .
python -m fuguequant demo work
python -m fuguequant pack work/weights.npz work/small.fq --bytes 10000
python -m fuguequant verify work/small.fq
python -m fuguequant unpack work/small.fq work/small.npz
```

示例在本地生成输入。给出 10,000 字节上限后，文件长 **9,786 字节**，还剩 214 字节。再升一级需要 10,298 字节，因此停在当前档。换一个上限即可观察文件长度如何变化。

```python
from fuguequant import Reader

with Reader("work/small.fq") as f:
    print(f.layout.by["layer.out.weight"])       # 原始类型、形状、默认档位
    print(f.read("layer.out.weight", 1018, 16))  # 跨边界取 16 个数
```

## 直接试用公开模型

下列命令各自只下载一个 FQ 文件。程序校验完整 SHA-256，再用本地自制样例做一次 NumPy 推理。不会下载评测集，也不会执行远程模型代码。

```sh
python -m fuguequant.play cnn cnn.fq --download
python -m fuguequant.play mlp mlp.fq --download
python -m fuguequant.play gcn gcn.fq --download
```

| Hugging Face 模型 | 权重文件 | 适用场景 |
|---|---:|---|
| [MNIST CNN](https://huggingface.co/Shokou1/FugueQuant-MNIST-CNN) | 613,987 B | 两层卷积和全连接分类头 |
| [MNIST MLP](https://huggingface.co/Shokou1/FugueQuant-MNIST-MLP) | 141,401 B | 全连接分类器 |
| [Cora GCN](https://huggingface.co/Shokou1/FugueQuant-GCN-Cora) | 51,115 B | 在自制三节点图上做图卷积 |
| [Qwen4-35B-A3B](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant) | 12.70 / 23.81 / 31.72 GB | 文字主干、路由专家、词组表和 MTP。下载前请读[空间与还原说明](docs/QWEN4.zh-CN.md) |
| [IndexTTS 2.5](https://huggingface.co/Shokou1/IndexTTS-2.5-FugueQuant) | 552.40 MB | [四个语音组件](docs/INDEXTTS.md#中文说明)，声码器另有许可，下载前需同意条款 |
| [Mistral 5 Nano Preview](https://huggingface.co/Shokou1/Mistral-5-Nano-Preview-FugueQuant) | 27.81 GB | 文字、视觉和 MTP，支持[逻辑张量提取](docs/NANO.md#中文说明) |

[浏览 Hugging Face 合集](https://huggingface.co/collections/Shokou1/fuguequant-qwen4-35b-a3b-in-1270-gb-6b34c06bfe084ddc03f72cd3)。各档文件、上游权重和适用许可见对应的模型页。

## 压自己的模型

```python
import numpy as np
import fuguequant as fq

weights = {"proj.weight": np.eye(128, dtype=np.float32)}
layout = fq.plan(weights)
print(layout.lo, layout.hi)
receipt = fq.pack(weights, "projection.fq", cap=10_000)
restored = fq.unpack("projection.fq", expected_sha256=receipt["sha256"])
print(receipt["bytes"], restored["proj.weight"].shape)
```

| 输入 | 在源码目录安装 | 用法 |
|---|---|---|
| NumPy、NPZ | `python -m pip install .` | 选预算、压缩、局部读回 |
| 单份 safetensors | `python -m pip install ".[safetensors]"` | 文件往返 |
| PyTorch | `python -m pip install ".[torch]"` | 加载参数字典、处理共享权重 |
| JAX | `python -m pip install ".[jax]"` | 扁平键名与数组映射 |
| ONNX | `python -m pip install ".[onnx]"` | 替换图中内嵌的浮点初始值 |

可直接跟着[中文教程](docs/TUTORIAL.zh-CN.md)复造模型、检查预算和运行推理。

## 编码与验证

- 标准路径按每 1,024 个位置分组，逐级从 258 B 升至 520 B、1,032 B。QM41 还为指定的表提供 144 B 档。读码器用目录和步号恢复每组的精度和位置。
- 短向量用模编号，长向量沿闭合路径取值。共享 FP16 增益和编号一同写入。文件上限只约束持久化体积，实际推理显存和质量取决于模型、精度和运行方式。
- [Allocation V2 通用整数求解器](docs/ALLOCATION.md)接受外部给定的整数收益表，单独调用。普通 `pack` 仍使用确定性的升档路径。

```sh
python -m unittest discover -s tests -v
```

测试覆盖码字、预算、边界读取、异常文件和小规模穷举对照。框架测试需安装相应依赖。可选的 CPU 原生加速版见[编译核验指南](docs/VERIFY.md)。

遇到新的模型结构，欢迎[提交可复现问题](https://github.com/ShokouP/FugueQuant/issues/new)。请提供输入形状、最小自制样例、命令和环境版本。不要上传私有权重或访问凭证。

## 沿革与许可

本仓库由 ATG-Compression 更名而来。保留 [v0.1 示例](legacy/atg-v0.1/README.md)、[历史版本](https://github.com/ShokouP/FugueQuant/releases/tag/v0.1)及[原技术报告](https://doi.org/10.5281/zenodo.25708317)。旧示例使用独立格式。软件引用见 [CITATION.cff](CITATION.cff)。

本仓库软件与自制示例采用 [Apache-2.0](LICENSE)。模型、数据、出版物和第三方依赖按各自许可使用。
