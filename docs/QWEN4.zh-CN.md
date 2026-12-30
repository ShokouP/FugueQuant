# Qwen4-35B-A3B 分块读写指南

[English](QWEN4.md) · [HF 权重](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant) · [中文入门](TUTORIAL.zh-CN.md) · [返回项目](../README.zh-CN.md)

## 选一档下载

三档都是独立文件，覆盖同一套文字侧权重，**只需下载一档**。下面按十进制 GB 标记，当前可下载的文件以 HF 模型卡为准。

| 文件 | 实际字节 | SHA-256 |
|---|---:|---|
| `qwen4-35b-a3b-12.70GB.fq` | 12,702,368,916 | `bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83` |
| `qwen4-35b-a3b-23.81GB.fq` | 23,810,898,580 | `75be59f3cafb5f733d754f5d0856da70995ec976f8324d6de49e31fe510faeab` |
| `qwen4-35b-a3b-31.72GB.fq` | 31,718,368,644 | `3c1a5e042ef942a982d5b91b15774bfd4aa5c29d04012ae0e803466640073378` |

这些是 FQ 的 QM41 权重包，不能直接交给 GGUF 工具或 `from_pretrained`。完整还原文字侧需要 112,753,381,400 B 张量数据，另有 safetensors 头和索引。**请在压缩文件之外再预留至少 114 GB**。视觉权重另计。文件大小也不能当作运行显存。

## 先取一个张量

先按[中文教程](TUTORIAL.zh-CN.md)安装 FugueQuant。已有本地文件时跳过下载。换档时请同时替换文件名与散列。

```sh
python -m pip install huggingface_hub
hf download Shokou1/Qwen4-35B-A3B-FugueQuant qwen4-35b-a3b-12.70GB.fq --local-dir .
python -m fuguequant.qwen4 restore qwen4-35b-a3b-12.70GB.fq sample --key model.language_model.layers.0.linear_attn.in_proj_a.weight --sha256 bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83
```

散列检查顺序读一次本地文件，解码只涉及选中的张量。可多次指定 `--key`。对已经核实的本地文件，也可直接查看账单、读取一小段。

```python
from fuguequant import Reader

with Reader("qwen4-35b-a3b-12.70GB.fq") as f:
    print(f.layout.receipt(step=f.step)["split"])
    key = "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    print(f.layout.by[key], f.read(key, 0, 16))
```

## 完整还原文字权重

```sh
python -m fuguequant.qwen4 restore qwen4-35b-a3b-12.70GB.fq text-weights --sha256 bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83
```

请使用新目录。只想完整读回检查而不写权重，可运行 `python -m fuguequant.qwen4 verify qwen4-35b-a3b-12.70GB.fq`。不要用通用 `unpack` 把整套大模型展开到内存。推荐按[编译说明](VERIFY.md)在本地构建 CPU 加速库，给 `restore`、`verify` 或 `pack` 加上 `--library fq_cpu.dll` 或 `--library ./libfq.so`。纯 NumPy 路径无需编译，处理整模的时间会更长。

压缩包有 1,133 个张量，覆盖语言主干、路由专家、词组表和 MTP。35B 是主干规模。计入词组表和 MTP 后有 56,376,626,816 个 BF16 逻辑位置，另有 35 个 int64 元素。最后一片词组表为 1,249,530 行、每行 128 列，导出时在末尾补回 498 行未使用的零值，以恢复原形状。量化后的浮点值与原值存在差异。

导出目录包含分片 safetensors 和索引。若运行时需要完整多模态结构，另选新目录还原，并加 `--vision-from ORIGINAL` 从本地原始权重带回 333 个视觉张量。配置、分词器、预处理文件及兼容推理程序均需从相同上游版本另备。运行前应检查必需键和 dtype。导出器不下载或执行上游代码。

## 从上游原件自行压缩

[固定源版本](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)及[分片指纹](../fuguequant/qwen4_sources.json)随包给出。把 `ORIGINAL` 换成已有的源目录，包含 `model.safetensors.index.json` 和 33 个原始分片。

```sh
python -m fuguequant.qwen4 plan ORIGINAL --bytes 12702368916
python -m fuguequant.qwen4 pack ORIGINAL rebuilt.fq --bytes 12702368916
```

`plan` 只读目录和分片头。`pack` 会核对原始分片指纹并分块压缩。更换字节上限时，程序沿[确定性升档路径](FORMAT.md)取能放下的最后一步。发布检查覆盖成品字节、解码、部分源编码包和部分张量的导出，未覆盖各类运行时的整模推理。模型沿用[上游许可](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE)。
