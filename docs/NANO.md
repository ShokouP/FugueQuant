# Mistral 5 Nano Preview · weight extraction

[HF files](https://huggingface.co/Shokou1/Mistral-5-Nano-Preview-FugueQuant) · [Upstream](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) · [中文说明](#中文说明)

This is an unofficial conversion of the **Preview** checkpoint. The file `mistral-5-nano-preview-27.81GB.fq` is 27,809,168,613 bytes. Its SHA-256 is `e90cad9386309d81c743b447532d816782012bebaf358935431b5ae8dbc655e6`. The [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md) applies to the weights. Check its separate commercial licensing conditions, including model-as-a-service use and revenue thresholds.

## Read a single range

Install [FugueQuant](../README.md#try-it) and use a local file. The following commands fetch only this archive and export one tensor. Skip the first two lines if it is already on disk.

```sh
python -m pip install huggingface_hub
hf download Shokou1/Mistral-5-Nano-Preview-FugueQuant mistral-5-nano-preview-27.81GB.fq --local-dir .
python -m fuguequant.nano mistral-5-nano-preview-27.81GB.fq sample --key layers.0.attention.decay.A_log
```

The export command checks the pinned digest locally. To address an expert without expanding the whole tensor, use `Reader` on the trusted file.

```python
from fuguequant import Reader

with Reader("mistral-5-nano-preview-27.81GB.fq") as f:
    name = "layers.5.experts.w1.weight"
    dtype, (experts, out_dim, in_dim), role = f.layout.by[name]
    print(dtype, experts, out_dim, in_dim)
    expert = 1
    print(f.read(name, expert * out_dim * in_dim, 16))
```

## Export logical tensors

```sh
python -m fuguequant.nano mistral-5-nano-preview-27.81GB.fq nano-tensors
```

Use a new destination with **at least 202 GB free** in addition to the archive. To speed up reconstruction append `--library` and the [trusted CPU library](VERIFY.md#optional-cpu-acceleration) you compiled locally.

The 1,415 logical tensors include text, vision and MTP. Expert matrices from the upstream MXFP4 checkpoint are grouped by numeric expert ID, with 512 experts per stack. Their scales were applied before conversion. The 58 stacks reconstruct as BF16, alongside other BF16 arrays and 29 raw FP32 router bias arrays. The exported sharded safetensors contain 200,324,739,518 bytes of tensor data. This layout differs from the upstream packed nibbles and scale tensors. A runtime must support these logical names, shapes and dtypes. Do not apply the original scales a second time.

This release provides weight access and conversion. It does not supply a generation engine, tokenizer, multimodal preprocessing or a direct drop-in loader for the original MXFP4 checkpoint. The Nano profile is read-only in this release.

## 中文说明

本档由 Mistral 5 Nano Preview 官方检查点转换，含文字、视觉和 MTP。上游专家原本采用 MXFP4，转换前已应用对应尺度。58 个专家矩阵栈按每层 512 个专家编号排列，解码成 BF16。另有 29 个路由偏置数组保持 FP32。不要再乘一次源尺度。

建议先按上面的 `--key` 示例取小张量，或者通过 `Reader.read` 从某一专家读取局部区间。整包展开会写出约 200.32 GB 的逻辑张量，请在压缩包之外另留至少 202 GB。输出名称、布局和原始低比特分片不同，运行时需要适配。这里提供按需读取与导出工具，分词器、模型配置、预处理和推理后端另备。权重按 Mistral 原始许可使用，特别留意模型服务业务和营收门槛条款。
