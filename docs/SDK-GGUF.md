# Ordinary floating GGUF · 常规浮点 GGUF

Keep a trusted local GGUF template for both compression and restore.
FQ stores the named weights. The template supplies the model architecture,
tokenizer, tensor layout and other metadata needed by a GGUF loader.
The compressed byte budget covers the FQ archive alone. Restoring allocates
a separate full-size floating file. Keep the template's own digest.

压缩与恢复使用同一份可信的本地 GGUF 模板。FQ 保存张量，模型配置、分词器和
张量布局由模板提供。字节预算只约束 FQ 文件。恢复普通 GGUF 时还要留出一份
完整浮点文件的空间。请独立保存模板摘要，避免混用同形状的其他模型。

```python
import fuguequant as fq

plan = fq.plan("template.gguf")
print(plan.source_bytes, plan.actual_bytes)
receipt = fq.compress("template.gguf", "weights.fq",
                      expected_header_sha256=plan.receipt()["header_sha256"])

restored = fq.decompress("weights.fq", "restored.gguf", template="template.gguf",
                         expected_sha256=receipt["sha256"])
print(restored["bytes"], restored["sha256"])
```

```shell
fq plan template.gguf
fq compress template.gguf -o weights.fq
fq decompress weights.fq -o restored.gguf --template template.gguf
```

The Python and CLI examples are alternatives. The plan's `source_bytes`
counts tensor values only. The restored file also includes the header,
metadata and padding. Use the default floating export for conventional
loaders. The separate `--private-gguf` option requires a compatible extension.

## Matching and output

- `fq.plan` and `fq.compress` also accept an open `fuguequant.gguf.GgufSource`.
  The equivalent direct call for output is
  `fuguequant.gguf.export(source, template, output, *, names=None, expected_sha256=None)`.
  The exporter accepts a path, archive bytes, a supported remote FQ source
  or an open FQ reader. An already open reader remains the caller's
  responsibility. A full digest check reads the full archive.
- `names={"source.proj": "blk.0.attn_output.weight"}` maps FQ names to
  template names. Omitted entries keep their names. All tensors must
  match one-to-one in name, shape and native dtype. The exporter does
  no model-specific conversion, permutation, transpose, casting or tying.
  A name map is appropriate only when the two layouts already agree.
- The output preserves every encoded metadata value, including token
  byte strings, and the order, offsets, types and dimensions of tensors.
  It writes decoded native values and zeroes tensor padding. Coded tensors
  can change numerically. Raw tensors retain their original bits. The receipt
  counts the padded header, tensor payload and inter-tensor / final padding.
- The destination must be a new `.gguf` path in an existing directory.
  A sibling temporary file is published only after a successful write.
  Publication refuses to replace an existing path. On POSIX the directory
  must support hard links. Keep inputs stable until the call returns.

可传 FQ 路径、字节或已开的读取器。`names` 从 FQ 名称映至模板名称，未列的沿用
原名。必须全量一一对应，形状与类型一致。只在两边权重本已采用相同排列时改名。
不会自动转置、变换注意力排布或填补缺失权重。输出保留模板元数据和张量目录。
编码张量写入解码值，原样张量逐位保留。写入成功后才发布到新路径。

## Supported scope

Use one little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
file with `general.architecture`, dense F32, F16, BF16 or F64 tensors of
rank 1–4, and a header up to 64 MiB. Shapes in Python use NumPy C order.
For example, a tensor described by GGUF dimensions `[256, 1024]` appears
as `(1024, 256)`. BF16 slices contain little-endian uint16 bit patterns.
The local reader checks file identity, extents and the compact aligned
layout used by [ggml](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp).
It accepts power-of-two alignment from 8 to 65,536 bytes, zero header
padding and full final padding. Tensor names must fit in 63 UTF-8 bytes.

Split files, nested metadata arrays, integer and block-quantized tensor
payloads, and custom native codec types are outside this importer.
If present, `general.file_type` must indicate all F32, mostly F16 or
mostly BF16, with the corresponding tensor type present. Structural
checks cannot prove the intended vocabulary, architecture semantics or
support in a particular inference build.

仅支持上述单文件、小端、紧凑对齐的浮点布局。Python 按 C 顺序给出形状，BF16
使用 uint16 位型。分片、块量化和扩展私有类型不在该入口范围内。格式检查
无法代替具体推理引擎对模型结构和词表的验证。

## Synthetic example

The core adapter uses NumPy and the standard library. Install the optional
`gguf` package for this reproducible example and independent reader test.
From the repository root, choose a fresh output directory.

```shell
python -m examples.gguf_tiny tiny-demo
python -B -m unittest -v tests.test_sdk_gguf
```

The example writes `template.gguf`, `weights.fq` and `restored.gguf`.
It creates a one-block Llama with 256 hidden features, four attention
heads, a 1,024-wide FFN and 288 synthetic tokens with byte fallback.
The three F32 norm vectors stay raw. The F16 K/V matrices use d16, the
FFN down projection uses d64, and the remaining matrices use d32. All
rows contain whole packets. These random weights are for loader and
serialization tests only.

示例从零生成一层合成 Llama，含完整字节回退词表。三项归一化向量原样保存。
代码不下载模型，也不执行训练。随机权重只供加载和文件往返测试。

## Private GGML extension · 专用计算格式

Use this path only with [the pinned CPU backend](../integrations/llama.cpp/README.md).
It reserves four private type numbers, 144 through 147. Stock readers
may reject them or interpret them differently. Ordinary GGUF export remains
the default. Never distribute these two file types under ambiguous names.

```sh
fq decompress weights.fq --template template.gguf --private-gguf -o private.gguf
```

For the Python equivalent, call
`fq.decompress("weights.fq", "private.gguf", template="template.gguf", private_gguf=True)`.
Each coded tensor must have one tier and whole packets on each row.
By default a mixed-tier, vector or unaligned coded tensor fails the conversion.
In Python, `fallback="float"` expands only those exceptions and records their
names in `float_fallbacks`. Raw tensors keep their original dtype. At least one
private tensor is required. Check the receipt for `native_tiers`, `native_bytes`,
`payload_bytes`, `header_bytes`, `padding_bytes` and `bytes`.
The new header and alignment change the file size. The original FQ cap
applies to the FQ file only. The [full CPU decode test](../integrations/llama-smoke/README.md)
compares all logits of a small synthetic model against an FP16 restoration.

专用类型要使用对应补丁。转换前检查每一行是否由完整的同档数据包组成。
默认遇到混档或无法对齐的行会停止。若明确要求将不合格的矩阵恢复为浮点，
请逐项检查回执里的回退名单，并重新核算文件总长。
