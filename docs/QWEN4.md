# Qwen4-35B-A3B · streaming a FugueQuant archive

[中文指南](QWEN4.zh-CN.md) · [HF weights](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant) · [CPU build](VERIFY.md) · [Back to FQ](../README.md)

## Choose one file

All three alternatives cover the same text-side weights. Download only the file you want. The size is the stored weight file in decimal GB. The links on the model card indicate which uploads are available.

| Archive | Exact bytes | SHA-256 |
|---|---:|---|
| `qwen4-35b-a3b-12.70GB.fq` | 12,702,368,916 | `bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83` |
| `qwen4-35b-a3b-23.81GB.fq` | 23,810,898,580 | `75be59f3cafb5f733d754f5d0856da70995ec976f8324d6de49e31fe510faeab` |
| `qwen4-35b-a3b-31.72GB.fq` | 31,718,368,644 | `3c1a5e042ef942a982d5b91b15774bfd4aa5c29d04012ae0e803466640073378` |

The codec reads QM41 files. They are not GGUF or directly loadable Transformers checkpoints. Full text restoration writes **112,753,381,400 bytes of tensor data**, plus safetensors headers and an index. Leave at least 114 GB free **in addition to** the archive. Adding visual weights requires more disk. Inference memory is a separate constraint.

## Download and read a single tensor

Install the package from the [tagged checkout](../README.md#try-it). Use the HF CLI only if the archive is not already present. For a different archive replace the filename and digest together.

```sh
python -m pip install huggingface_hub
hf download Shokou1/Qwen4-35B-A3B-FugueQuant qwen4-35b-a3b-12.70GB.fq --local-dir .
python -m fuguequant.qwen4 restore qwen4-35b-a3b-12.70GB.fq sample --key model.language_model.layers.0.linear_attn.in_proj_a.weight --sha256 bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83
```

The SHA-256 check reads the local file once. Only the requested tensor is reconstructed. Repeat `--key` for multiple keys. To inspect the directory or read a slice of a trusted local file, use the following.

```python
from fuguequant import Reader

with Reader("qwen4-35b-a3b-12.70GB.fq") as f:
    print(f.layout.receipt(step=f.step)["split"])
    key = "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    print(f.layout.by[key], f.read(key, 0, 16))
```

## Restore all text weights

For a large decode we recommend the optional [locally compiled CPU backend](VERIFY.md#optional-cpu-acceleration). Append `--library ./libfq.so` or `--library fq_cpu.dll` to `restore`, `verify` or `pack`. The portable path works without compilation but can take much longer. Use a fresh directory for each output.

```sh
python -m fuguequant.qwen4 restore qwen4-35b-a3b-12.70GB.fq text-weights --sha256 bb4c89c0641b8bf152d6bbb7237c2bd93c6a8523f3c860ce3079847eb364cf83
```

To check all packets without writing a full reconstruction, use `python -m fuguequant.qwen4 verify qwen4-35b-a3b-12.70GB.fq`. Do not use the in-memory generic `unpack` command for a model of this size.

The file stores 1,133 named tensors. These include the language backbone, routed experts, phrase tables and multi-token prediction weights. There are 56,376,626,816 logical BF16 positions and 35 integer elements kept in int64. The model name refers to backbone scale. Count the phrase tables and MTP when budgeting storage. The last phrase table contains 1,249,530 rows of width 128. The exporter writes 498 unused rows of zeros at its end to recover the original shape. Lossy decoding does not restore the original floating-point values exactly.

The exported directory contains a standard sharded safetensors index and weight shards. To use a runtime that expects the full multimodal checkpoint, restore to a fresh destination with `--vision-from ORIGINAL`. This appends the 333 visual tensors from your own verified source. Supply the matching upstream configuration, tokenizer, processing files and compatible runtime separately. The tool does not load network code or download assets. Check all expected keys and dtypes before attempting inference.

## Encode from the original weights

The [source revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) is pinned in [the manifest](../fuguequant/qwen4_sources.json). Give `ORIGINAL` as the local directory with `model.safetensors.index.json` and all 33 upstream shards. Planning uses their headers. Packing also verifies the hashes and encodes the original text tensors in chunks.

```sh
python -m fuguequant.qwen4 plan ORIGINAL --bytes 12702368916
python -m fuguequant.qwen4 pack ORIGINAL rebuilt.fq --bytes 12702368916
```

Choose a cap in bytes. A different cap selects the last feasible step of the same [layout path](FORMAT.md). Use a separate destination and compare its receipt with your plan. The release checks cover the archive bytes, decoder, selected source packets and selected tensor exports. A full run of every model in every runtime is outside those checks.

The converted weights follow the [upstream license](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE). No upstream checkpoint is included in the software package.
