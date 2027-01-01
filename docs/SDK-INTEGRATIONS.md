# FugueQuant SDK 0.2 · 第三方接口与验收

[中文指南](SDK.zh-CN.md) · [首批字节核对](SDK-ACCEPTANCE.md) · [最小离线示例](../examples/sdk_offline.py)

The SDK branch adds I/O, measured byte budgets and optional inference paths.
The file-size guarantee applies to a planned FQ archive. It does not bound
an exported checkpoint, the transient working set, or runtime memory.

## What ran

| Interface | Reproducible check | Scope |
|---|---|---|
| [NumPy and PyTorch](SDK.zh-CN.md) | `examples/sdk_offline.py`, `tests/test_sdk_torch.py` | Arrays, state dictionaries, module loading, shared storage and raw values |
| [Planner](SDK-PLANNER.md) | `tests/test_sdk_planner.py` | Actual lengths, inverse thresholds, first/last groups, expert offsets |
| [Hub](SDK-HUB.md) and [Safetensors](SDK-SAFETENSORS.md) | [Initial receipt](SDK-ACCEPTANCE.md) and offline HTTP tests | Tiny BERT compressed and restored. Qwen3-0.6B used header-only planning |
| [Transformers](SDK-TRANSFORMERS.md) | Local GPT-2 fixtures with tied parameters, including BF16 | Full logits compared with the explicitly decoded model |
| [lm-eval](SDK-LM-EVAL.md) | Actual local harness, two toy documents | Integration and log-likelihood consistency only |
| HTTPS and [S3 Range](SDK-S3.md) | Loopback range responses and injected S3 client fixtures | Object identity, range lengths and targeted reads. No cloud bucket test |
| [ONNX](SDK-ONNX.md) | Initializer round-trip and ONNX Runtime CPU | Embedded and external data, a trusted graph template |
| [Science](SDK-SCIENCE.md) | HDF5, Zarr, FITS, xarray/NetCDF and synthetic real matrices | Single-array I/O. No electronic structure or physical-accuracy claim |
| [Packet ABI 1](SDK-ABI.md) | Four dimensions, C/C++ examples and Python checks | Local library, slice decoding and dot products |
| [GGUF](SDK-GGUF.md) | GGUF Python reader and stock llama.cpp b13876 | Standard floating GGUF, synthetic 1-layer model, 2 generated tokens |
| [Private GGML](../integrations/llama.cpp/README.md) | Patched CPU, d16/d32/d64/d128, GET_ROWS, MUL_MAT and MUL_MAT_ID | 9,600 coefficients and 36 dot products agree bit for bit with the specified reference |
| [Private llama.cpp](../integrations/llama-smoke/README.md) | FP16 restore and private packets, same four synthetic token IDs | 1,152 logits, max absolute difference 0.000681222 and RMSE 0.000193120 |
| [Packed linear](SDK-ENGINES.md) | CPU, CPU interpreter, and RTX 5090 Laptop GPU | 9 synthetic cases × 3 activation dtypes, including mixed coding and half-turn sign corrections |
| [vLLM and SGLang](../integrations/engine-check/README.md) | Selected pinned loader and forward methods plus PyTorch, 27 outputs per engine | Controlled dependencies. No full service, multi-process or distributed inference |

## Offline checks

Run from a clean source checkout with dependencies already available.
The full Python run used Windows x64, Python 3.12, NumPy 2.5.4,
PyTorch 2.11.0+cu128, Transformers 5.6.0, Safetensors 0.8.0, lm-eval 0.4.13,
JAX 0.6.2, ONNX 1.24.0, ONNX Runtime 1.32.0, gguf 0.19.0,
triton-windows 3.9.0.post30, h5py 3.16.0, Zarr 3.1.6, Astropy 7.2.4,
xarray 2025.12.0, h5netcdf 1.9.0 and SciPy 1.18.1. The minimal installation
uses only NumPy. Optional tests skip when dependencies or test libraries
are absent. See each linked adapter for setup.

```sh
python examples/sdk_offline.py
python -B -m unittest discover -v
python examples/packed_linear.py
```

For full CPU coverage, supply two separately built local libraries.
`FQ_TEST_LIBRARY` points to the [original CPU backend](../fuguequant/native.py)
built with `python -m fuguequant.native build/legacy.so --cc clang`.
`FQ_ABI_LIBRARY` points to the [new packet ABI](SDK-ABI.md). Adjust extensions
for the platform. Set `TRITON_INTERPRET=1`, `JAX_PLATFORMS=cpu` and
`CUDA_VISIBLE_DEVICES=-1` for this run. The full suite ran 152 tests with
zero skips. The installed xarray module emits a NumPy deprecation warning
while defining its datetime constants. We kept it visible using the command
below. No SDK warnings are filtered.

```sh
python -B -W error -W default::DeprecationWarning:xarray.core.dtypes -m unittest discover -v
```

Test CUDA in a **new** process with a visible, idle card and the interpreter
disabled. Run `python examples/packed_linear.py --device cuda`.
The FP32 maximum difference was 1.90735e-6 against an FP64 dot product of
decoded FP32 weights rounded back to FP32. FP16 and BF16 outputs agreed
at their returned dtype on these inputs. The small tests do not establish
latency, memory savings or task accuracy on a deployed model.

## 文件预算和局限

* 合成 Llama 的原始模板和普通恢复件各 2,402,944 B，FQ 为 612,073 B，
  私有 GGUF 为 616,736 B。三者的文件头和对齐规则不同。私有类型需要固定版
  GGML 补丁，未向上游申请类型编号。
* vLLM 和 SGLang 的载入路径先展开、核对，再把用户指定层换成压缩存储与
  融合算子。不能凭文件大小推断装载峰值或长上下文收益。框架接口的核验用
  固定版源码中选取的实际方法，运行环境用替身，未启动两套完整服务。
* S3 的凭证与客户端由调用方管理。验收使用模拟客户端。PySCF 入口接收已算出的
  矩阵，测试没有运行量子化学程序。科学用途须另验物理量和误差。
* Qwen3 的 480 MB 示例只完成了元数据规划。已发布 Qwen4 的核对限目录和单组。
  这一轮未读取额外的大模型权重，也没有更新任何论文实验。
