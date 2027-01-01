# Building and checking a release

[Quickstart](../README.md) · [Walkthrough](TUTORIAL.md) · [File layout](FORMAT.md)

## CPU reference

Use Python 3.10+ on a little-endian system. From the tagged checkout, install `python -m pip install .`. The base install needs NumPy. The following commands work offline after installation.

```sh
python -m unittest discover -s tests -v
python -m fuguequant demo demo-files
python -m fuguequant pack demo-files/weights.npz demo-files/model.fq --bytes 10000
python -m fuguequant verify demo-files/model.fq
```

The tests contain generated arrays and short reference vectors. No model weights or benchmark downloads are needed. To enable optional integration cases, install only the extras you plan to use, for example `python -m pip install ".[safetensors,torch,jax,onnx]"`. The ONNX test uses ONNX Runtime. The tests skip unavailable extras.

To build a wheel locally, run `python -m pip wheel --no-deps --wheel-dir dist .`. Alternatively install the wheel from the [release page](https://github.com/ShokouP/FugueQuant/releases/tag/v0.3.0). Its C sources are included for optional local compilation. No native executable is required for the default reader.

For the [CPU and field features](ADVANCED.md), run `python examples/advanced.py`. The v0.3.0 wheel also provides the [same-length editor](REFINE.md) and [scientific profiles](SCIENCE-PROFILES.md). Run `python examples/refine_archive.py` and `python examples/science_grid.py`. The three examples generate their inputs locally. The grid example needs only NumPy. Some file-format adapters need separate extras.

## Optional CPU acceleration

On an x86-64 CPU with AVX2, FMA and F16C, install a local C compiler. For example, with Zig on Windows, run the following in a new output path.

```powershell
python -m fuguequant.native fq_cpu.dll --cc zig
$env:FQ_TEST_LIBRARY = (Resolve-Path ./fq_cpu.dll).Path
python -m unittest discover -s tests -v
```

On a compatible Linux host with Clang the corresponding commands are

```sh
python -m fuguequant.native ./libfq.so --cc clang
FQ_TEST_LIBRARY="$PWD/libfq.so" python -m unittest discover -s tests -v
```

The build command exercises all four dimensions against the reference. Floating-point contraction can vary across compilers. If the build or comparison fails, use the NumPy backend. Only load libraries you built or trust. Never take a library path from an archive.

To compare with v0.2, build its DLL separately using the same CPU, C compiler and options. Use one quiet process and record the compiler version, thread settings and power mode. The benchmark uses generated BF16 data, checks byte and bit equality first, then interleaves the two libraries. The timed dot-product kernel receives a rotated query. The separate bound product includes the query transform, validation of the query and the Python call. Allocation peaks are from `tracemalloc` and omit native stack memory and working buffers outside its tracing hooks.

```powershell
python examples/bench_native.py --baseline ./v02.dll --library ./fq_cpu.dll --rounds 35
```

Omit `--baseline` for a single version or add `--small` for a short smoke test. These are CPU kernel measurements. Measure end-to-end inference separately for your model and runtime.

### One CPU measurement

The following results use an Intel Core Ultra 9 275HX laptop on the Silent power plan, Windows x64, Zig 0.13.0, Python 3.12 and NumPy 2.5.4, with single-thread BLAS. The baseline library was built from [v0.2](https://github.com/ShokouP/FugueQuant/tree/53f172ec03df0b18cec8b38799d799a35d75a0eb). The same Python harness loads both libraries. The table gives the median of three runs of 35 alternating rounds, in units of old time divided by new time. A ratio of 1 means equal time.

| Dimension | Encode | Decode | Dot kernel | Bound product, ms |
|---:|---:|---:|---:|---:|
| 128 | 1.68× | 2.77× | 2.96× | 0.439 |
| 64 | 1.89× | 2.58× | 2.22× | 0.618 |
| 32 | 1.02× | 2.77× | 0.996× | 6.399 |
| 16 | 1.03× | 4.26× | 1.09× | 3.927 |

Each encoding call uses 1,048,576 generated positions. Decode and product calls reuse the resulting bytes eight times for a 2,048 × 4,096 matrix. The dot kernel at d=32 ranged from 0.970× to 1.013×. There is no consistent gain at that dimension. The peak traced allocation during full decode fell from about 72 MiB to 32 MiB including the 32 MiB output. The bound product needs the compressed data to be resident first. Its timings exclude reading, validation and binding of that data. Other CPUs, compilers, row widths and working sets can change the result.

### Check the wire format

For a larger offline regression against a trusted local v0.2 checkout, run

```powershell
python examples/check_compat.py --source ../FugueQuant-v02 --baseline ./v02.dll --library ./fq_cpu.dll
```

This imports Python code from the explicitly selected baseline. It compares complete archive bytes at several caps and exercises the two readers in both directions. It also tests the legacy raw dot-product entry point and the reusable binding with 24 batches of 2,048 legal packets for each dimension, including seams, zero gains and extremes. The report includes counts and digests. It does not require benchmark files or model weights.

```python
from fuguequant import Reader
from fuguequant.native import Native

with Reader("demo-files/model.fq", backend=Native("fq_cpu.dll")) as f:
    print(f.read("layer.out.weight", 0, 8))
```

The native option accelerates packet processing. It does not supply GPU inference kernels. For a local digest use `Get-FileHash -Algorithm SHA256 -LiteralPath ./model.fq` on Windows or `sha256sum model.fq` on Linux. A trusted digest can be supplied directly to `python -m fuguequant verify model.fq --sha256 HEX`.

## Exchange archives with the SDK

Use a second trusted checkout of the [SDK branch](https://github.com/ShokouP/FugueQuant/tree/sdk/ecosystem-v0.1). The following commit is a reproducible baseline. Install this feature checkout in your Python environment and leave the SDK sources in their own directory.

```sh
git clone --branch sdk/ecosystem-v0.1 https://github.com/ShokouP/FugueQuant.git ../fq-sdk
git -C ../fq-sdk checkout --detach 7b8ab5002448eca6cd781485f754a9c1aa946b5b
python examples/check_sdk.py --sdk ../fq-sdk
```

For the accelerated feature side add `--library ./fq_cpu.dll` or the path of your trusted local build. The example imports the SDK in a second interpreter. It compares plans and complete bytes for eight ordinary files in two profiles, verifies two search-enabled files and a three-layer field as named components, then multiplies matrices from SDK archives after closing their readers. Once both checkouts are present it runs offline. The SDK and feature branches still have different Python APIs.

To include the [SDK C++ packet library](https://github.com/ShokouP/FugueQuant/blob/7b8ab5002448eca6cd781485f754a9c1aa946b5b/docs/SDK-ABI.md), also pass `--sdk-abi PATH`. This loads a second user-selected, trusted library. It decodes all four coding dimensions from unaligned offsets and compares eight FP32 products with the SDK's double-precision accumulation.

## Troubleshooting

| Symptom | Check |
|---|---|
| Below minimum | Inspect `plan` and raise the cap or reduce raw storage before packing. |
| Existing file or directory | Give the writer a fresh destination. Preserve the source. |
| Unknown magic or noncanonical directory | Check the format version, download completeness and SHA-256. |
| Nonfinite value or invalid gain | Check source ranges, dtype and archive integrity. Do not bypass validation. |
| Memory pressure | Read a flat range instead of calling `state()`. Use the streaming tools for large archives. |
| Unexpected model outputs | Check aliases, original dtypes, quantization budget, preprocessing and graph compatibility. |
| Missing runtime configuration | Supply the original network definition, tokenizer and processing assets separately. |
