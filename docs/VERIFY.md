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

To build a wheel locally, run `python -m pip wheel --no-deps --wheel-dir dist .`. Alternatively install the wheel from the [release page](https://github.com/ShokouP/FugueQuant/releases/tag/v0.2). Its C sources are included for optional local compilation. No native executable is required for the default reader.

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

```python
from fuguequant import Reader
from fuguequant.native import Native

with Reader("demo-files/model.fq", backend=Native("fq_cpu.dll")) as f:
    print(f.read("layer.out.weight", 0, 8))
```

The native option accelerates packet processing. It does not supply GPU inference kernels. For a local digest use `Get-FileHash -Algorithm SHA256 -LiteralPath ./model.fq` on Windows or `sha256sum model.fq` on Linux. A trusted digest can be supplied directly to `python -m fuguequant verify model.fq --sha256 HEX`.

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
