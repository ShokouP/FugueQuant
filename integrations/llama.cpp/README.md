# Private FQ packets in the llama.cpp CPU backend

This opt-in example extends the GGML library in [llama.cpp at
`f1abd29bce8675f9c57a8d970e8a520b37f87b2a`](https://github.com/ggml-org/llama.cpp/tree/f1abd29bce8675f9c57a8d970e8a520b37f87b2a).
It runs a real CPU graph on small synthetic weights. The four type IDs are
**private** to this build. Stock readers and other revisions can reject them
or assign different meanings to them. Keep the patched binaries and files
separate. For ordinary readers use the SDK's [floating GGUF
export](../../fuguequant/gguf.py).

## Build a standalone GGML test

Use a trusted, clean local source archive at the revision above, the FugueQuant
source tree, Python 3.10+, CMake 3.20+, Ninja, and a C11/C++17 toolchain.
Run these commands from the SDK root with fresh output directories. Replace
`/path/to/llama.cpp` with the local **root** containing `ggml/` and `LICENSE`.
The tools here do not download a compiler, a model or any source dependencies.

```sh
python -B integrations/llama.cpp/prepare.py /path/to/llama.cpp build/fq-tree --enable-private-fq
cmake -G Ninja -S integrations/llama.cpp -B build/fq-test -DGGML_PRIVATE_FQ=ON -DFQ_LLAMA_TREE="$PWD/build/fq-tree" -DCMAKE_BUILD_TYPE=Release
cmake --build build/fq-test --target fq_ggml_check --parallel 1
ctest --test-dir build/fq-test --output-on-failure -j1
```

[prepare.py](prepare.py) checks SHA-256 after normalizing CRLF on ten pinned
files, including every patch site. It verifies that each edit has exactly one
target. It copies the upstream `ggml/` subtree to a **new** destination and
applies eight file changes there. It also copies the [ABI 1
source](../../native/) into `ggml/src/fq/`. The original tree stays untouched.
The pins check patch compatibility. Obtain the complete upstream source from
a trusted location separately.

[The test build](CMakeLists.txt) uses static CPU libraries, with dynamic
backends, BLAS, accelerators, OpenMP and CPU repacking disabled. Keep the
floating-point flags in place. The output library contains the packet ABI
already. Avoid linking a second copy of the ABI into the same application.
The standalone example builds the GGML library and the check executable.
It does not require a tokenizer or launch the llama.cpp application.

## Check files from the Python exporter

With the SDK and NumPy installed, generate four tiny fixtures using the
[SDK example](../../examples/gguf_packets.py). Use a new fixture folder.

```sh
python -B examples/gguf_packets.py build/fq-fixtures
python -B integrations/llama.cpp/compare.py build/fq-test/fq_ggml_check build/fq-fixtures
```

For Windows Ninja builds, use the absolute prepared path for
`-DFQ_LLAMA_TREE` and pass `build/fq-test/fq_ggml_check.exe` to the comparison.
The check also accepts one fixture directly, for example

```sh
build/fq-test/fq_ggml_check build/fq-fixtures/d32.gguf build/fq-fixtures/d32.f32
```

[check.cpp](check.cpp) reads each fixture with the patched GGUF parser.
It compares every `to_float` output bit against the SDK's little-endian,
row-major FP32 file when that file is supplied. It executes `GET_ROWS`,
`MUL_MAT` and `MUL_MAT_ID` with one CPU worker, including a second expert
with reversed rows and a skipped route. It also checks invalid codes, invalid
gains, short packets and rejection of FP16 activations. The no-argument
CTest builds its own four-tensor GGUF in memory.

[compare.py](compare.py) independently computes three products per row from
the SDK's FP32 references using ordered binary64 operations, then rounds once
to FP32. The three 3 × 1,024 matrices and one 3 × 128 matrix cover **9,600
decoded values and 36 outputs**. Five temporary variants check that the GGUF
reader rejects missing and invalid metadata. These checks address arithmetic
and file compatibility on the fixtures. They give no throughput, model
accuracy or general architecture coverage claim.

## Packet and graph contract

| Type | Private ID | Values per GGML block | Bytes per block, including gain |
|---|---:|---:|---:|
| `GGML_TYPE_FQ16` | 144 | 256 | 258 |
| `GGML_TYPE_FQ32` | 145 | 256 | 130 |
| `GGML_TYPE_FQ64` | 146 | 1,024 | 258 |
| `GGML_TYPE_FQ128` | 147 | 128 | 18 |

* A private tensor has one coding dimension throughout. Its innermost
  dimension `ne[0]` must be a positive multiple of the block width. Pack
  rows consecutively with no gaps or padded last packets. The GGUF alignment
  between tensors remains separate. Use the [private
  exporter](../../fuguequant/gguf_native.py) with a matching floating template.
  Mixed-tier or partial rows require a floating fallback or a different layout.
* For any private tensor the patched reader requires both
  `fuguequant.abi` (GGUF UINT32 value `1`) and `fuguequant.format` (GGUF STRING
  `fq-packet-v1`). A `general.file_type` entry is unnecessary. This has no
  effect on files containing only upstream tensor types.
  If you also build the upstream llama application against this library,
  its file-wide type heuristic in `src/llama-model-loader.cpp` can warn
  about an unknown type and guess F32 when an FQ type is most frequent.
  Inspect individual tensor types and byte counts for the actual layout.
* Use contiguous CPU weights, contiguous finite FP32 activations, I32 row
  or expert indices, and FP32 outputs. Check `ggml_backend_supports_op` before
  dispatch. The registered dot callback consumes one pair of rows per call.
  It uses [`fq_dot_f32`](../../docs/SDK-ABI.md), keeping at most one decoded
  packet of scratch (4 KiB) for the weights. The graph never needs a restored
  full matrix. The test retains small reference files separately.
* Validate all packet data with `ggml_validate_row_data` before execution.
  The hook checks each packet in each supplied complete row span. Metadata
  checks alone do not validate weights. Like other GGML callbacks these
  void kernels abort on invalid input or a result outside finite FP32 range.
  For recoverable errors use the standalone ABI. The test executable takes
  only trusted tiny fixtures of at most 4 MiB with 2-D private weights of
  at most 32 rows by 4,096 columns.
* The extension provides read-only materialization, row lookup and the two
  matrix operations above. It has no `from_float` or training kernel, GPU
  implementation or built-in model conversion.
  Future upstream revisions require an explicit review of enum values,
  GGUF parsing, type traits, scheduling and packet handling.

The SDK additions inherit [Apache-2.0](../../LICENSE) and the SDK
[NOTICE](../../NOTICE). The generated local copy includes the upstream
MIT license at its root and the SDK license and notice under `ggml/src/fq/`.
