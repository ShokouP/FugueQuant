# Full CPU decode of a synthetic llama.cpp model

This check loads two representations of the **same** encoded checkpoint. The
first stores the 9 decoded matrices as FP16. The second stores FQ packets in
private GGML types. Both have 3 FP32 norms and the same tokenizer, one layer,
and a vocabulary of 288 tokens. No external model or dataset is required.

Use a clean, trusted [llama.cpp source checkout at
f1abd29bce8675f9c57a8d970e8a520b37f87b2a](https://github.com/ggml-org/llama.cpp/tree/f1abd29bce8675f9c57a8d970e8a520b37f87b2a).
See [the backend build and constraints](../llama.cpp/README.md) first.
The preparer creates a new tree, applies the same verified GGML patch and
copies the remaining upstream library sources. It does not modify your
checkout. Work from the SDK root with fresh build paths, a C++17 compiler,
Ninja, CMake and the SDK installed.

```sh
python -B integrations/llama-smoke/prepare_full.py /path/to/llama.cpp build/fq-full
cmake -G Ninja -S integrations/llama-smoke -B build/fq-smoke -DFQ_LLAMA_SRC="$PWD/build/fq-full" -DCMAKE_BUILD_TYPE=Release
cmake --build build/fq-smoke --target fq-llama-smoke --parallel 1
python examples/gguf_tiny.py build/fq-tiny
fq decompress build/fq-tiny/weights.fq --template build/fq-tiny/template.gguf --private-gguf -o build/fq-tiny/private.gguf
build/fq-smoke/fq-llama-smoke build/fq-tiny/restored.gguf build/fq-tiny/private.gguf
```

On Windows use the corresponding `.exe` and absolute CMake paths.
This is a small static CPU build. The driver checks tensor counts and types
(including 2 FQ16, 6 FQ32, 1 FQ64), enables tensor validation, loads each
checkpoint on its own, requests logits at four fixed token IDs, and checks
all 1,152 values. The executable rejects swapped or duplicate input formats,
unexpected dimensions, nonfinite outputs and maximum absolute discrepancy
above 0.01 for this fixture.

Our Windows x64 run (Zig 0.14.1, CPU, one thread) gave
`logits=1152 max_abs=0.000681221485 rmse=0.000193119922`.
The FP16 rounding step and accumulation precision differ. This tolerance
applies only to the smoke check. For a bitwise packet check, including
Q4's FQ128 table, use [the GGML fixture test](../llama.cpp/README.md).

Never use a private file with a stock reader. Upstream type guessing can
display a misleading global FP32 label. Inspect the actual directory
entries. This experiment measures numerical agreement on synthetic inputs.
It does not measure throughput, memory savings at serving time, or language
quality.
