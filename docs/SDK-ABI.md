# Decode FQ packets from C and C++

[Public header](../native/fuguequant.h) · [C example](../native/example.c) · [Format](FORMAT.md) · [Group offsets](SDK-PLANNER.md)

ABI 1 consumes the exact packet bytes already stored in an FQ archive.
Given a trusted run boundary and coding dimension, it decodes a slice to
FP32 or BF16 and can compute a row dot product using one packet of scratch
space. The native library has no Python, model, runtime codebook or GPU dependency.
The earlier optional Python AVX2 backend has a separate interface.

## Build and run

Use CMake 3.15 or newer, a C++11 compiler and a C99 compiler for the optional example.
Run from the project root.

```sh
cmake -S native -B build/abi -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DFQ_BUILD_EXAMPLE=ON
cmake --build build/abi --config Release --parallel 1
ctest --test-dir build/abi -C Release --output-on-failure
```

With CMake before 3.20, run the last command inside `build/abi` and omit
`--test-dir build/abi`. For a static library choose `-DBUILD_SHARED_LIBS=OFF`.
To embed the source, use `add_subdirectory(path/to/native)` and link
`FugueQuant::native`. Link a static library through a C++ linker. A C caller
includes `fuguequant.h`. CMake handles shared-library import and export macros.

A direct Linux build with GCC or Clang is also possible.

```sh
c++ -std=c++11 -O2 -fno-fast-math -ffp-contract=off -fPIC -DFQ_BUILD_SHARED -shared native/fuguequant.cpp -o libfuguequant_native.so
```

Keep the header and `codebooks.inc` beside the source. Use precise IEEE
binary32/binary64 arithmetic, round-to-nearest ties-to-even, and disabled
contraction and reassociation. Call after C++ runtime initialization.
The two read-only digit tables occupy 768 KiB together and are built once.
Packet scratch is at most 1,024 floats (4 KiB), independent of the row count.
Concurrent callers can share the immutable input with separate output buffers.

## Use an address from a plan

For a group from `p.locate(name, group)`, set `offset=span["offset"]`,
`d=span["d"]`, `first=0` and `count=span["n"]`. With a standalone packet
or a group fetched by range, use `offset=0`. For a mapped archive, `bytes`
can be limited to `offset + span["size"]` to confine the call to this span.
The span must be for the stored step. Replanning may move the bytes.

| d | Scalars per packet | Stored bytes | Codewords |
|---|---:|---:|---:|
| 16 | 256 | 258 | 16 |
| 32 | 256 | 130 | 8 |
| 64 | 1,024 | 258 | 16 |
| 128 | 128 | 18 | 1 |

Each packet contains 16 bytes per word followed by one little-endian binary16
gain. Packet starts may be unaligned. `first` counts scalars from the packet
at `offset`, and may skip whole packets. `count` is positive. Allocate at
least `count` naturally aligned output elements for the decode calls. Inputs
must stay stable and disjoint from the output throughout a call.

```c
#include "fuguequant.h"

int piece(const void *file, size_t bytes, size_t offset, uint32_t d,
          size_t first, size_t n, const float *x, double *sum) {
    double partial;
    int rc = fq_dot_f32(file, bytes, offset, d, first, n, x, &partial);
    if (rc == FQ_OK) *sum += partial;
    return rc;
}
```

For a flat row `[a,b)` and each homogeneous run `[p,p+n)`, let
`s=max(a,p)` and `t=min(b,p+n)`. When `s<t`, pass the run's byte offset,
`first=s-p`, `count=t-s` and `x+(s-a)` to `piece`. Accumulate the pieces.
Handle raw runs using their original dtype. Crop a padded final packet to
its logical length. The ABI cannot infer a tail, a new run, a tensor shape
or the archive's codebooks from a byte pointer. Validate the directory and
any trusted digest separately.

* `fq_decode_f32` writes native FP32. `fq_decode_bf16` rounds each reconstructed
  value to nearest with ties to even and writes native `uint16_t` bit patterns.
* `fq_dot_f32` multiplies reconstructed FP32 values by the finite FP32 input,
  with ordered FP64 products and additions into one `double`. BLAS reductions,
  BF16-rounded weights and sums split across calls can round differently.
* Functions return `FQ_OK` (zero) or an error. Use `fq_status_string(rc)` for
  a static message. Errors distinguish null pointers or zero count, unsupported
  dimension, range overflow or truncation, invalid codeword, invalid gain and
  nonfinite vector values. Calls validate all touched packets before writing.
  No status checks the actual allocation behind a pointer or authenticates data.
  `fq_packet_bytes` and `fq_packet_values` return zero for unsupported dimensions.

## Reproduce the checks

Point `FQ_ABI_LIBRARY` to a trusted local build. The packet tests skip if
this variable is absent. For example, on Linux run

```sh
python -B native/generate_tables.py
FQ_ABI_LIBRARY="$PWD/build/abi/libfuguequant_native.so" python -B -m unittest -v tests.test_sdk_native
```

On Windows set `$env:FQ_ABI_LIBRARY` to the actual DLL path, then run
`python -B -m unittest -v tests.test_sdk_native`. The tests compare FP32
and BF16 bits to the NumPy decoder and dot outputs to an ordered double loop.
They cover the four dimensions, integer and gain boundaries, unaligned starts,
cross-packet slices, a row crossing multiple FQ runs, a QM41 table tail,
truncation, rejected words and unchanged outputs on error. They use small
synthetic arrays. They measure neither throughput nor model quality.

The native code and generated constants follow the repository's
[Apache-2.0 license](../LICENSE) and [NOTICE](../NOTICE). The generator checks
the pinned [codebook](../fuguequant/codebooks.json) and reproduces the compact
constants using Python's standard library. Use `--write` only to regenerate
`native/codebooks.inc`. Separate model files retain their own terms.
