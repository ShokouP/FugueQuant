# Several dot products from one compressed range

When several probes use the same packet range, call `fqsci_dot_many_f32` once.
For example, a field stored as a homogeneous run of FQ packets can be
projected onto eight numerical test vectors without materializing the full
decoded field. The [C99 implementation](dot_many.c) calls the existing
[ABI 1 decoder](../../docs/SDK-ABI.md) once per touched packet. It adds one
optional entry point in a separate translation unit. The original library,
packet format and build targets stay unchanged.

```c
#include "native/science/dot_many.h"

/* x contains k consecutive float vectors of n elements each.
   Each y[j] is the dot product with x[j*n .. (j+1)*n). */
int project(const void *data, size_t bytes, size_t offset, uint32_t d,
            size_t first, size_t n, const float *x, size_t k, double *y) {
    return fqsci_dot_many_f32(data, bytes, offset, d, first, n, x, k, y);
}
```

- Use one through eight finite FP32 vectors in row-major order. The result
  holds that many FP64 scalars. Each dot accumulates in position order across
  packet boundaries, as in a separate `fq_dot_f32` call. Keep precise IEEE
  arithmetic, round to nearest ties to even, and disable reassociation and
  implicit contraction.
- The range has the same meaning as in `fq_dot_f32`. Give a trusted byte
  offset into a homogeneous run of d16, d32, d64 or d128 packets. The byte
  offset may be unaligned. `first` counts scalars and can skip whole packets.
  Crop `n` to the real tail. Each touched packet must be physically complete.
  Validate the archive, codebooks and logical range separately. No container
  metadata, field scale or scientific sidecar is applied by this function.
- Use stable inputs and disjoint, naturally aligned typed buffers. The
  function returns an ABI 1 status. Invalid batch widths return
  `FQ_E_ARGUMENT`. On any error the output is unchanged. A later packet
  error takes precedence over a nonfinite vector.
- The add-on uses up to 1,024 floats for the current slice and eight
  double accumulators, independent of the number of packets. The original
  decoder also uses its own 1,024-float scratch area during a call. Together
  these arrays use 8,256 bytes, excluding stack overhead, temporaries and
  the existing shared lookup tables. No decoded samples survive a call.
  A single probe may be cheaper with `fq_dot_f32` directly.

## Build and check

From the repository root, build the original ABI library as described in
[SDK-ABI](../../docs/SDK-ABI.md). Compile the add-on separately. The
following commands use a Unix-like toolchain and a static ABI object.

```sh
mkdir -p build/dots
c++ -std=c++11 -O3 -fno-fast-math -ffp-contract=off -c native/fuguequant.cpp -o build/dots/abi.o
cc -std=c99 -O3 -fno-fast-math -ffp-contract=off -c native/science/dot_many.c -o build/dots/dot.o
cc -std=c99 -O3 -fno-fast-math -ffp-contract=off -c native/science/example.c -o build/dots/example.o
c++ build/dots/example.o build/dots/dot.o build/dots/abi.o -o build/dots/example
./build/dots/example
cc -std=c99 -O3 -fno-fast-math -ffp-contract=off -c native/science/test_dot_many.c -o build/dots/test.o
c++ build/dots/test.o build/dots/dot.o build/dots/abi.o -o build/dots/test
./build/dots/test
cc -std=c99 -O3 -fno-fast-math -ffp-contract=off -DFQSCI_TRACE -c native/science/test_dot_many.c -o build/dots/trace.o
c++ build/dots/trace.o build/dots/abi.o -o build/dots/trace
./build/dots/trace
```

The [example](example.c) starts two values before a d128 packet boundary.
The [test](test_dot_many.c) compares the exact result bytes with individual
ABI calls and checks status codes and output guards. The trace variant
compiles the same source with a decoder wrapper to verify physical packet
visits. It must be linked without a second copy of `dot_many.c`.

For a separate Windows DLL, compile `dot_many.c` with `FQSCI_BUILD_SHARED`
and link against ABI 1. Define `FQSCI_USE_SHARED` in clients importing the
add-on. Use `FQ_USE_SHARED` when importing the existing ABI 1 DLL, for both
the add-on and clients. The [header](dot_many.h) uses C linkage under C++.
No extra Python package is required.
