# Local calculations on scientific fields

Use a small region of a stored grid or a segment of a sampled signal without
first reconstructing the full field. Bind a calculation inside `open_field`,
then call it after the stream closes. Every call decodes the selected packets
again and returns a fresh NumPy array in float64.

The functions in `fqsci.stencils` accept plain, dense, unmasked float32 or
float64 fields with no missing or nonfinite samples. Use a uniform grid or
uniform sampling interval. The functions do not infer sampling geometry from
metadata. Use the full reader for structured representations, complex data,
masked arrays and sparse matrices.

## A five-point Laplacian

`bind_laplacian(stream, rows, cols, *, spacing=1.0, boundary="valid")` returns
a zero-argument function. Use a positive step size or a pair `(dy, dx)`
in row and column order. Specify rows and columns with half-open Python
slices. Omitted endpoints mean the start or end of the axis. Negative indices,
clipping, empty selections and steps other than one are rejected.

This example computes a small tile of a periodic grid. It also uses full
decompression to check the local result. The full reference is optional.

```python
import numpy as np

import fqsci
from fqsci.stencils import bind_laplacian
from fqsci.windows import open_field

y, x = np.indices((32, 48))
grid = np.sin(2 * np.pi * y / 32) + np.cos(2 * np.pi * x / 48)
blob = fqsci.dumps(grid.astype("f4"), level=32)
rows, cols = slice(0, 4), slice(13, 20)
dy, dx = 0.5, 2.0
with open_field(blob) as stream:
    laplace = bind_laplacian(stream, rows, cols, spacing=(dy, dx), boundary="periodic")

tile = laplace()
assert tile.shape == (4, 7)
a = fqsci.loads(blob).values.astype("f8")
reference = (
    (np.roll(a, 1, 0) - 2 * a + np.roll(a, -1, 0)) / dy**2
    + (np.roll(a, 1, 1) - 2 * a + np.roll(a, -1, 1)) / dx**2
)
np.testing.assert_allclose(tile, reference[rows, cols], rtol=1e-12, atol=1e-12)
```

The sign convention is $\Delta u=\partial_{yy}u+\partial_{xx}u$.
For a positive discrete Poisson operator, use `-laplace()`. Each direction
uses the sum of its two neighbor differences divided by the squared spacing.
The spacing and its inverse square must be finite and positive in float64.

Boundary rules apply at the edge of the stored field. A tile inside the
field uses its actual neighboring samples, including those outside the tile.

| Boundary | Meaning |
|---|---|
| `"valid"` | Every output point must have four stored neighbors. A tile touching the outer edge raises `ValueError`. |
| `"zero"` | Treat samples beyond the field as zero. Stored edge values remain unchanged. |
| `"periodic"` | Wrap both axes. When two neighbors map to the same sample, it contributes twice. |

For an $h$ by $w$ output, the binder requests at most $hw+2h+2w$ distinct
logical samples in one gather. It omits diagonal corners and reuses any
wrapped samples. This example needs 50 distinct samples for 28 outputs.
The index plan and arithmetic workspace scale with the local selection.

## A local Hann spectrum

`bind_hann_power(stream, start, length, *, demean=True)` takes a one-dimensional
field. It uses exactly the segment `[start, start + length)`, with nonnegative
integer start and length at least three. Both ends must lie within the stored
signal. A symmetric Hann window of length two would vanish everywhere.

```python
import numpy as np

import fqsci
from fqsci.stencils import bind_hann_power
from fqsci.windows import open_field

fs = 256.0
t = np.arange(2048) / fs
signal = 3.0 + np.sin(2 * np.pi * 24.0 * t)
blob = fqsci.dumps(signal, level=32)
start, length = 900, 256
with open_field(blob) as stream:
    spectrum = bind_hann_power(stream, start, length)

power = spectrum()
frequencies = np.fft.rfftfreq(length, d=1.0 / fs)
print("Peak frequency in Hz", frequencies[np.argmax(power)])
segment = fqsci.loads(blob).values[start : start + length].astype("f8")
reference = np.abs(np.fft.rfft((segment - segment.mean()) * np.hanning(length))) ** 2
np.testing.assert_allclose(power, reference, rtol=1e-12, atol=1e-12)
```

By default the segment's arithmetic mean is subtracted before windowing.
Set `demean=False` to keep it. The weights are the symmetric
$w_j=(1-\cos(2\pi j/(L-1)))/2$. The output is the squared magnitude of the
unnormalized real FFT, from DC to bin $\lfloor L/2\rfloor$. Only even lengths
include a Nyquist bin. There is no one-sided doubling, division by sampling
rate or window-energy correction. A calibrated power spectral density
requires additional normalization. The length-$L$ calculation uses $O(L)$
storage and $O(L\log L)$ FFT work.

## What to measure

The comparisons above check arithmetic against the same decoded data.
Measure fidelity separately by applying the same operation to the original
array. Small pointwise errors can grow under second differences, especially
at fine spacings, and can change low-power frequency bins.

Local sample counts exclude header and descriptor reads. The reader fetches
whole encoded packets covering the selection. A narrow, strided tile can
still touch many packets. A whole-domain query can require the entire
payload. Count the archive, retained packet bytes, statistics, index plan,
taper, work arrays and result when comparing memory. For bytes already
loaded into memory, the full archive is already resident. For file-backed
queries include opening and binding in first-call cost. Compare repeated
queries against an already decoded array as well. Neither implementation
assumes that partial access is always faster.
