# Scientific queries in FugueQuant 0.4

[中文](QUERIES.zh-CN.md) · [Field representation](SCIENCE-PROFILES.md) · [Stencils](STENCILS.md) · [C dot products](../native/science/README.md)

A field is often larger than the answer you need. You might want the flux in a few apertures, the central wavelength of a line, or a derivative at a list of grid points. FugueQuant can gather the necessary packets when the representation allows it. Keep two checks separate. First compare a query with the identical calculation after **full reconstruction**. Then compare the measurement with the one on the **original data**.

## Try a real file with generated data

This example needs NumPy and the released wheel. The directory is temporary. Generate the file, validate it, and leave it unchanged until the last query has finished.

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from fqsci import Field, photometry, query, scaled

y, x = np.indices((96, 112))
image = 3 + 14 * np.exp(-((x - 41)**2 + (y - 43)**2) / 4.0)
field = Field(image.astype("float32"), {"unit": "ADU"})
with TemporaryDirectory() as folder:
    path = Path(folder) / "example.fq"
    path.write_bytes(scaled.dumps(field, 32))
    blob = path.read_bytes()
    digest = sha256(blob).hexdigest()
    decoded = scaled.loads(blob, expected_sha256=digest)
    indices = [9, 420, 9, 5001]
    sample = query.take(path, indices, validation="checked")
    np.testing.assert_array_equal(sample, decoded.values.ravel()[indices])
    options = dict(background=(7, 10), unit="ADU")
    reference = photometry.aperture(path, [(43, 41)], 4, **options)
    info = {}
    flux = photometry.aperture(path, [(43, 41)], 4,
                               validation="selected", report=info, **options)
    np.testing.assert_allclose(flux, reference, rtol=1e-12, atol=1e-12)
    print(len(blob), info, flux)
```

The aperture includes pixel centres on the boundary. A background annulus subtracts its mean times the number of source pixels. Celestial coordinates, exposure calibration and fractional pixel coverage remain the caller's responsibility. A bad contributor produces a missing result. The companion [example](../examples/observables.py) also measures an isolated line on a nonuniform axis.

## Read policies

| Pass `validation=` | Intended use | Work performed |
|---|---|---|
| `"full"` (default) | First use, new archives and reference comparisons | Read the file and reconstruct the physical field, with scale checks before inversion. |
| `"checked"` | Repeatable whole-file validation | Read and hash all bytes. On supported standard anchors, parse the two arrays and decode all packets once. Other valid layouts use the ordinary decoder. |
| `"selected"` | Previously validated, immutable archives | Read the descriptor and requested packets when possible. A transform, mask or protected missing values can require full reconstruction. |

An optional `expected_sha256` pins the entire byte stream. Even a selected query then reads all bytes. A digest can confirm identity but cannot establish numerical validity. A local read can miss an invalid value elsewhere. Passing `report={}` records the route and its reason. Malformed input or an unsupported mathematical request can raise an exception. Do not treat failure as a measurement of zero.

## Operations and limits

| Module | Operation | What to check |
|---|---|---|
| `fqsci.query` | `take` for ordered flat offsets and duplicates | CSR indices address stored values. Reject negative, Boolean and non-integral offsets. |
| `fqsci.photometry` | `aperture`, `line_redshift` | Pixel coordinates are (row, column). The spectral window and rest wavelength must use the same unit. |
| `fqsci.grid_queries`, `fqsci.combined` | `gradient_at`, `laplacian_at`, `gradient_laplacian_at` | Use the correct spacing, axis order and boundary conditions. Joint queries share access to one field. |
| `fqsci.products`, `fqsci.coalesced` | `matmul` for selected rows or all rows | Check matrix type and right-hand sides. The [modal example](../examples/matrix_queries.py) includes complex and optional sparse input. |
| `fqsci.windows`, `fqsci.stencils` | Bind repeated local queries on supported storage planes | Account for plan construction and retained compressed bytes separately. |
| `fqsci.scaled` | `prepare`, `dumps`, `loads` | Check extreme finite-difference scales during encoding and before inverse transforms. Units lost before encoding cannot be recovered. |

The two-array scientific profile uses d16, d32 and d64. For d128 use the **progressive field** or the appropriate QM41 packet interface. Each layer's price includes tail padding. File cost also includes the directory, metadata, coordinates, gains and any exact values.

## Offline examples

Run from the extracted source tree with the wheel installed.

```sh
python examples/observables.py
python examples/grid_demo.py --output grid.json
python examples/verify_demo.py grid.json
python examples/verify_matrix_queries.py --numpy-only
python examples/packet_queries.py
```

With SciPy installed, add `--with-scipy` to the grid generator, write a new filename and use `--rhs` on its verifier. Omit `--numpy-only` from the matrix verifier to include CSR. Use a fresh output file on each run.

## What did the speed checks measure?

See [scope and checks](CHECKS-04.md). The wheel adds opt-in Python code. The optional C99 helper uses the existing ABI 1 decoder. Experimental Windows native study kernels and third-party measurement files are outside this distribution. The encoder, its byte budget, original reader and default weight outputs retain their previous rules.
