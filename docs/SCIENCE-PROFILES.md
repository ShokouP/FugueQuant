# Scientific field profiles

The `fqsci` package ships with FugueQuant. It wraps a **selected numerical field** and its decoding information in a standard two-tensor FQ archive. Existing `fuguequant.Reader` implementations read the components. Use `fqsci.loads` to reconstruct the physical field. The separate `fuguequant.science` array API remains available.

## Run the example

From an installed checkout, run the [synthetic grid example](../examples/science_grid.py) with Python and NumPy. It creates its own data. An optional `--output` argument creates a new directory containing two archives.

```sh
python examples/science_grid.py
python -m unittest discover -s tests -p "test_science_profiles.py"
```

Install the `science` extra for SciPy, grid and image adapters. The `onnx` extra enables the small graph adapter. Optional tests skip when their dependencies are absent.

```python
import numpy as np
import fqsci as fs

values = np.cos(np.arange(4096, dtype="f8") / 43).reshape(64, 64)
field = fs.Field(values, {"unit": "example"}, {"x": np.arange(64, dtype="<i4")})
prepared = fs.prepare(field)
level = 32
plan = prepared.plan(level, cap=8000)
if plan["fits"]:
    blob = prepared.dumps(level, cap=8000)
    assert len(blob) == plan["bytes"] <= 8000
    decoded = fs.loads(blob)
    np.testing.assert_array_equal(decoded.aux["x"], field.aux["x"])
else:
    print("This path requires at least", plan["minimum"], "bytes")
```

`level` is a coding anchor (64, 32 or 16). It is not a bit count. Use the same anchor for planning and encoding. The tail and header can change the minimum and maximum across anchors. Planning requires prepared values because the exact descriptor has a data-dependent cost. `cap` applies to the entire archive, which may finish below the cap. `fs.inspect(blob)` returns the ledger, descriptor and real residuals. Verify a previously recorded digest with `fs.loads(blob, expected_sha256=...)`.

## Contents and limits

- `science.descriptor` is a byte tensor holding a compressed manifest, exact auxiliary arrays, exceptional values, masks or sparse index data, transform metadata and a pair of double-precision statistics per block of at most 128 valid real components. `science.residual` carries normalized float32 values. Both tensors, the file header, scales, code and tail bytes count. The default reconstruction recenters each residual block. A small error in a sum can coexist with many negative entries.
- Dense float32/64, complex64/128 and masked arrays are supported. Complex components are concatenated in real then imaginary order. Canonical CSR requires sorted, unique indices. Arrays have 1 to 10 axes and at most 2,097,152 dense entries or sparse stored positions. At least one finite, unmasked value is required. The uncompressed descriptor is at most 32 MiB, the FQ file at most 64 MiB. Use well-scaled inputs and trusted small files.
- `Field.attrs` must be a JSON object. `Field.aux` maps names to nonempty fixed-width real numeric, Boolean or integer arrays. Axes and attributes are explicit. A companion adapter does not infer scientific units or check scientific accuracy.

## Explicit representations

Pass `mode=` to `prepare` or `dumps`. The default is `plain`. A representation can add metadata, reduce the available rate range or fail to fit a cap.

|Mode|Expected field|What to check after decoding|
|---|---|---|
|`wet`|Nonnegative samples with positive support. Retains the zero mask and rescales positive samples blockwise.|Extremes, weighted totals and threshold decisions|
|`rgb`|Masked row × column × band array with three channels. Valid digital numbers in [1,255], missing values equal to zero.|Color indices and range|
|`symmetric`|Real square CSR with mirrored pattern and values and positive diagonal. Stores the diagonal and a normalized lower triangle.|Positive definiteness and solver accuracy require separate checks.|
|`hermitian`|2-D complex spectrum of a real array with conjugate symmetry to roundoff.|Power in each frequency band|
|`dirichlet`|1–3 dimensional regular interior grid with zero boundary extension. Supply one positive spacing per axis, e.g. `spacing=(0.1,0.1)`.|Both the solution and its discrete Laplacian|
|`orbital`|Unit-norm real vector on a Dirichlet grid with explicit `spacing`. Reconstructs and normalizes a screened-Laplacian representation.|Energy, density and moments in the target discretization|
|`vorticity`|Two velocity components on a periodic square of side 2π with zero centered discrete divergence. Stores derivative null modes.|Kinetic energy, divergence and enstrophy|
|`periodic_steps`|Frame × point × 6 positions and velocities, `attrs` includes `period` and `step`.|Accumulated error, momentum and energy|
|`conformers`|Two or more ordered point clouds with three coordinates each, anchored at the first set.|Distances and shape|

## Interfaces

`fqsci.formats` exports selected 2-D celestial FITS images with WCS, coadded flux spectra with log wavelengths and validity, and regular real grids with coordinate vectors via HDF5, NetCDF or Zarr v2. `sky_coordinates` uses zero-based x,y pixel order. `from_spectrum` expects a COADD-like table with flux, loglam and ivar. `to_spectrum` writes the selected FLUX table with a logical valid column. The GeoTIFF adapter reads north-up RGB8 inputs with scale, tie point and GeoKeys and writes a floating product with NaN for missing components. Exported products are new files and have their own byte lengths. Unrelated HDUs, fit catalogues, calibration histories and arbitrary container metadata are outside the contract.

`fqsci.network` handles bounded single-graph ONNX files with finite float32 initializers, retaining supported integer initializers and the graph. It rejects external parameters, custom operators, embedded tensor constants and subgraphs. Run application-specific tests separately. The [offline tests](../tests/test_science_profiles.py) use generated arrays and a generated graph.

These profiles provide storage and explicit reconstruction rules. Validate every quantity that matters for the intended use. In particular, aggregate power does not constrain a narrow band, matching a total does not preserve positivity, and symmetry with a positive diagonal does not imply positive definiteness. Check the complete byte cost of lossless storage as well.
