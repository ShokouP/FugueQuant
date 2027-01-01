# Scientific arrays · 科学数组互通

For selected fields with coordinates, units, masks or sparse indices, see [fqsci profiles](SCIENCE-PROFILES.md). This page covers the separate `fuguequant.science` array API.

The optional adapter selects **one finite, real float32 or float64 array**.
It uses the ordinary [FugueQuant NumPy signal codec](../fuguequant/numpy.py).
Install the file readers with `python -m pip install ".[science]"` in the source
checkout. Use Python 3.11 or newer for the full science extra. The combined
tests ran on Python 3.12. NumPy and the synthetic matrix example work without
those extras.

```python
from fuguequant import science as sci

data = sci.read_array("sensors.h5", format="hdf5", key="run/signal")
payload = sci.encode(data, format="numpy")
recovered = sci.decode(payload)
print(len(payload), sci.compare(data, recovered))
sci.write_array(recovered, "restored.h5", format="hdf5", key="run/signal")
```

The equivalent direct call is
`sci.encode("sensors.h5", format="hdf5", key="run/signal")`.
The optional `budget` and `field_cap` apply to the FQ archive. `decode` accepts
the immutable bytes from `encode` and an optional trusted `expected_sha256`.
File writers require a new path. Memory outputs omit the path.

## Choosing a source and destination

| Format | Read one selection | Write a new result |
| --- | --- | --- |
| `numpy` | Plain ndarray | Independent native-endian C-order ndarray |
| `hdf5` | File and relative key such as `run/signal`, or an open h5py dataset. File traversal accepts internal hard links. External and virtual datasets are rejected. | One dataset at the requested key |
| `zarr` | Local directory with optional nested key, or an open Zarr array | New local Zarr v3 array, optionally under a group |
| `fits` | Primary image or `hdu=1` etc. Select an unscaled, uncompressed 2D floating image with BITPIX −32 or −64. | One new primary image |
| `xarray` | `xarray.Dataset` and a data variable name in `key` | A fresh Dataset with optional `dims`, e.g. `("time", "site")` |
| `netcdf` | Local NetCDF3 classic/64-bit-offset or NetCDF4 file, one root variable named in `key` | New NetCDF3 file via SciPy, with optional `dims` |
| `pyscf` | One real 2D ndarray, such as a caller-selected density matrix | Plain ndarray. No PySCF object, basis, spin mapping or tags are rebuilt. |

Supply trusted local files and local array handles. Each operation materializes
its selected array. The default `max_bytes=64 << 20` checks **logical array
bytes** before reading the selected payload, including the final decoded width
of a float64 signal. Container parsing, chunk decompression, copies, encoding
and comparison can use additional memory. Select a small array first. Large
datasets require separate chunk and boundary decisions.

Only the numbers and shape enter the signal. Keep the original metadata
separately, including units, coordinates, FITS headers and WCS, chunking,
compression filters, masks, other variables, dates and basis definitions.
NetCDF reading disables automatic CF conversion. Explicitly resolve packed
variables before use. Nonidentity scale or offset attributes, observed
`_FillValue` or `missing_value` markers on named variables, masked arrays,
complex arrays and nonfinite values are rejected. Handle other domain-specific
missing-value conventions before calling the adapter.

## Accuracy checks

Below 1,024 elements, the default signal role stores native floating values
raw. File byte order is normalized. At and above 1,024 the standard path is
lossy. A large float64 signal passes through float32 and BF16 before coding.
Its result is widened to float64. The extra precision of the input is lost.
`compare` reports maximum absolute error, RMSE and relative L2 in float64.
Relative L2 is `None` for an all-zero reference. `same_native_bytes` compares
width and native-endian C-order bytes, including the sign of zero.

These are small deterministic examples from
[the local tests](../tests/test_sdk_science.py) using the Python codec at the
default anchor, with no external observations. Input bytes are the selected
array's `nbytes`. FQ bytes include the archive directory. Neither column
measures the original container or any metadata saved separately.

| Selection | Array bytes | FQ bytes | RMSE | Additional check |
| --- | ---: | ---: | ---: | --- |
| HDF5 16 × 8 float64 trace | 1,024 | 3,576 | 0 | Channel means unchanged |
| Zarr 32 × 32 float32 tile | 4,096 | 3,073 | 0.070662 | Peak 1.49808 → 1.48038 |
| FITS 17 × 17 float32 image | 1,156 | 3,709 | 0 | Circular aperture sum 23.24964 unchanged |
| NetCDF 40 × 32 float64 variable | 10,240 | 3,207 | 0.078812 | Largest change across site means 0.084009 |
| Constructed 32 × 32 float64 matrix | 8,192 | 3,077 | 0.005958 | Weighted trace 2 → 1.987018 |

The matrix example measures an algebraic diagnostic. For a real matrix
`P`, metric `S` and reconstruction `Q`, Cauchy–Schwarz bounds
`abs(trace((Q-P) @ S))` by `norm(Q-P, "fro") * norm(S, "fro")`.
The reconstructed asymmetry `norm(Q-Q.T, "fro")` is about 0.26309 here.
The encoder enforces neither symmetry nor trace, positivity or scientific
accuracy. No PySCF calculation was run.

```python
import numpy as np
from fuguequant import science as sci

x = np.arange(32, dtype=np.float64)
u, v = np.cos(0.25 * x), np.sin(0.35 * x)
S = np.eye(32) + 0.02 * np.outer(v, v)
P = 2 * np.outer(u, u) / (u @ S @ u)
Q = sci.decode(sci.encode(P, format="pyscf"))
print(np.trace(P @ S), np.trace(Q @ S), np.linalg.norm(Q - Q.T))
```

Run `python -B -m unittest -v tests.test_sdk_science` to check local
interoperability. Missing optional file readers skip their own tests.

## 中文要点

接口一次选择一个有限、实数、非空的 float32 或 float64 数组。HDF5 使用相对
数据集路径，Zarr 可选组内数组，FITS 用 `hdu` 选择未缩放的二维浮点图像，
xarray 和 NetCDF 用 `key` 指定变量。PySCF 接口只接收调用者选好的二维实矩阵。
文件输出必须使用新路径。默认逻辑数组上限为 64 MiB，运算和第三方库可能使用
额外内存。调用者需自行保留单位、坐标、掩码、天文头、轨道基组等上下文。

表中比较的是原数组字节与含目录的 FQ 文件总字节。小于 1,024 个元素的两例
保留了标准化字节序后的数值位型，但包比数组大。达到 1,024 个元素时使用有损
编码，返回 float64 也不能恢复先前舍去的精度。矩阵例为人工构造，未运行 PySCF。
重建后加权迹与对称性都发生变化，不能把逐元素误差当作下游物理量的保证。
