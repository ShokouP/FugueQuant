"""Small, finite real arrays from local scientific containers.

Only the selected numerical array enters the ordinary FQ signal codec. Coordinates,
units, attributes, masks, container structure and PySCF tags are outside the archive.
"""

from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import numpy as signals
from .archive import Reader
from .layout import need

DEFAULT_MAX_BYTES = 64 << 20


def _check(shape, dtype, max_bytes):
    need(type(max_bytes) is int and max_bytes > 0, "max_bytes must be a positive integer")
    dt = np.dtype(dtype)
    need(dt.kind == "f" and dt.itemsize in (4, 8), "expected real float32 or float64")
    need(
        shape is not None and len(shape) <= 32 and all(x > 0 for x in shape),
        "invalid or empty array",
    )
    need(math.prod(map(int, shape)) * dt.itemsize <= max_bytes, "array exceeds max_bytes")
    return dt.newbyteorder("=")


def _array(value, max_bytes):
    need(
        isinstance(value, (np.ndarray, np.floating))
        and not np.ma.isMaskedArray(value)
        and not hasattr(value, "unit"),
        "provide a plain, unmasked numerical array",
    )
    dt = _check(value.shape, value.dtype, max_bytes)
    out = np.array(value, dtype=dt, order="C", copy=True)
    need(np.isfinite(out).all(), "array contains missing or nonfinite values")
    return out


def _key(key, *, nested=False):
    need(isinstance(key, str) and key and not any(c in key for c in "\\:\0"), "invalid key")
    need(nested or "/" not in key, "expected a single variable name")
    need(
        all(part and part == part.rstrip(" .") for part in key.split("/")),
        "invalid key component",
    )
    return key


def _hdf5(source, key, limit):
    import h5py

    def extract(ds):
        need(isinstance(ds, h5py.Dataset), "expected an HDF5 dataset")
        need(not ds.is_virtual and not ds.external, "external or virtual HDF5 data")
        _check(ds.shape, ds.dtype, limit)
        return _array(ds[()], limit)

    if isinstance(source, h5py.Dataset):
        need(key is None, "omit key for a dataset object")
        return extract(source)
    name = _key(key, nested=True)
    with h5py.File(Path(source), "r") as f:
        obj = f
        for part in name.split("/"):
            need(
                isinstance(obj, h5py.Group)
                and isinstance(obj.get(part, getlink=True), h5py.HardLink),
                "expected an internal HDF5 dataset path",
            )
            obj = obj[part]
        return extract(obj)


def _fits(source, hdu, limit):
    from astropy.io import fits

    need(type(hdu) is int and hdu >= 0, "invalid HDU index")
    with fits.open(
        Path(source),
        mode="readonly",
        memmap=True,
        do_not_scale_image_data=True,
        use_fsspec=False,
        lazy_load_hdus=True,
    ) as hdus:
        image = hdus[hdu]
        hdr = image.header
        need(
            isinstance(image, (fits.PrimaryHDU, fits.ImageHDU))
            and not isinstance(image, fits.CompImageHDU)
            and hdr.get("NAXIS") == 2
            and hdr.get("BITPIX") in (-32, -64)
            and hdr.get("BSCALE", 1) == 1
            and hdr.get("BZERO", 0) == 0,
            "expected an unscaled, uncompressed 2D floating FITS image",
        )
        _check(image.shape, "f4" if hdr["BITPIX"] == -32 else "f8", limit)
        return _array(image.data, limit)


def _variable(dataset, key, limit):
    name = _key(key)
    need(name in dataset.data_vars, "unknown data variable")
    var = dataset[name]
    _check(var.shape, var.dtype, limit)
    attrs = var.attrs
    need(
        attrs.get("scale_factor", 1) == 1 and attrs.get("add_offset", 0) == 0,
        "decode the scaled variable explicitly before using FQ",
    )
    result = _array(var.values, limit)
    for marker in ("_FillValue", "missing_value"):
        if marker in attrs:
            need(not np.isin(result, attrs[marker]).any(), "variable contains missing values")
    return result


def read_array(source, *, format, key=None, hdu=0, max_bytes=DEFAULT_MAX_BYTES):
    """Materialize one local array in native byte order, with a logical size guard."""
    need(format == "fits" or hdu == 0, "hdu applies only to FITS")
    if format in ("numpy", "pyscf", "fits"):
        need(key is None, "this input does not take a key")
    if format in ("numpy", "pyscf"):
        result = _array(source, max_bytes)
        need(format != "pyscf" or result.ndim == 2, "expected a single real PySCF matrix")
        return result
    if format == "hdf5":
        return _hdf5(source, key, max_bytes)
    if format == "zarr":
        import zarr

        if isinstance(source, zarr.Array):
            need(key is None, "omit key for a Zarr array object")
            obj = source
        else:
            path = "" if key is None else _key(key, nested=True)
            obj = zarr.open_array(store=Path(source), path=path, mode="r")
        _check(obj.shape, obj.dtype, max_bytes)
        return _array(obj[...], max_bytes)
    if format == "fits":
        return _fits(source, hdu, max_bytes)
    if format in ("netcdf", "xarray"):
        import xarray as xr

        if format == "xarray":
            need(isinstance(source, xr.Dataset), "expected an xarray.Dataset")
            return _variable(source, key, max_bytes)
        path = Path(source)
        with path.open("rb") as f:
            magic = f.read(8)
        if magic.startswith((b"CDF\x01", b"CDF\x02")):
            engine = "scipy"
        else:
            need(magic == b"\x89HDF\r\n\x1a\n", "expected NetCDF3 or NetCDF4")
            engine = "h5netcdf"
        with xr.open_dataset(
            path, engine=engine, decode_cf=False, create_default_indexes=False, cache=False
        ) as ds:
            return _variable(ds, key, max_bytes)
    raise ValueError("expected numpy, pyscf, hdf5, zarr, fits, xarray or netcdf")


def encode(
    source,
    *,
    format,
    key=None,
    hdu=0,
    budget=None,
    field_cap=None,
    max_bytes=DEFAULT_MAX_BYTES,
    backend=None,
):
    """Read a selected array and return the standard fq.encode bytes."""
    data = read_array(source, format=format, key=key, hdu=hdu, max_bytes=max_bytes)
    return signals.encode(data, budget=budget, field_cap=field_cap, backend=backend)


def decode(payload: bytes, *, max_bytes=DEFAULT_MAX_BYTES, expected_sha256=None, backend=None):
    """Decode a single FQ science signal from bytes. Original metadata is unavailable."""
    need(isinstance(payload, bytes), "expected the bytes returned by encode")
    with Reader(payload) as reader:
        need(len(reader.layout.by) == 1, "expected one scientific array")
        key = next(iter(reader))
        dt, shape, role = reader.layout.by[key]
        marked = key == "array.f64" and dt == "F32" and role and math.prod(shape) >= 1024
        need(marked or (key == "array" and dt in ("F32", "F64")), "unexpected array encoding")
        _check(shape, "f8" if marked or dt == "F64" else "f4", max_bytes)
    result = signals.decode(payload, expected_sha256=expected_sha256, backend=backend)
    need(np.isfinite(result).all(), "nonfinite reconstruction")
    return result


def _dataset(array, key, dims):
    import xarray as xr

    name = _key(key)
    if dims is None:
        dims = tuple(f"dim_{i}" for i in range(array.ndim))
    need(isinstance(dims, (list, tuple)) and len(dims) == array.ndim, "invalid dimensions")
    dims = tuple(_key(d) for d in dims)
    need(len(set(dims)) == len(dims) and name not in dims, "ambiguous dimensions")
    return xr.Dataset({name: (dims, array)})


def write_array(
    array,
    output=None,
    *,
    format,
    key=None,
    dims=None,
    max_bytes=DEFAULT_MAX_BYTES,
):
    """Build a fresh numerical container. Return a Path or an in-memory result."""
    a = _array(array, max_bytes)
    need(format in ("netcdf", "xarray") or dims is None, "dimensions apply to xarray/NetCDF")
    if format in ("numpy", "pyscf", "xarray"):
        need(output is None, "in-memory output needs no path")
        if format == "xarray":
            return _dataset(a, key, dims)
        need(key is None, "unexpected key")
        need(format != "pyscf" or a.ndim == 2, "expected a single real PySCF matrix")
        return a
    need(
        format in ("zarr", "hdf5", "netcdf", "fits") and output is not None,
        "expected a new local output path and supported format",
    )
    path = Path(output)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {path}")
    if format == "zarr":
        import zarr

        name = None if key is None else _key(key, nested=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "array"
            zarr.create_array(
                store=stage,
                name=name,
                data=a,
                zarr_format=3,
                compressors=None,
                config={"write_empty_chunks": True},
            )
            stage.rename(path)
        return path
    stream = path.open("x+b")
    try:
        with stream:
            if format == "hdf5":
                import h5py

                with h5py.File(stream, "w") as f:
                    f.create_dataset(_key(key, nested=True), data=a)
            else:
                if format == "fits":
                    from astropy.io import fits

                    need(key is None and a.ndim == 2, "expected a 2D FITS image without key")
                    buf = BytesIO()
                    fits.PrimaryHDU(a).writeto(buf)
                    raw = buf.getvalue()
                else:
                    ds = _dataset(a, key, dims)
                    raw = ds.to_netcdf(engine="scipy", encoding={key: {"_FillValue": None}})
                need(stream.write(raw) == len(raw), "short container write")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def compare(reference, reconstructed, *, max_bytes=DEFAULT_MAX_BYTES) -> dict:
    """Array errors in float64. Relative L2 is undefined for a zero reference."""
    a, b = (_array(x, max_bytes) for x in (reference, reconstructed))
    need(a.shape == b.shape, "shape mismatch")

    def components(x):
        scale = np.max(np.abs(x))
        return (scale, np.sqrt(np.mean((x / scale) ** 2))) if scale else (0.0, 0.0)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        base = a.astype(np.float64, copy=False)
        delta = base - b.astype(np.float64, copy=False)
        error, error_unit = components(delta)
        scale, base_unit = components(base)
        return {
            "shape": list(a.shape),
            "reference_dtype": a.dtype.name,
            "reconstructed_dtype": b.dtype.name,
            "same_native_bytes": a.dtype == b.dtype and a.tobytes() == b.tobytes(),
            "max_abs": float(error),
            "rmse": float(error * error_unit),
            "relative_l2": float((error / scale) * (error_unit / base_unit)) if scale else None,
        }
