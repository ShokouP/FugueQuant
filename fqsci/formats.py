"""Small standalone array products. Optional backends are imported on demand.

These functions create a new science product. They do not rewrite a source
container, copy unrelated HDUs or claim to preserve the whole input file.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np

from ._frame import MAX_COUNT, Field, checked_shape


def _new(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    return path


def _cast_float(x):
    a = np.asarray(x)
    checked_shape(a.shape)
    if a.dtype.kind == "f" and a.dtype.itemsize in (4, 8):
        return np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    if a.dtype.kind in "ui" and a.dtype.itemsize <= 4:
        return a.astype("<f4" if a.dtype.itemsize <= 2 else "<f8")
    raise TypeError("convert calibrated data to floating point first")


def from_fits(path, *, hdu=0, unit=None):
    """Extract a bounded real sky image and a WCS product including lookup HDUs."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(path, memmap=False) as hdus:
        src = hdus[hdu]
        shape = checked_shape(src.shape)
        if len(shape) != 2:
            raise ValueError("only 2-D FITS images")
        w = WCS(src.header, hdus)
        if not w.has_celestial or w.pixel_n_dim != 2 or w.world_n_dim != 2:
            raise ValueError("expected a celestial WCS")
        buf = BytesIO()
        with w.to_fits(relax=True) as wh:
            wh.writeto(buf)
        attrs = {
            "unit": str(unit or src.header.get("BUNIT", "count")),
            "dimensions": ["y", "x"],
            "profile": "fits-celestial",
        }
        return Field(
            _cast_float(src.data),
            attrs,
            {"wcs_fits": np.frombuffer(buf.getvalue(), dtype="u1").copy()},
        )


def _image_hdus(field):
    from astropy.io import fits

    if (field.attrs or {}).get("profile") != "fits-celestial" or set(
        field.aux or {}
    ) != {"wcs_fits"}:
        raise ValueError("requires FITS celestial profile")
    a = _cast_float(field.values)
    if a.ndim != 2 or np.ma.isMaskedArray(field.values):
        raise TypeError("a plain 2-D real array with optional NaN values is required")
    wh = fits.open(BytesIO(field.aux["wcs_fits"].tobytes()), memmap=False)
    wh[0].data = a.copy()
    wh[0].header["BUNIT"] = field.attrs["unit"]
    return wh


def sky_coordinates(field, xy):
    """Pixel origin is zero. xy columns are x then y, unlike ndarray indexing."""
    from astropy.wcs import WCS

    with _image_hdus(field) as wh:
        w = WCS(wh[0].header, wh)
        return w.all_pix2world(np.asarray(xy, dtype="f8"), 0)


def to_fits(field, path):
    output = _new(path)
    with _image_hdus(field) as wh:
        wh.writeto(output, overwrite=False, checksum=True)
    return output


def from_spectrum(path, *, hdu="COADD"):
    """SDSS COADD flux with exact log wavelength and validity from inverse variance.

    This intentionally exports no model, line catalogue, noise model or fit.
    """
    from astropy.io import fits

    with fits.open(path, memmap=False) as f:
        table = f[hdu]
        if not 0 < table.header["NAXIS2"] <= MAX_COUNT:
            raise ValueError("spectrum outside profile")
        flux = _cast_float(table.data["flux"])
        loglam = _cast_float(table.data["loglam"])
        good = np.isfinite(table.data["ivar"]) & (table.data["ivar"] > 0)
        if not np.isfinite(loglam).all() or not np.all(np.diff(loglam) > 0.0):
            raise ValueError("invalid wavelength axis")
        return Field(
            np.ma.array(flux, mask=~good),
            {
                "unit": str(f[0].header.get("BUNIT", "native flux density")),
                "dimensions": ["loglam"],
                "profile": "coadd-flux",
                "axis_units": {"loglam": "log10(Angstrom)"},
            },
            {"loglam": loglam},
        )


def to_spectrum(field, path):
    """Export the selected 1-D product and a logical validity column."""
    from astropy.io import fits

    if (field.attrs or {}).get("profile") != "coadd-flux" or set(field.aux or {}) != {
        "loglam"
    }:
        raise ValueError("requires a COADD flux profile")
    x = np.asarray(field.values)
    a = field.aux["loglam"]
    if x.ndim != 1 or x.shape != a.shape:
        raise ValueError("inconsistent spectrum")
    columns = [
        fits.Column(
            name="flux",
            format="E" if x.itemsize == 4 else "D",
            unit=field.attrs["unit"],
            array=x,
        ),
        fits.Column(
            name="loglam",
            format="E" if a.itemsize == 4 else "D",
            unit="log(Angstrom)",
            array=a,
        ),
        fits.Column(
            name="valid",
            format="L",
            array=~np.ma.getmaskarray(field.values) & np.isfinite(x),
        ),
    ]
    dst = _new(path)
    fits.BinTableHDU.from_columns(columns, name="FLUX").writeto(dst, checksum=True)
    return dst


def _validate_axes(field, key):
    if not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", key):
        raise ValueError("use a simple field name")
    values = _cast_float(field.values)
    if np.ma.isMaskedArray(field.values):
        raise TypeError("explicit masks require a separate science profile")
    dims = field.attrs["dimensions"]
    if (
        len(dims) != values.ndim
        or len(set(dims)) != len(dims)
        or key in dims
        or set(dims) != set(field.aux)
        or any(not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", s) for s in dims)
    ):
        raise ValueError("dimensions must have unique coordinate arrays")
    axes = {d: np.asarray(field.aux[d]) for d in dims}
    for length, axis in zip(values.shape, axes.values()):
        if axis.dtype.kind not in "iuf" or axis.shape != (length,):
            raise ValueError(
                "each axis needs a numeric one-dimensional coordinate variable"
            )
    return values, dims, axes


@contextmanager
def _container(path, fmt, write):
    if fmt == "hdf5":
        import h5py

        with h5py.File(path, "x" if write else "r") as handle:
            yield handle
    elif fmt == "netcdf":
        import h5netcdf

        with h5netcdf.File(path, "w" if write else "r") as handle:
            yield handle
    elif fmt == "zarr":
        import zarr

        root = zarr.open_group(str(path), mode="w-" if write else "r", zarr_format=2)
        yield root
    else:
        raise ValueError("use hdf5, netcdf or zarr")


def write_grid(field, path, *, format, key="values"):
    """Export a physical rectilinear grid with native coordinate arrays and units."""
    values, dims, axes = _validate_axes(field, key)
    output = _new(path)
    text = json.dumps(field.attrs, ensure_ascii=False, allow_nan=False, sort_keys=True)
    with _container(output, format, True) as f:
        f.attrs["fqsci_attrs"] = text
        if format == "netcdf":
            f.dimensions = dict(zip(dims, values.shape))
        handles = {}
        for name, a in {**axes, key: values}.items():
            a_dims = dims if name == key else [name]
            if format == "netcdf":
                var = f.create_variable(name, tuple(a_dims), dtype=a.dtype)
                var[:] = a
            elif format == "hdf5":
                var = f.create_dataset(name, data=a)
                if name != key:
                    var.make_scale(name)
                else:
                    for i, dim in enumerate(dims):
                        var.dims[i].label = dim
                        var.dims[i].attach_scale(handles[dim])
            else:
                var = f.create_array(name, data=a, compressor=None)
                var.attrs["_ARRAY_DIMENSIONS"] = a_dims
            var.attrs["units"] = str(
                field.attrs.get("unit", "1")
                if name == key
                else field.attrs.get("axis_units", {}).get(name, "1")
            )
            handles[name] = var
    return output


def read_grid(path, *, format, key="values", dimensions=None, unit=None):
    """Read exported grids, or explicitly name a real variable and 1-D axes."""

    def text(v):
        return v.decode("utf8") if isinstance(v, bytes) else str(v)

    with _container(Path(path), format, False) as f:
        var = f[key]
        checked_shape(var.shape)
        values = _cast_float(var[:])
        if dimensions is None:
            attrs = json.loads(text(f.attrs["fqsci_attrs"]))
            dims = attrs["dimensions"]
            names = dims
        else:
            names = list(dimensions)
            dims = [n.rsplit("/", 1)[-1] for n in names]
            attrs = {
                "unit": unit if unit is not None else text(var.attrs.get("units", "1")),
                "dimensions": dims,
                "axis_units": {
                    dim: text(f[n].attrs.get("units", "1"))
                    for n, dim in zip(names, dims)
                },
            }
        if len(names) != values.ndim or any(
            f[n].shape != (length,) for n, length in zip(names, values.shape)
        ):
            raise ValueError("bad grid coordinate lengths")
        field = Field(
            values, attrs, {dim: np.asarray(f[n][:]) for n, dim in zip(names, dims)}
        )
        _validate_axes(field, key.rsplit("/", 1)[-1])
        return field


def from_geotiff(path):
    """Read an unscaled RGB8 GeoTIFF with scale/tiepoint and GeoKeys, including nodata."""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode != "RGB" or 3 * im.size[0] * im.size[1] > MAX_COUNT:
            raise ValueError("requires a small RGB image")
        tags = im.tag_v2
        if (
            not {33550, 33922, 34735}.issubset(tags)
            or 34264 in tags
            or tags.get(274, 1) != 1
        ):
            raise ValueError("expected north-up tiepoint geometry")
        if tuple(tags.get(258, ())) != (8, 8, 8):
            raise ValueError("only RGB8 input")
        x = np.asarray(im).astype("<f4")
        info = {
            "profile": "geotiff-rgb",
            "unit": "DN",
            "dimensions": ["row", "column", "band"],
            "geokeys": {
                str(k): list(tags[k]) if isinstance(tags[k], tuple) else tags[k]
                for k in [33550, 33922, 34735, 34736, 34737, 42113]
                if k in tags
            },
        }
        if 42113 in tags:
            # Each individual band can be nodata.
            x = np.ma.array(x, mask=x == float(tags[42113]))
        return Field(x, info)


def to_geotiff(field, path):
    """Write a floating RGB product retaining the scale/tiepoint GeoKeys.

    Nodata is represented as NaN in the output to avoid collisions with a
    reconstructed value equal to the original numeric nodata sentinel.
    """
    import tifffile

    if (field.attrs or {}).get("profile") != "geotiff-rgb":
        raise ValueError("requires a GeoTIFF RGB field")
    x = np.ma.filled(field.values, np.nan)
    if x.dtype != np.dtype("float32") or x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("requires float32 HWC RGB")
    tags = []
    for key, payload in field.attrs["geokeys"].items():
        code = int(key)
        if code in (33550, 33922, 34736, 34735):
            v = np.atleast_1d(payload).tolist()
            tags.append((code, "H" if code == 34735 else "d", len(v), tuple(v), False))
        elif code == 34737:
            tags.append((code, "s", 0, payload, False))
        elif code == 42113:
            tags.append((code, "s", 0, "nan", False))
        else:
            raise ValueError("unsupported GeoKey tag")
    out = _new(path)
    tifffile.imwrite(
        out, x, photometric="rgb", metadata=None, extratags=tags, compression=None
    )
    return out
