"""Tiny numerical I/O fixtures. No external datasets or PySCF computation."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant import science as sci


def _available(*names):
    return all(find_spec(name) for name in names)


def tile():
    y, x = np.mgrid[0:32, 0:32]
    return (np.cos(x / 8) - 0.5 * np.sin(y / 5)).astype(np.float32)


def stations():
    t, i = np.mgrid[0:40, 0:32]
    return np.sin(t / 5) + i / 100


def synthetic_matrices():
    # A constructed rank-one matrix and a positive definite metric.
    x = np.arange(32, dtype=np.float64)
    u = np.cos(0.25 * x)
    v = np.sin(0.35 * x)
    s = np.eye(32) + 0.02 * np.outer(v, v)
    return 2 * np.outer(u, u) / (u @ s @ u), s


class ScienceIO(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "work" / "hf-next"
        base.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_raw_boundary_and_error_accounting(self):
        a = np.arange(1023, dtype=">f8") / 7
        a[0] = -0.0
        payload = sci.encode(a, format="numpy")
        self.assertEqual(payload, fq.encode(a))
        restored = sci.decode(payload)
        self.assertTrue(sci.compare(a, restored)["same_native_bytes"])
        zero = sci.compare(np.array([0.0]), np.array([-0.0]))
        self.assertIsNone(zero["relative_l2"])
        self.assertFalse(zero["same_native_bytes"])
        self.assertEqual(zero["rmse"], 0.0)
        info = sci.compare(np.array([3.0, 4.0]), np.array([0.0, 0.0]))
        self.assertEqual(info["relative_l2"], 1.0)
        self.assertAlmostEqual(info["rmse"], (25 / 2) ** 0.5)
        self.assertEqual(info["max_abs"], 4.0)
        json.dumps(info, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            sci.decode(payload, max_bytes=a.nbytes - 1)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            sci.decode(payload, expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            sci.encode(a, format="numpy", budget=1)
        with self.assertRaises(ValueError):
            sci.decode(fq.dumps({"other": a}))

    def test_rejections(self):
        for a in (
            np.zeros(0),
            np.array([2]),
            np.array([1j]),
            np.array([float("nan")]),
            np.array([float("inf")]),
            np.ma.array([1.0], mask=[True]),
        ):
            with self.subTest(dtype=a.dtype), self.assertRaises(ValueError):
                sci.encode(a, format="numpy")
        with self.assertRaisesRegex(ValueError, "matrix"):
            sci.encode(np.ones((2, 3, 4)), format="pyscf")
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            sci.compare(np.ones(3), np.ones((1, 3)))
        with self.assertRaises(ValueError):
            sci.encode(tile(), format="numpy", max_bytes=False)
        path = self.root / "old.h5"
        path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            sci.write_array(tile(), path, format="hdf5", key="sample")
        self.assertEqual(path.read_bytes(), b"keep")

    def test_pyscf_matrix_contract_on_synthetic_trace(self):
        p, s = synthetic_matrices()
        payload = sci.encode(p, format="pyscf")
        with fq.Reader(payload) as reader:
            self.assertEqual(reader.layout.by["array.f64"][0], "F32")
        q = sci.write_array(sci.decode(payload), format="pyscf")
        self.assertEqual(q.dtype, np.dtype("float64"))
        self.assertFalse(sci.compare(p, q)["same_native_bytes"])
        self.assertAlmostEqual(float(np.trace(p @ s)), 2.0)
        self.assertLessEqual(
            abs(np.trace((q - p) @ s)),
            np.linalg.norm(q - p) * np.linalg.norm(s) + 1e-12,
        )
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            sci.decode(payload, max_bytes=p.nbytes - 1)

    @unittest.skipUnless(_available("h5py"), "install h5py")
    def test_hdf5_named_sensor_channel(self):
        import h5py

        a = np.linspace(-1, 1, 128, dtype=">f8").reshape(16, 8)
        source = self.root / "channels.h5"
        with h5py.File(source, "w") as f:
            f.create_dataset("run/signal", data=a).attrs["units"] = "V"
            f["other"] = np.zeros(4)
            f["soft"] = h5py.SoftLink("/run/signal")
        payload = sci.encode(source, format="hdf5", key="run/signal")
        with h5py.File(source, "r") as f:
            self.assertEqual(payload, sci.encode(f["run/signal"], format="hdf5"))
        with self.assertRaisesRegex(ValueError, "internal"):
            sci.read_array(source, format="hdf5", key="soft")
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            sci.read_array(source, format="hdf5", key="run/signal", max_bytes=32)
        recovered = self.root / "recovered.h5"
        sci.write_array(sci.decode(payload), recovered, format="hdf5", key="voltage")
        with h5py.File(recovered, "r") as f:
            self.assertEqual(list(f), ["voltage"])
            self.assertFalse(f["voltage"].attrs)
            np.testing.assert_array_equal(f["voltage"][:].mean(axis=0), a.mean(axis=0))

    @unittest.skipUnless(_available("zarr"), "install zarr 3")
    def test_zarr_grouped_tile_and_root(self):
        import zarr

        a = tile()
        source = self.root / "map.zarr"
        zarr.create_array(store=source, name="slice/tile", data=a, chunks=(8, 8))
        payload = sci.encode(source, format="zarr", key="slice/tile")
        raw = zarr.open_array(store=source, path="slice/tile", mode="r")
        self.assertEqual(payload, sci.encode(raw, format="zarr"))
        restored = sci.decode(payload)
        self.assertGreater(sci.compare(a, restored)["max_abs"], 0)
        output = self.root / "result.zarr"
        sci.write_array(restored, output, format="zarr")
        np.testing.assert_array_equal(zarr.open_array(store=output, mode="r")[:], restored)
        with self.assertRaises(FileExistsError):
            sci.write_array(restored, output, format="zarr")
        with self.assertRaises(ValueError):
            sci.write_array(a, self.root / "bad", format="zarr", key="../escape")
        self.assertFalse((self.root / "bad").exists())

    @unittest.skipUnless(_available("astropy"), "install astropy")
    def test_fits_extension_image_and_aperture(self):
        from astropy.io import fits

        y, x = np.mgrid[-8:9, -8:9]
        a = np.exp(-(x**2 + y**2) / 9).astype(np.float32)
        source = self.root / "source.fits"
        ext = fits.ImageHDU(a, name="IMAGE")
        ext.header["BUNIT"] = "count"
        fits.HDUList([fits.PrimaryHDU(), ext]).writeto(source)
        with self.assertRaises(ValueError):
            sci.read_array(source, format="fits")
        payload = sci.encode(source, format="fits", hdu=1)
        output = self.root / "restored.fits"
        sci.write_array(sci.decode(payload), output, format="fits")
        mask = x**2 + y**2 <= 16
        with fits.open(output) as hdus:
            self.assertNotIn("BUNIT", hdus[0].header)
            self.assertEqual(
                a[mask].sum(dtype=np.float64), hdus[0].data[mask].sum(dtype=np.float64)
            )
        with self.assertRaisesRegex(ValueError, "2D"):
            sci.write_array(np.ones(5), self.root / "bad.fits", format="fits")
        self.assertFalse((self.root / "bad.fits").exists())

    @unittest.skipUnless(_available("xarray", "h5netcdf", "h5py", "scipy"), "install science extra")
    def test_xarray_netcdf4_to_netcdf3_variable(self):
        import xarray as xr

        a = stations()
        ds = xr.Dataset(
            {"signal": (("time", "site"), a), "other": ("site", np.zeros(32))},
            coords={"time": np.arange(40) * 10},
        )
        ds["signal"].attrs["units"] = "V"
        path = self.root / "observations.nc"
        ds.to_netcdf(path, engine="h5netcdf")
        payload = sci.encode(path, format="netcdf", key="signal")
        self.assertEqual(payload, sci.encode(ds, format="xarray", key="signal"))
        restored = sci.decode(payload)
        fresh = sci.write_array(restored, format="xarray", key="approx", dims=("t", "station"))
        self.assertFalse(fresh.coords)
        self.assertFalse(fresh["approx"].attrs)
        self.assertEqual(fresh["approx"].dims, ("t", "station"))
        dest = self.root / "approx.nc"
        sci.write_array(restored, dest, format="netcdf", key="approx", dims=("t", "station"))
        np.testing.assert_array_equal(sci.read_array(dest, format="netcdf", key="approx"), restored)
        np.testing.assert_array_equal(fresh["approx"].mean(dim="t").values, restored.mean(axis=0))
        ds["signal"].attrs["missing_value"] = a[0, 0]
        with self.assertRaisesRegex(ValueError, "missing"):
            sci.read_array(ds, format="xarray", key="signal")
