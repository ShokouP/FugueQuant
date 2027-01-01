"""Offline contract tests. No science datasets, model weights, training or GPU."""

import hashlib
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import fqsci as fs
from fqsci._frame import parse_sidecar, sidecar
from fqsci.operators import TAG, inverse, transform


def reload(a, level=32, **kw):
    p = fs.prepare(a, **kw)
    raw = p.dumps(level=level)
    digest = hashlib.sha256(raw).hexdigest()
    summary, descriptor, residual = fs.inspect(raw, expected_sha256=digest)
    if not (
        len(raw) == p.plan(level)["bytes"] == sum(summary["split"].values())
        and descriptor == p.descriptor
        and residual.size == p.components
    ):
        raise ValueError("unexpected wire layout")
    return fs.loads(raw, expected_sha256=digest)


class Profile(unittest.TestCase):
    def test_constant_and_tail(self):
        for n in (1, 127, 128, 129, 255, 256, 257, 1025):
            for dtype in ("f4", "f8"):
                a = np.full(n, 2.125, dtype)
                np.testing.assert_array_equal(reload(a).values, a)

    def test_masked_nonfinite_payload(self):
        a = np.arange(523, dtype="<f8")
        a.view("<u8")[2] = 0x7FF8000000000007
        a[10], a[11] = np.inf, -np.inf
        mask = np.arange(a.size) % 19 == 1
        x = fs.Field(
            np.ma.array(a, mask=mask),
            {"u": "µm"},
            {"n": np.arange(len(a), dtype="<i4")},
        )
        b = reload(x)
        np.testing.assert_array_equal(np.ma.getmaskarray(b.values), mask)
        sel = (~np.isfinite(a)) | mask
        self.assertEqual(a[sel].tobytes(), b.values.data[sel].tobytes())
        np.testing.assert_array_equal(x.aux["n"], b.aux["n"])
        self.assertEqual(b.attrs, x.attrs)

    def test_complex_order_and_projection(self):
        for dtype in ("<c8", "<c16"):
            a = np.exp(1j * np.arange(279) / 17).astype(dtype)
            a[1] = np.nan + 4j
            z = reload(a, 16).values
            self.assertEqual(z.dtype, a.dtype)
            self.assertEqual(a[1:2].tobytes(), z[1:2].tobytes())
            u = np.delete(a, 1)
            v = np.delete(z, 1)
            delta = np.r_[u.real, u.imag].astype("f8") - np.r_[v.real, v.imag].astype(
                "f8"
            )
            self.assertLess(
                max(abs(q.mean()) for q in np.array_split(delta[:512], 4)), 3e-7
            )
            self.assertLess(abs(delta[512:].mean()), 3e-7)

    def test_cap_and_tiers(self):
        p = fs.prepare(np.sin(np.arange(1231) / 11.0))
        for d in (64, 32, 16):
            info = p.plan(d)
            self.assertFalse(p.plan(d, cap=info["minimum"] - 1)["fits"])
            with self.assertRaises(ValueError):
                p.dumps(d, cap=info["minimum"] - 1)
            for b in (
                info["minimum"],
                info["minimum"] + 1,
                info["bytes"],
                info["maximum"] + 10,
            ):
                plan = p.plan(d, cap=b)
                self.assertTrue(plan["fits"])
                self.assertLessEqual(plan["bytes"], b)
                self.assertEqual(len(p.dumps(d, cap=b)), plan["bytes"])
        for b in (-1, False, 0.5):
            with self.assertRaises(ValueError):
                p.plan(cap=b)
        for d in (128, 0, True, 16.0):
            with self.assertRaises(ValueError):
                p.plan(d)

    def test_wrong_shape_bad_aux(self):
        for x in (
            np.asarray(1.0),
            np.ones((0, 2)),
            np.ones(10, "i4"),
            np.ones(2, "f2"),
            np.full(2, np.nan),
            np.ma.masked_all(3),
            np.array([np.finfo("f8").max]),
        ):
            with self.assertRaises((TypeError, ValueError)):
                fs.prepare(x)
        a = np.ones(64)
        for aux in ({"a": np.array(["a"])}, {"": a}, {"n": np.ma.masked_all(4)}):
            with self.assertRaises((TypeError, ValueError)):
                fs.prepare(fs.Field(a, {}, aux))
        for attrs in ({TAG: {}}, {1: "a"}, {"y": float("inf")}):
            with self.assertRaises(ValueError):
                fs.prepare(fs.Field(a, attrs))

    def test_invalid_data(self):
        p = fs.prepare(
            np.ma.array(np.arange(53, dtype="f4"), mask=[True] + [False] * 52)
        )
        blob = p.dumps()
        with self.assertRaises(ValueError):
            fs.loads(blob, expected_sha256="0" * 64)
        meta, index = parse_sidecar(p.descriptor)
        with self.assertRaises(ValueError):
            fs.reconstruct(p.descriptor, p.residual[:-1])
        with self.assertRaises(ValueError):
            parse_sidecar(p.descriptor + b"X")
        for symbol in ("mask", "bad"):
            q = {k: a.copy() for k, a in index.items()}
            q[symbol][-1] |= 128
            with self.assertRaises(ValueError):
                fs.reconstruct(sidecar(meta, q), p.residual)
        index["scale"][0] = 0
        with self.assertRaises(ValueError):
            fs.reconstruct(sidecar(meta, index), p.residual)

    def test_wet(self):
        x = np.maximum(np.sin(np.arange(301) / 3.0), 0.0)
        y = reload(x, mode="wet").values
        np.testing.assert_array_equal(x > 0, y > 0)
        self.assertTrue((y >= 0).all())
        self.assertAlmostEqual(x.sum(), y.sum(), places=10)
        for z in (np.zeros(10), np.arange(-1.0, 20)):
            with self.assertRaises(ValueError):
                fs.prepare(z, mode="wet")

    def test_rgb(self):
        x = np.arange(3 * 12 * 15, dtype="f4").reshape(12, 15, 3) % 256
        y = reload(np.ma.array(x, mask=x == 0), mode="rgb").values
        np.testing.assert_array_equal(x == 0, y.mask)
        self.assertTrue(np.all((y.compressed() >= 1) & (y.compressed() <= 255)))
        with self.assertRaises(ValueError):
            fs.prepare(x, mode="rgb")

    def test_hermitian(self):
        for shape in ((10, 19), (17, 14), (8, 16), (13, 13)):
            x = np.fft.fft2(np.cos(np.arange(np.prod(shape)).reshape(shape)))
            y = reload(x, mode="hermitian").values
            self.assertLess(float(abs(np.fft.ifft2(y).imag).max()), 1.0e-12)
            x[0, 0] += 1j
            with self.assertRaises(ValueError):
                fs.prepare(x, mode="hermitian")

    @unittest.skipUnless(
        all(find_spec(mod) for mod in ["scipy"]), "optional science dependencies"
    )
    def test_field_equations(self):
        x = np.sin(np.pi * np.arange(1, 10) / 10.0)[:, None] * np.ones((1, 7))
        y = x / np.linalg.norm(x)
        for t, a in [("dirichlet", x), ("orbital", y)]:
            f = transform(a, t, spacing=[0.1, 0.2])
            np.testing.assert_allclose(inverse(f).values, a, atol=1.0e-12)
            z = reload(a, mode=t, spacing=(0.1, 0.2)).values
            self.assertTrue(np.isfinite(z).all())
            if t == "orbital":
                self.assertAlmostEqual(float(np.linalg.norm(z)), 1.0, places=12)
        with self.assertRaises(ValueError):
            fs.prepare(x, mode="orbital", spacing=(0.1, 0.2))
        with self.assertRaises(ValueError):
            fs.prepare(x, mode="dirichlet", spacing=(0.0, 0.2))
        with self.assertRaises(ValueError):
            fs.prepare(x, spacing=(0.1, 0.2))

    def test_vorticity(self):
        i, j = np.mgrid[:13, :16]
        u = np.stack([np.sin(i), np.cos(j)])
        v = reload(u, mode="vorticity").values

        def d(a, k):
            return a.shape[k] * (np.roll(a, -1, k) - np.roll(a, 1, k))

        self.assertLess(float(abs(d(v[0], 1) + d(v[1], 0)).max()), 1.0e-12)
        with self.assertRaises(ValueError):
            fs.prepare(u[::-1], mode="vorticity")

    def test_trajectory(self):
        y = np.arange(120, dtype="f8").reshape(4, 5, 6) / 3
        y[:, :, :3] %= 10
        x = fs.Field(y, {"period": 10.0, "step": 0.15})
        v = reload(x, mode="periodic_steps").values
        self.assertTrue(np.all((v[:, :, :3] >= 0.0) & (v[:, :, :3] < 10.0)))
        np.testing.assert_allclose(
            inverse(transform(x, "periodic_steps")).values, y, atol=1.0e-12
        )
        z = reload(y[:, :, :3], mode="conformers").values
        np.testing.assert_array_equal(z[0], y[0, :, :3])

    @unittest.skipUnless(
        all(find_spec(mod) for mod in ["scipy"]), "optional science dependencies"
    )
    def test_symmetric_csr(self):
        from scipy.sparse import csr_matrix, diags

        x = diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(89, 89)).tocsr()
        x.sort_indices()
        y = reload(x, mode="symmetric").values
        self.assertEqual((y - y.T).nnz, 0)
        np.testing.assert_array_equal(y.diagonal(), x.diagonal())
        np.testing.assert_array_equal(y.indices, x.indices)
        np.testing.assert_array_equal(y.indptr, x.indptr)
        with self.assertRaises(ValueError):
            fs.prepare(x[1:, 1:] + diags([1.0], [1], shape=(88, 88)), mode="symmetric")
        for idx in ([1, 0], [0, 0]):
            bad = csr_matrix((np.ones(2), idx, [0, 2]), shape=(1, 2))
            with self.assertRaises(ValueError):
                fs.prepare(bad)

    @unittest.skipUnless(
        all(find_spec(mod) for mod in ["h5py", "h5netcdf", "zarr"]),
        "optional science dependencies",
    )
    def test_grid_io(self):
        from fqsci.formats import read_grid, write_grid

        x = fs.Field(
            np.arange(20.0).reshape(4, 5),
            {"unit": "K", "dimensions": ["t", "x"]},
            {"t": np.arange(4, dtype="i4"), "x": np.linspace(-1.0, 1.0, 5)},
        )
        a = reload(x)
        with tempfile.TemporaryDirectory() as d:
            for name in ("hdf5", "zarr", "netcdf"):
                path = Path(d) / name
                write_grid(a, path, format=name)
                b = read_grid(path, format=name)
                np.testing.assert_array_equal(a.values, b.values)
                for k in x.aux:
                    np.testing.assert_array_equal(x.aux[k], b.aux[k])
                self.assertEqual(a.attrs, b.attrs)
                with self.assertRaises(FileExistsError):
                    write_grid(a, path, format=name)

    @unittest.skipUnless(
        all(find_spec(mod) for mod in ["astropy"]), "optional science dependencies"
    )
    def test_celestial(self):
        from astropy.io import fits
        from astropy.wcs import WCS

        from fqsci.formats import from_fits, sky_coordinates, to_fits

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "input.fits"
            dst = Path(d) / "output.fits"
            w = WCS(naxis=2)
            w.wcs.crpix = [8.0, 11.0]
            w.wcs.crval = [34.0, -16.0]
            w.wcs.cdelt = [-0.04, 0.04]
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            fits.writeto(
                src, np.arange(16 * 24, dtype="f4").reshape(16, 24), w.to_header()
            )
            field = reload(from_fits(src))
            to_fits(field, dst)
            again = from_fits(dst)
            xy = np.array([[0.0, 0.0], [1.0, 5.0], [6.1, 2.1], [23.0, 15.0]])
            np.testing.assert_allclose(
                sky_coordinates(again, xy),
                w.all_pix2world(xy, 0),
                rtol=0.0,
                atol=1.0e-11,
            )
            np.testing.assert_array_equal(field.values, again.values)
            with self.assertRaises(FileExistsError):
                to_fits(field, dst)

    @unittest.skipUnless(find_spec("astropy"), "optional FITS dependency")
    def test_spectrum_product(self):
        from astropy.io import fits

        from fqsci.formats import from_spectrum, to_spectrum

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "spectrum.fits"
            out = Path(d) / "measured.fits"
            w = np.linspace(3.5, 3.8, 111, dtype="f4")
            cols = [
                fits.Column(name=k, format="E", array=t)
                for k, t in (
                    ("flux", np.cos(w)),
                    ("loglam", w),
                    ("ivar", (np.arange(len(w)) % 8 != 0).astype("f4")),
                )
            ]
            fits.BinTableHDU.from_columns(cols, name="COADD").writeto(p)
            q = reload(from_spectrum(p))
            to_spectrum(q, out)
            with fits.open(out, memmap=False) as obj:
                rows = obj["FLUX"].data
                np.testing.assert_array_equal(rows["valid"], np.arange(len(w)) % 8 != 0)
                np.testing.assert_array_equal(rows["loglam"], w)
                np.testing.assert_array_equal(rows["flux"], q.values.data)

    @unittest.skipUnless(
        find_spec("tifffile") and find_spec("PIL"), "optional GeoTIFF dependencies"
    )
    def test_raster_product(self):
        import tifffile

        from fqsci.formats import from_geotiff, to_geotiff

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.tif"
            q = Path(d) / "output.tif"
            img = (np.arange(16 * 19 * 3) % 251).astype("u1").reshape(16, 19, 3)
            keys = (1, 1, 0, 1, 1025, 0, 1, 1)
            tags = [
                (33550, "d", 3, (1.0, 1.0, 0.0), False),
                (33922, "d", 6, (0.0, 0.0, 0.0, 120.0, 20.0, 0.0), False),
                (34735, "H", 8, keys, False),
                (42113, "s", 0, "0", False),
            ]
            tifffile.imwrite(p, img, photometric="rgb", metadata=None, extratags=tags)
            v = reload(from_geotiff(p), mode="rgb")
            to_geotiff(v, q)
            with tifffile.TiffFile(q) as out:
                values = out.asarray()
                np.testing.assert_array_equal(np.isnan(values), img == 0)
                np.testing.assert_array_equal(values[img > 0], v.values.data[img > 0])
                self.assertEqual(tuple(out.pages[0].tags[34735].value), keys)

    @unittest.skipUnless(find_spec("onnx"), "optional ONNX dependency")
    def test_small_graph(self):
        import onnx
        from onnx import helper as h

        from fqsci.network import from_onnx, to_onnx

        x = h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 17])
        z = h.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 17])
        bias = onnx.numpy_helper.from_array(np.arange(17, dtype="f4"), name="b")
        node = h.make_node("Add", ["x", "b"], ["z"])
        graph = h.make_graph([node], "toy", [x], [z], [bias])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.onnx"
            q = Path(d) / "output.onnx"
            onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 15)]), p)
            field = reload(from_onnx(p))
            to_onnx(field, q)
            np.testing.assert_array_equal(field.values, from_onnx(q).values)
            with self.assertRaises(FileExistsError):
                to_onnx(field, q)


if __name__ == "__main__":
    unittest.main()
