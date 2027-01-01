"""Independent sky and spectrum references. No external sample data."""

from __future__ import annotations

import math
import unittest

import numpy as np

import fqsci
from fqsci.photometry import aperture, line_redshift


class PhotometryTests(unittest.TestCase):
    def test_integer_discs(self):
        rng = np.random.default_rng(7265)
        for shape, dtype, d in (((23, 27), "f4", 16), ((25, 22), "f8", 32), ((31, 41), "f4", 64)):
            blob = fqsci.dumps(
                fqsci.Field(rng.normal(size=shape).astype(dtype), {"unit": "count"}), d
            )
            a = fqsci.loads(blob).values
            y, x = np.indices(shape)
            for radius, ring in ((0, None), (2.75, (4.2, 7)), (4, (5, 7.5))):
                points = np.array([[[10, 11], [9, 8]], [[8, 12], [10, 11]]])
                expected = []
                for cy, cx in points.reshape(-1, 2):
                    r = np.hypot(x - cx, y - cy)
                    pixels = a[r <= radius]
                    z = math.fsum(pixels)
                    if ring:
                        sky = a[(r >= ring[0]) & (r <= ring[1])]
                        z -= len(pixels) * math.fsum(sky) / len(sky)
                    expected.append(z)
                full = aperture(blob, points, radius, background=ring, unit="count")
                direct = aperture(blob, points, radius, background=ring, validation="selected")
                self.assertEqual(full.shape, (2, 2))
                self.assertEqual(full.dtype, np.dtype("f8"))
                self.assertEqual(full.tobytes(), direct.tobytes())
                np.testing.assert_allclose(full.ravel(), expected, rtol=1e-13, atol=1e-13)

    def test_large_batch_and_scalar(self):
        a = np.arange(49, dtype="f4").reshape(7, 7)
        b = fqsci.dumps(a)
        pts = np.tile([3, 3], (16000, 1))
        r = aperture(b, pts, 3)
        self.assertEqual(r.tobytes(), aperture(b, pts, 3, validation="selected").tobytes())
        q = aperture(b, [3, 3], 0)
        self.assertEqual(q.shape, ())
        self.assertEqual(q.item(), fqsci.loads(b).values[3, 3])
        self.assertEqual(aperture(b, np.empty((0, 2), int), 1).shape, (0,))

    def test_field_contracts(self):
        img = np.ones((24, 25), "f8")
        cloud = img.copy()
        cloud[2, 2] = 0
        xs = fqsci.dumps(cloud, mode="wet")
        info = {}
        self.assertEqual(aperture(xs, [2, 2], 0, validation="selected", report=info).item(), 0)
        self.assertEqual(info["reason"], "transform")
        for z in (np.ma.array(img, mask=cloud == 0), np.where(cloud, img, np.nan)):
            b = fqsci.dumps(z)
            y = aperture(b, [[2, 2], [7, 7]], 1, validation="selected", report=info)
            self.assertEqual(info["route"], "full")
            self.assertTrue(np.isnan(y[0]))
            self.assertAlmostEqual(y[1], 5)
        b = fqsci.dumps(img)
        with self.assertRaises(ValueError):
            aperture(b, [6, 6], 1, unit="electrons")
        for radius, ring in ((-1, None), (3, (3, 5)), (1, (2.9, 2.99)), (np.inf, None)):
            with self.assertRaises(ValueError):
                aperture(b, [6, 6], radius, background=ring)
        with self.assertRaises(IndexError):
            aperture(b, [0, 5], 2)
        with self.assertRaises(TypeError):
            aperture(b, [1.5, 2], 0)
        with self.assertRaises(TypeError):
            aperture(fqsci.dumps(img.astype("c8")), [2, 2], 0)

    def test_irregular_line(self):
        u = np.linspace(-1, 1, 137)
        wave = 535.0 + 24 * u + u**3
        a = 8 + 50 * np.exp(-((wave - 535.2) ** 2) / 1.8)
        for log in (False, True):
            for d in (16, 32, 64):
                w0 = np.log10(wave) if log else wave
                units = "log10(nm)" if log else "nm"
                z = fqsci.dumps(fqsci.Field(a, {"axis_units": {"wl": units}}, {"wl": w0}), d)
                q = {
                    "rest": 530.0,
                    "seed": 5 / 530,
                    "half_width": 6.02,
                    "background": (14.0, 21.4),
                    "axis": "wl",
                    "log10": log,
                    "wavelength_unit": "nm",
                }
                f = fqsci.loads(z)
                w = 10.0**w0 if log else w0
                off = [i for i, x in enumerate(w) if 14 <= abs(x - 535) <= 21.4]
                on = [i for i, x in enumerate(w) if abs(x - 535) <= 6.02]
                bg = np.median(f.values[off])
                pos = [(i, max(0.0, f.values[i] - bg) * (w[i + 1] - w[i - 1]) / 2) for i in on]
                centroid = math.fsum(w[i] * v for i, v in pos) / math.fsum(v for i, v in pos)
                v = line_redshift(z, **q)
                self.assertEqual(v.hex(), line_redshift(z, **q, validation="selected").hex())
                self.assertAlmostEqual(v, centroid / 530 - 1, places=14)
                with self.assertRaises(ValueError):
                    line_redshift(z, **dict(q, wavelength_unit="m"))

    def test_line_boundaries(self):
        def spec(x, y):
            return fqsci.dumps(fqsci.Field(y, aux={"w": x}))

        w = np.linspace(480, 520, 81)
        a = np.ones_like(w)
        par = {"rest": 500.0, "seed": 0, "half_width": 2, "background": (7, 12), "axis": "w"}
        self.assertTrue(np.isnan(line_redshift(spec(w, a), **par)))
        a[40] = 9
        a[39] = np.nan
        info = {}
        b = spec(w, a)
        u = line_redshift(b, **par, validation="selected", report=info)
        self.assertEqual(info["reason"], "nonfinite")
        self.assertEqual(u, line_redshift(b, **par))
        for k in (
            {"rest": 0},
            {"seed": -1},
            {"axis": "not_present"},
            {"half_width": 0.01},
            {"background": (1, 6)},
        ):
            with self.assertRaises(ValueError):
                line_redshift(b, **dict(par, **k))
        for x in (w[::-1], w * 0, w[:70]):
            with self.assertRaises(ValueError):
                line_redshift(spec(x, a), **par, validation="selected")
