"""Physical grid preflight is opt-in on write and mandatory on new queries."""
import unittest

import numpy as np

import fqsci
from fqsci import scaled
from fqsci.grid_queries import gradient_at
from fqsci.combined import gradient_laplacian_at
from fqsci.query import take


class Preflight(unittest.TestCase):
    policies = ("full", "checked", "selected")

    def test_legacy_scale(self):
        x = np.arange(1., 6.)
        with np.errstate(all="ignore"):
            old = fqsci.dumps(x, mode="dirichlet", spacing=[1.5e160])
            decoded = fqsci.loads(old).values
        np.testing.assert_array_equal(decoded, np.zeros(5))
        with self.assertRaises(ValueError):
            scaled.loads(old)
        for validation in self.policies:
            for func in (gradient_at, gradient_laplacian_at, take):
                with self.assertRaisesRegex(ValueError, "unsafe finite-difference scale"):
                    func(old, [1], validation=validation)

    def test_bad_steps(self):
        x = np.arange(1., 6.)
        for mode in ("orbital", "dirichlet"):
            for steps in ([1.5e160], [True], [1e-162], ["2"], [np.inf], [np.nan],
                          np.ma.array([1.],mask=[True]), [1e150,2.0], [0.], [1e154]):
                with self.assertRaises((TypeError, ValueError)):
                    scaled.dumps(x / np.linalg.norm(x), mode=mode, spacing=steps)

    def test_unit_type(self):
        b = fqsci.dumps(fqsci.Field(np.arange(5.),attrs={
            "dimensions":["x"], "axis_units":{"x":"m"}, "spacing":[2.]}))
        for unit in (np.ma.masked, np.array(["m"]), ["m"], True, 42):
            for f in (gradient_at,gradient_laplacian_at):
                with self.assertRaises((TypeError, ValueError)):
                    f(b, [1],unit=unit)
        for p in self.policies:
            np.testing.assert_array_equal(gradient_at(b,[1],validation=p),gradient_at(b,[1],unit="m"))

    def test_unchanged_valid_archives(self):
        for mode in ("plain","dirichlet","orbital"):
            x = (np.arange(60.) - 4).reshape(6,10)
            if mode=="orbital":
                x /= np.linalg.norm(x)
            h = [1.25, 2.] if mode!="plain" else None
            for level in (16,32,64):
                ref = fqsci.dumps(x,level,mode=mode,spacing=h)
                b = scaled.dumps(x,level,mode=mode,spacing=h)
                self.assertEqual(b,ref)
                data = fqsci.loads(ref).values
                self.assertEqual(scaled.loads(b).values.tobytes(),data.tobytes())
                for p in self.policies:
                    out = take(b,[0, 10, 19],validation=p)
                    np.testing.assert_array_equal(out,data.ravel()[[0,10,19]])
