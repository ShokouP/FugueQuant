"""Edge cases at nonzero subnormal spacing factors, tested on decoded data."""
from fractions import Fraction
import unittest

import numpy as np
import fqsci
from fqsci.combined import gradient_laplacian_at, via_tiles_at
from fqsci.grid_queries import gradient_at, laplacian_at
from fqsci.stencils import bind_laplacian, bind_hann_power
from fqsci.windows import open_field


def f(x):
    return Fraction(float(x))


class ExtremeScales(unittest.TestCase):
    def test_uniform_subnormal(self):
        data = fqsci.dumps(fqsci.Field(np.array([0.0, 1e-17, 4e-17])))
        l, c, r = (f(x) for x in fqsci.loads(data).values)
        h = 2e-162
        expected = float((l + r - 2*c) / f(h)**2)
        for strategy in ("full", "checked", "selected"):
            for op in (gradient_laplacian_at, via_tiles_at, laplacian_at):
                out = op(data, [1], spacing=h, validation=strategy)
                lap = out if op == laplacian_at else out[1]
                np.testing.assert_allclose(lap, expected, rtol=4e-15, atol=0)

    def test_unequal_underflow(self):
        grid = np.r_[np.arange(128)*1e-200, 1e125]
        data = fqsci.dumps(fqsci.Field(np.r_[np.zeros(128), 1e300],
            attrs={"dimensions":["x"],"axis_units":{"x":"m"}},aux={"x":grid}))
        vec = fqsci.loads(data).values
        a, b = (f(v) for v in np.diff(grid)[-2:])
        l, c, r = (f(v) for v in vec[-3:])
        ref = float((b*(c-l)/a + a*(r-c)/b) / (a+b))
        self.assertGreater(ref, 0)
        for strategy in ("full", "checked", "selected"):
            for op in (gradient_laplacian_at, via_tiles_at, gradient_at):
                out = op(data, [127], validation=strategy)
                grad = out if op == gradient_at else out[0]
                np.testing.assert_allclose(grad, ref, rtol=2e-15, atol=0)

    def test_nonuniform_mixed(self):
        x = np.r_[0.0, 2e-162, 4e-162, 3.0, 4.0, 6.0, 9.0]
        a = fqsci.dumps(fqsci.Field(np.zeros(7),
            attrs={"dimensions":["x"],"axis_units":{"x":"m"}},aux={"x":x}))
        for step in (1, -1):
            pts = np.arange(1, 6)[::step, None]
            np.testing.assert_array_equal(laplacian_at(a, pts), np.zeros(5))

    def test_stencil_extreme(self):
        data = fqsci.dumps(np.full((3, 3),1e300))
        decoded = fqsci.loads(data).values
        h = 4e161
        ref = float((-4*f(decoded[0,0])+f(decoded[1,0])+f(decoded[0,1])) / f(h)**2)
        with open_field(data) as view:
            result = bind_laplacian(view, slice(0,1), slice(0,1), boundary="zero", spacing=h)()
            np.testing.assert_allclose(result, ref, rtol=3e-15, atol=0)
            with self.assertRaises(TypeError):
                bind_laplacian(view, slice(0,1), slice(0,1), spacing=np.ma.array([2.,2.]), boundary="zero")
        with open_field(fqsci.dumps(np.arange(20.0))) as view:
            with self.assertRaises(TypeError):
                bind_hann_power(view,np.ma.array(1,mask=True),10)
