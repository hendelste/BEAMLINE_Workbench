"""Numerical checks for the photon-weighted connected FWHM."""
import math
import unittest

import numpy as np

from beamline_core.widths import _point_width


class WidthTests(unittest.TestCase):
    def test_gaussian_shift_scale_and_tail(self):
        x = np.linspace(-8., 8., 40001)
        w = np.exp(-x*x/2.)
        value = _point_width(x, w)
        self.assertAlmostEqual(value, math.sqrt(8*math.log(2)), delta=.055)
        self.assertAlmostEqual(_point_width(3000.+x*.001, 10*w), value*.001, delta=.00001)
        self.assertAlmostEqual(_point_width(np.r_[x, 1.e6], np.r_[w, .00001]), value, delta=.01)

    def test_separated_lobes_do_not_span_valley(self):
        x = np.linspace(-9., 9., 60001)
        w = np.exp(-.5*(x-3.)**2) + .65*np.exp(-.5*(x+3.)**2)
        self.assertAlmostEqual(_point_width(x, w), 2.355, delta=.12)

    def test_window_does_not_invent_spectral_crossings(self):
        x = np.linspace(0., 4., 12000)
        self.assertTrue(math.isnan(_point_width(x, np.exp(-.5*x*x))))
        self.assertTrue(math.isnan(_point_width(x, np.ones_like(x))))
        self.assertAlmostEqual(_point_width(x, np.ones_like(x), pad_empty_edges=True), 4., delta=.005)

    def test_degenerate_or_too_few_effective_samples(self):
        x = np.arange(1000.)
        for values, weights in [(x, x*0), (x*0, x), (x, np.r_[1000., x[1:]*0+1])]:
            self.assertTrue(math.isnan(_point_width(values, weights)))
