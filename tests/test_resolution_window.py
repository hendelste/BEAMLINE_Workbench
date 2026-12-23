"""Spectral integration checks independent of a particular RML."""
import math
import unittest

import numpy as np

from beamline_core.resolution_window import extend, point_energies


class ResolutionWindowTests(unittest.TestCase):
    def spectrum(self, wing=0, size=8192, sigma=1.4):
        u = (np.arange(size)+.5)/size
        energies, bandwidth = point_energies(u, 3000., wing)
        hits = np.zeros((size, 4))
        hits[:, 2] = energies
        hits[:, 3] = np.exp(-.5*((energies-3000.)/sigma)**2)*bandwidth/size
        return hits

    def test_disjoint_intervals_and_integral(self):
        u = (np.arange(10000)+.5)/10000
        total = 0.
        for wing in (0, 1, 2, 4):
            energies, bandwidth = point_energies(u, 3000., wing)
            lower = 0 if not wing else wing*1.5
            upper = wing*3 if wing else 1.5
            self.assertTrue(np.all(np.abs(energies-3000.) < upper))
            self.assertTrue(np.all(np.abs(energies-3000.) >= lower))
            total += bandwidth
        self.assertAlmostEqual(total, 24.)

    def test_wide_line_fixed_flux_and_independent_passes(self):
        parts = [self.spectrum(size=n) for n in (8192, 16384)]
        for block in parts:
            block[:, 3] *= len(block)/24576
        center = np.concatenate(parts)
        reference = center.copy()
        power, fraction, extra, delta = extend(
            center, 3000., [(len(x),len(x)) for x in parts],
            lambda wing, index, n: self.spectrum(wing,n),
            (10., 10000.), lambda: None)
        self.assertEqual(fraction,.002)
        self.assertEqual(extra,24576)
        np.testing.assert_array_equal(center, reference)
        self.assertAlmostEqual(power, 3000/(2.355*1.4), delta=25)
        self.assertLess(delta,.02)

    def test_narrow_line_bounds_sparse_and_deadline(self):
        for data, bounds, expired, available in [
                (self.spectrum(sigma=.25), (10., 10000.), False, True),
                (self.spectrum(), (2998., 3002.), False, False),
                (self.spectrum(size=40), (10., 10000.), False, False),
                (self.spectrum(), (10., 10000.), True, False)]:
            power, fraction, extra, _ = extend(
                data, 3000., [(len(data),len(data))], self.fail,
                bounds, lambda: None, expired=lambda: expired)
            self.assertEqual(math.isfinite(power), available)
            self.assertEqual((fraction, extra), (.001, 0))

    def test_flat_spectrum_has_no_invented_half_maximum(self):
        data = self.spectrum(sigma=math.inf)
        power, fraction, extra, _ = extend(
            data, 3000., [(len(data),len(data))],
            lambda wing, index, n: self.spectrum(wing,n,math.inf),
            (10., 10000.), lambda: None)
        self.assertTrue(math.isnan(power))
        self.assertEqual(fraction,.008)
        self.assertEqual(extra,3*len(data))
