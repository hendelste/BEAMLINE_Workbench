import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg

from beamline_core.rcwa import repeated_layer_modes, solve_modal_rcwa


class ModalLayerReuseTests(unittest.TestCase):
    def test_only_roundoff_equivalent_patterns_are_grouped(self):
        fractions = np.array([[[0.25 + 0j]], [[0.25 + 2e-15j]], [[0.25 + 3e-13j]],
                              [[0.25 + 0j]]])
        uniform = np.array([-1, -1, -1, 0])

        self.assertEqual(repeated_layer_modes(fractions, uniform), {0: 0, 1: 0})

    def test_repeated_pattern_reuses_modes_across_unequal_thicknesses(self):
        profile = SimpleNamespace(period_nm=416.67)
        harmonics = np.arange(-4, 5)
        width = 0.71
        fill = width * np.sinc(width * harmonics) * np.exp(0.9j * np.pi * harmonics)
        vacuum = (harmonics == 0).astype(complex)
        empty = np.zeros_like(vacuum)
        relief = np.stack((vacuum - fill, fill, empty))
        uniform_layer = np.stack((empty, empty, vacuum))
        fractions = np.stack((relief, uniform_layer, relief))
        orders = np.arange(-2, 3)
        uniform = np.array([-1, 2, -1])
        mesh = dict(orders=orders, difference=orders[:, None] - orders[None, :] + 4,
                    thickness_nm=np.array([2.4, 4.3, 5.2]), materials=('vacuum', 'C', 'Si'),
                    substrate=2, fractions=fractions, uniform_material=uniform)
        indices = [1., 0.9998 + 0.00004j, 0.9997 + 0.00008j]
        args = (profile, mesh, 3000., 1.96, indices)
        expected = solve_modal_rcwa(*args, with_substrate_flux=True)
        mesh['repeated_modes'] = repeated_layer_modes(fractions, uniform)

        with patch.object(linalg, 'eig', wraps=linalg.eig) as eig:
            actual = solve_modal_rcwa(*args, with_substrate_flux=True)
        self.assertEqual(eig.call_count, 2)
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
