import unittest

from beamline_core.local_refinement import neighborhood
from beamline_core.point_analysis import width_warning


class ScientificWorkflows(unittest.TestCase):
    def test_refine(self):
        rows = [dict(energy_eV=x, cff=y, beamline_flux=x*y, harmonic=3,
                     quality_target_met=y == 2) for x in (100, 110) for y in (2, 4)]
        self.assertEqual(set(neighborhood(rows, 'Maximum flux', {}, verified=True)),
                         {(x, 2, 3) for x in (100, 105, 110)} | {(100, 3, 3), (110, 3, 3)})
        self.assertEqual(set(neighborhood(rows[::2], 'Maximum flux', {}, bragg=True)),
                         {(100, 2, 3), (110, 2, 3), (105, None, 3)})
        with self.assertRaises(ValueError):
            neighborhood(rows, 'Maximum flux', {'Min E [eV]': 111})

    def test_experiment_warnings(self):
        point = dict(energy=500, cff=2, experiment_element='Detector', harmonic=3)
        row = dict(energy_eV=500, cff=2, harmonic=3, spot_hor_um=10, spot_ver_um=20)
        bundle = dict(metadata={}, exact_values=[row])
        self.assertIn('not checked', width_warning(bundle, point))
        row['metric_relative_change'] = dict(spot_hor_um=.07, spot_ver_um=.01)
        self.assertIn('X unstable', width_warning(bundle, point))
        self.assertFalse(width_warning(bundle, point, 'Slit'))
        self.assertFalse(width_warning(bundle, point, 'Detector', 'Incident'))
        self.assertFalse(width_warning(bundle, dict(point, harmonic=5)))
        row['metric_relative_change']['spot_hor_um'] = .02
        self.assertFalse(width_warning(bundle, point))
