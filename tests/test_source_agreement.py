"""Source and point comparisons must use a single physical operating point."""
import unittest
from pathlib import Path
from unittest.mock import Mock

from beamline_core import workbench_engine as core
from beamline_core.gap_tuning import BLUE_50, CUSTOM, ON_AXIS, PEAK


class SourceAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = core.inspect_rml(Path(__file__).resolve().parents[1]/'files/EMIL/UE48-PGM-CAT.rml')

    def test_default_and_explicit_presets(self):
        self.assertEqual(core.validate_config({})['undulator_sync'], ON_AXIS)
        core._require_comparison_gap(self.document, {})
        for mode in (PEAK, BLUE_50, CUSTOM):
            cfg = core.validate_config(dict(undulator_sync=mode, undulator_offset_ev=0.))
            with self.assertRaisesRegex(ValueError, 'On-axis resonance'):
                core._require_comparison_gap(self.document, cfg)
            self.assertEqual(cfg['undulator_sync'], mode)

    def test_native_readback(self):
        ray = Mock()
        values = dict(undulatorHarmonic=3, deflectionParameterK=1.84208, ringCurrent=300.,
                      energySpread=.1, energySpreadUnit=1, energySpreadType=0)
        def verify(**changes):
            ray.getparam_float.side_effect = lambda name, key: dict(values, **changes)[key]
            core._verify_comparison_source(ray, 'source', self.document, 650, 3)
        verify()
        for key, value in [('undulatorHarmonic', 1), ('deflectionParameterK', 1.83808),
                           ('ringCurrent', 100), ('energySpreadUnit', 0), ('energySpread', .2)]:
            with self.subTest(key=key), self.assertRaisesRegex(core.RayUIError, key):
                verify(**{key: value})

    def test_aperture_only_changes_accepted_flux(self):
        def sample(width, height):
            return core.harmonic_contributions(self.document, dict(front_width_mm=width, front_height_mm=height),
                                               650, 3, 1.842082674, samples=8192)
        small, large = sample(2, 1), sample(6.5, 4.3)
        self.assertEqual(small['source_ph_s'], large['source_ph_s'])
        self.assertLess(small['accepted_ph_s'], large['accepted_ph_s'])
        self.assertLess(large['accepted_ph_s'], large['source_ph_s'])
        self.assertIn(4, dict(large['orders']))
        self.assertAlmostEqual(sum(v for h, v in large['orders']) / large['accepted_ph_s'], 1.)
        self.assertEqual(sample(0, 1)['accepted_ph_s'], 0.)
