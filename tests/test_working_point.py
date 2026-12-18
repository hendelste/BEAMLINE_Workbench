"""Compatibility and physics checks for the 0.800 working point and detector response."""
from pathlib import Path
import math
import tempfile
import unittest

import numpy as np

from beamline_core import misalignment, workbench_engine as engine
from beamline_core.working_point import WorkingPoint, changes, checked_point

ROOT = Path(__file__).resolve().parents[1]


class DetectorTests(unittest.TestCase):
    def test_builtin_matches_both_original_tables_and_fingerprints(self):
        tables, ids = engine._read_optional_diodes('')
        _, original = engine._read_optional_diodes(ROOT / 'files')
        self.assertIsNone(tables['AuPlate'])
        for name in ('AXUV', 'GaAsP'):
            axis, factors = engine.read_diode(ROOT / 'files' / (name + '.txt'))
            self.assertEqual(ids[name], original[name])
            np.testing.assert_array_equal(tables[name][0], axis)
            np.testing.assert_array_equal(tables[name][1], factors)
            for e in [axis[0], 650., 750., axis[-1]]:
                self.assertEqual(engine.diode_current(1e12, e, tables[name]),
                                 1e12 / float(np.interp(e, axis, factors)) / 1e9)
            for e in (axis[0] - .1, axis[-1] + .1):
                self.assertTrue(math.isnan(engine.diode_current(1e12, e, tables[name])))

    def test_override_applies_only_to_selected_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'AXUV.txt'
            path.write_text('0.5 100\n0.7 300\n')
            tables, ids = engine._read_optional_diodes(folder)
            self.assertAlmostEqual(engine.diode_current(200., 600., tables['AXUV']), 1e-9, places=18)
            defaults, original = engine._read_optional_diodes(None)
            self.assertNotEqual(ids['AXUV'], original['AXUV'])
            np.testing.assert_array_equal(tables['GaAsP'], defaults['GaAsP'])
            path.write_text('bad calibration')
            self.assertIsNone(engine._read_optional_diodes(folder)[0]['AXUV'])


class WorkingPointTests(unittest.TestCase):
    def test_validate_point_without_changing_scan_harmonics(self):
        source = engine.source_radiation_parameters(engine.inspect_rml(ROOT / 'files/rml/Section_12/UE48-PGM-CAT.rml'))
        point = checked_point(source, '650', '2,25', '3')
        self.assertEqual(point, WorkingPoint(650., 2.25, 3))
        cfg = {'harmonics': [1, 3, 5, 7]}
        self.assertEqual(point.transfer(cfg, 650.)['harmonics'], [3])
        self.assertIs(point.transfer(cfg, 750.), cfg)
        self.assertEqual(cfg['harmonics'], [1, 3, 5, 7])
        for energy, c, h in [('nan', 2, 1), (650, 2, 1), (650, 1, 3), (750, 2, 2.5)]:
            with self.assertRaises(ValueError):
                checked_point(source, energy, c, h)
        self.assertEqual(checked_point({'kind':'dipole'}, 300, None, None),
                         WorkingPoint(300., None, None))

    def test_snapshot_changes_and_restoration(self):
        saved = dict(front_width_mm='2', undulator_offset_ev='0')
        current = dict(saved, front_width_mm='1')
        self.assertEqual(changes(saved, current), [('AU1 width [mm]', '2', '1')])
        self.assertTrue(changes(saved, dict(saved, undulator_offset_ev='1')))
        self.assertFalse(changes(saved, saved.copy()))

    def test_histogram_uses_point_width_and_retains_gaussian_default(self):
        rng = np.random.default_rng(42)
        x, y, de = rng.standard_normal((3, 4000))
        x[:200] += 5.
        weights = rng.uniform(.25, 1., size=x.size)
        values = misalignment.metrics(x, y, 650.+de, weights, 650., dispersive=True)
        for k, v in [('spot_x', x), ('spot_y', y)]:
            self.assertEqual(values['histogram'][k], 1000.*engine._point_width(v, weights))
            rms = np.sqrt(np.average((v-np.average(v, weights=weights))**2, weights=weights))
            self.assertAlmostEqual(values[k], 1000.*misalignment.FWHM_PER_SIGMA*rms, places=9)
        self.assertEqual(values['histogram']['resolution'], 650./engine._point_width(650.+de, weights))
        small = misalignment.metrics(x[:50], y[:50], de[:50], weights[:50], 650., dispersive=False)
        self.assertTrue(math.isnan(small['histogram']['spot_x']))
        self.assertTrue(math.isfinite(small['spot_x']))
