import csv
from pathlib import Path
import tempfile
import unittest

from beamline_core.point_analysis import differences, export, history, points, rank


class PointAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.meta = dict(beamline=dict(summary=dict(path='example.rml'), components=[]),
                         scan_axis='energy', monochromator_type='DCM')
        self.rows = list(points(dict(metadata=self.meta, exact_values=[
            dict(energy_eV=3000, cff=1, beamline_flux=25., flux_relative_error=.03,
                 resolving_power=2000., spot_hor_um=20.),
            dict(energy_eV=3001, cff=1, beamline_flux=50., spot_hor_um=30.),
            dict(energy_eV=3002, cff=1, beamline_flux=0., resolving_power=10000.),
        ])))

    def test_exact_sample_constraints(self):
        self.assertEqual(rank(self.rows, 'Maximum flux', {}), [1, 0])
        self.assertEqual(rank(self.rows, 'Maximum E/ΔE', {}), [0])
        self.assertEqual(rank(self.rows, 'Maximum flux', {'Max error [%]': 3}), [0])
        self.assertEqual(rank(self.rows, 'Minimum X', {'Min E [eV]': 3001}), [1])
        self.assertEqual(rank(self.rows, 'Minimum Y', {}), [])
        self.assertEqual(rank(self.rows, 'Maximum flux', {'Max X [µm]': 25}), [0])
        self.assertEqual(rank(self.rows, 'Maximum flux', {'Min E/ΔE': 5000}), [])

    def test_invalid_bounds(self):
        for limits in [{'Min E [eV]': 4, 'Max E [eV]': 3}, {'Max error [%]': float('nan')}]:
            with self.assertRaises(ValueError):
                rank(self.rows, 'Maximum flux', limits)

    def test_no_fake_axis_or_uncertainty(self):
        self.assertIsNone(self.rows[0]['cff'])
        self.assertEqual(self.rows[0]['flux_error'], .75)
        self.assertNotIn('error_pct', self.rows[1])
        self.assertEqual(list(points({'metadata':self.meta, 'fields':{}})), [])

    def test_no_division_by_zero(self):
        values = list(differences(self.rows[2], self.rows[0]))
        self.assertEqual(values[5][-1], '—')
        self.assertEqual(values[5][-2], '25')

    def test_convergence(self):
        passes = list(history(dict(adaptive_trace_history=[
            dict(beamline_flux=0.), dict(beamline_flux=20.),
            dict(beamline_flux=15., flux_relative_error=.02)])))
        self.assertIsNone(passes[1][-1])
        self.assertEqual(passes[-1][-2:], (2., -25.))

    def test_print_and_raw_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.meta,self.rows[0]
            b = self.meta,self.rows[1]
            dest = Path(tmp)/'report.html'
            export(dest,a,b,'<script>test</script>')
            text = dest.read_text(encoding='utf8')
            self.assertNotIn('<script>', text)
            self.assertIn('Insufficient passes', text)
            dest = dest.with_suffix('.csv')
            export(dest,a,b)
            with dest.open(encoding='utf-8-sig') as stream:
                self.assertEqual(list(csv.reader(stream))[6][1:], ['25.0','50.0','25.0','100.0'])
