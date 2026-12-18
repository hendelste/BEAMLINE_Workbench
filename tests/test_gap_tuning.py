from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from beamline_core import workbench_engine as engine
from beamline_core.gap_tuning import (
    BLUE_50, BRILLIANCE, CUSTOM, ON_AXIS, PEAK, REMOVED_BLUE_80, SLIT_FLUX, harmonic_operating_point,
    tune_operating_points,
)


ROOT = Path(__file__).resolve().parents[1]
RML = ROOT / 'files' / 'rml/Section_12' / 'UE48-PGM-CAT.rml'


def quiet(*_):
    pass


class GapTuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = engine.inspect_rml(RML)
        cls.source = engine.source_radiation_parameters(cls.document)

    def test_signed_operation_and_k_limits(self):
        target = 650.
        score = lambda tuned: 50. - (tuned['energy_ev'] - 654.2)**2
        point = tune_operating_points(self.source, target, 3, {SLIT_FLUX: score}, cancel=quiet)
        nominal = point['presets'][ON_AXIS]
        best = point['presets'][SLIT_FLUX]
        self.assertAlmostEqual(best['resonance_ev'], 654.2)
        self.assertEqual(nominal['resonance_ev'], target)
        self.assertLess(best['k'], nominal['k'])
        self.assertTrue(all(0. <= row['k'] <= self.source['kmax'] for row in point['samples']))

    def test_point_and_broadband_keep_the_same_monochromator_energy(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(engine.DEFAULT_CONFIG, output_dir=folder, rays_per_point=256,
                          undulator_sync=BRILLIANCE)
            geometry, point, rays = engine._internal_launch(self.document, config, 650., 2.25, 3,
                                                            quiet, quiet, 0)
            source = point['source_operating_point']
            self.assertEqual(source['synchronization'], BRILLIANCE)
            self.assertAlmostEqual(source['resonance_ev'], 650.15, delta=.06)
            self.assertTrue(np.all(np.abs(rays.energy / 650. - 1.) <= .0005))
            broadband = dict(point, point_samples=None, sampling='Quick')
            self.assertEqual(engine._resolve_undulator_sync(
                self.document, geometry, broadband, self.source, 3, quiet, quiet)['k'], source['k'])
            manual = dict(point, k=1.84)
            _, report, _ = engine._heat_source(self.document, geometry, manual, quiet, quiet)
            self.assertAlmostEqual(report['k'], 1.84)
            self.assertEqual(report['synchronization'], 'Fixed K')

    def test_polarized_slit_objective_matches_independent_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(engine.DEFAULT_CONFIG, output_dir=folder, energy_eV=650., c_factor=2.25,
                       harmonic=3, source_setting=engine._HEAT_TUNE_ENERGY, crystal_retune=True)
            cfg = engine._heat_configuration(self.document, cfg, scan_ml=True)
            geom, _ = engine._heat_geometry(self.document, cfg['controls'], 650., 2.25, True,
                                            [], quiet, quiet, scan_ml=True)
            point = engine._gap_operating_points(self.document, geom, cfg, self.source,
                                                3, (SLIT_FLUX,), quiet, quiet, samples=1024)
            best, nominal = (point['presets'][mode] for mode in (SLIT_FLUX, ON_AXIS))
            self.assertGreater(best[SLIT_FLUX], nominal[SLIT_FLUX])
            trial = dict(cfg, k=best['k'], point_samples=1024, point_optics='accurate',
                         _gap_proposal=engine._sr_tune(self.source, 650., 3))
            rays, _, _ = engine._heat_source(self.document, geom, trial, quiet, quiet)
            slit = next(item['index'] for item in geom if item['name'] == point['target_name'])
            hits, _ = engine._internal_transport(geom, trial, rays, slit, Path(folder), quiet, quiet)
            self.assertAlmostEqual(float(hits[:, 3].sum()) / best[SLIT_FLUX], 1., places=10)

    def test_native_trace_rejects_detuned_undulator(self):
        for mode in (BLUE_50, CUSTOM, SLIT_FLUX):
            with self.assertRaisesRegex(ValueError, 'RayUI'):
                engine._require_native_resonance(self.document, {'undulator_sync': mode})
        engine._require_native_resonance(self.document, {'undulator_sync': PEAK})
        engine._require_native_resonance(self.document, {'undulator_sync': ON_AXIS})

    def test_selected_landmark_lands_at_the_fixed_mono_energy(self):
        for energy in (650., 750.):
            for mode, fraction in ((PEAK, 1.), (BLUE_50, .5), (ON_AXIS, None)):
                with self.subTest(energy=energy, mode=mode):
                    result = harmonic_operating_point(self.source, energy, 3, mode, 0., quiet, plot=True)
                    peak, right = (result['markers'][key][0] for key in (PEAK, BLUE_50))
                    self.assertLess(peak, right)
                    self.assertNotIn(REMOVED_BLUE_80, result['markers'])
                    self.assertAlmostEqual(result['markers'][mode][0], energy, delta=.001)
                    if fraction is not None:
                        height = np.interp(energy, result['energy_ev'], result['relative_intensity'])
                        self.assertAlmostEqual(height, fraction, delta=.001)
                    else:
                        self.assertAlmostEqual(result['resonance_ev'], energy)
                    self.assertFalse(result['limited'])
        cfg = engine.validate_config({'undulator_sync': REMOVED_BLUE_80})
        self.assertEqual(cfg['undulator_sync'], ON_AXIS)

    def test_custom_uses_signed_offsets_and_reports_magnetic_limits(self):
        for offset in (-20., 0., 20.):
            result = harmonic_operating_point(self.source, 650., 3, CUSTOM, offset, quiet)
            self.assertAlmostEqual(result['offset_ev'], offset, delta=.001)
        with self.assertRaisesRegex(ValueError, 'Custom detuning'):
            engine.validate_config({'undulator_sync': CUSTOM, 'undulator_offset_ev': 21.})
        with self.assertRaisesRegex(ValueError, 'Custom offset'):
            engine.validate_config({'undulator_sync': CUSTOM, 'undulator_offset_ev': ''})
        self.assertEqual(engine.validate_config({'undulator_sync': PEAK, 'undulator_offset_ev': ''})[
            'undulator_offset_ev'], 0.)
        result = harmonic_operating_point(self.source, 90., 1, CUSTOM, 20., quiet)
        self.assertTrue(result['limited'])
        self.assertAlmostEqual(result['k'], self.source['kmax'])

    def test_flux_scan_extends_fine_bracket_when_pilot_peak_moves(self):
        def noisy_pilot(energy, samples):
            peak = 6. if samples < 32768 else 4.7
            return 100. - (energy - peak)**2

        peak, energy, _ = engine._gap_flux_scan(noisy_pilot, 0., 8., 32768)
        self.assertAlmostEqual(peak, 4.7)
        self.assertLess(float(energy[0]), 5.)

    def test_closed_aperture_explains_unavailable_gap_flux(self):
        controls = engine._heat_controls(self.document, {'front_width_mm': 0.})
        self.assertEqual(engine.gap_flux_obstruction(controls), 'The entrance aperture is closed.')

    def test_custom_offset_reaches_real_traces_and_changes_cache_key(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(engine.DEFAULT_CONFIG, output_dir=folder, rays_per_point=256,
                       undulator_sync=CUSTOM, undulator_offset_ev=3.)
            _, options, rays = engine._internal_launch(self.document, cfg, 650., 2.25, 3, quiet, quiet, 0)
            self.assertAlmostEqual(options['source_operating_point']['offset_ev'], 3., delta=.001)
            self.assertTrue(np.all(np.abs(rays.energy / 650. - 1.) <= .0005))
            meta = dict(beamline=self.document, config=cfg, optics_mode=cfg['optics_mode'],
                        source_band='0.1% full width', effective_controls=options['controls'])
            other = dict(meta, config=dict(cfg, undulator_offset_ev=-3.))
            self.assertNotEqual(engine._internal_cache_scope(meta), engine._internal_cache_scope(other))

    def test_trace_cache_and_saved_grid_follow_gap_and_footprint_element(self):
        with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(':memory:')) as database:
            config = engine.validate_config(dict(rml_path=str(RML), output_dir=folder, rays_per_point=2048,
                                                 harmonics=[3], undulator_sync=CUSTOM, undulator_offset_ev=-3.))
            cache = engine._InternalPointCache(database)
            request = dict(engine=engine._SCAN_INTERNAL, point=dict(energy=400., cff=2.25))
            original = engine._engine_scan_points(request, config, quiet, quiet, cache)
            changed = dict(config, undulator_offset_ev=3.)
            with patch.object(engine, 'load_result', return_value=original):
                result = engine._engine_scan_points(dict(request, previous='earlier.npz'), changed, quiet, quiet, cache)
            self.assertEqual(result['metadata']['config']['undulator_offset_ev'], 3.)
            self.assertFalse(result['metadata']['experiment_point']['cache_hit'])
            repeated = engine._engine_scan_points(request, changed, quiet, quiet, cache)
            self.assertTrue(repeated['metadata']['experiment_point']['cache_hit'])
            grating = next(i for i, element in enumerate(self.document['components']) if element['type'] == 'Plane Grating')
            request['point']['footprint_element'] = grating
            result = engine._engine_scan_points(request, changed, quiet, quiet, cache)
            point = result['metadata']['experiment_point']
            self.assertFalse(point['cache_hit'])
            self.assertEqual(point['target'], self.document['components'][grating]['name'])
            self.assertEqual(point['local_vertical'], 'Z')
            self.assertIn('0.4 eV full width', ' '.join(text.get_text() for text in engine._experiment_figure(result).texts))

            request['point'] = dict(energy=400., cff=2.25, all_element_footprints=True)
            with patch.object(engine, '_internal_transport', wraps=engine._internal_transport) as transport:
                complete = engine._engine_scan_points(request, changed, quiet, quiet, cache)
                self.assertEqual(transport.call_count, 1)
            point = complete['metadata']['experiment_point']
            self.assertEqual(len(point['element_footprints']), len(self.document['components']) - 1)
            meta = complete['metadata']
            self.assertNotEqual(engine._internal_cache_scope(meta),
                                engine._internal_cache_scope(dict(meta, footprint_streams=False)))
            for key, record in point['element_footprints'].items():
                if not record['openings']:
                    continue
                self.assertEqual(record['stream'], 'outgoing')
                incident = record['streams']['incoming']
                blocked = record['streams']['blocked']
                def flux(data):
                    return data['metrics'][engine._SCAN_INTERNAL]['beamline_flux']
                np.testing.assert_allclose(flux(incident), flux(blocked)+flux(record), rtol=1.e-12)
                for view in ('2D heatmap', '3D surface', '3D footprint'):
                    panel = engine._experiment_figure(complete, element=int(key), stream='incoming',
                                                      view=view, full=True, colour='Log')
                    self.assertIn('Incoming', panel._suptitle.get_text())
                    self.assertTrue(panel.axes[0].lines)
                    self.assertNotIn('W/mm', panel.axes[-1].get_ylabel())
                    self.assertIn('ph/s/mm', panel.axes[-1].get_ylabel())
                    if view == '2D heatmap':
                        frame = panel.axes[0].lines[0]
                        np.testing.assert_allclose([np.ptp(frame.get_xdata()), np.ptp(frame.get_ydata())],
                                                   [record['openings'][0][k] for k in ('width', 'height')])
            self.assertTrue(any(r['openings'] for r in point['element_footprints'].values()))
            self.assertEqual(point['hits'], repeated['metadata']['experiment_point']['hits'])
            for name, value in point['metrics'][engine._SCAN_INTERNAL].items():
                np.testing.assert_equal(value, repeated['metadata']['experiment_point']['metrics'][engine._SCAN_INTERNAL][name])
            self.assertGreater(point['element_footprints'][str(grating)]['hits'][engine._SCAN_INTERNAL], 0)
            figure = engine._experiment_figure(complete, element=grating)
            self.assertIn(point['element_footprints'][str(grating)]['target'], figure._suptitle.get_text())
            cached = engine._engine_scan_points(request, changed, quiet, quiet, cache)
            self.assertTrue(cached['metadata']['experiment_point']['cache_hit'])
            self.assertEqual(cached['metadata']['experiment_point']['element_footprints'].keys(),
                             point['element_footprints'].keys())
            from beamline_core.photon_balance import balance_rows
            with patch.object(engine, '_internal_transport', side_effect=AssertionError('unexpected trace')):
                rows = balance_rows(point)
                self.assertEqual(rows, balance_rows(cached['metadata']['experiment_point']))
                self.assertEqual(len(rows), len(self.document['components']))
                self.assertEqual(rows[-1].incoming_ph_s, flux(point))
                losses = sum((r.loss or 0.) + (r.before_ph_s or 0.) for r in rows)
                np.testing.assert_allclose(rows[0].outgoing_ph_s, losses+flux(point), rtol=1.e-12)
                # The fast, clean grating only traces one order and records no absorption.
                self.assertEqual(config['optics_mode'], 'fast')
                self.assertIsNone(rows[grating].absorbed_ph_s)
                self.assertIsNone(rows[grating].other_ph_s)
            accurate = engine._engine_scan_points(request, dict(changed, optics_mode='accurate'), quiet, quiet, cache)
            detailed = balance_rows(accurate['metadata']['experiment_point'])
            self.assertGreater(detailed[grating].absorbed_ph_s, 0.)
            self.assertGreater(detailed[grating].other_ph_s, 0.)
            np.testing.assert_allclose(detailed[grating].loss,
                                       detailed[grating].absorbed_ph_s + detailed[grating].other_ph_s, rtol=1.e-12)
