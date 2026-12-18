"""Source and point comparisons must use a single physical operating point."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from beamline_core import workbench_engine as core
from beamline_core.gap_tuning import BLUE_50, CUSTOM, ON_AXIS, PEAK


class SourceAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = core.inspect_rml(Path(__file__).resolve().parents[1]/'files/rml/Section_12/UE48-PGM-CAT.rml')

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

    def test_same_reference_for_native_and_internal_at_ue48_switch(self):
        energies = [80., 400., 410., 420., 430.]
        hs = [1, 3, 5, 7]
        # Deliberately invert the native amplitude ranking. Neither the
        # downstream aperture nor the native normalization selects the order.
        native = {h:{e:float(h) for e in energies} for h in hs}
        references = core._native_cone_references(self.document,hs,native,energies)
        ranked,_ = core.select_highest_flux_jobs(energies,hs,references)
        self.assertEqual([j.harmonic for j in ranked],[1,1,3,3])
        with tempfile.TemporaryDirectory() as output:
            cfg = core.validate_config(dict(output_dir=output,rays_per_point=256,harmonics=hs))
            for width in (0., 2.):
                jobs, profile = core._internal_source_profile_jobs(
                    self.document,dict(cfg,front_width_mm=width),energies,hs,lambda _:None,
                    central_cone=True,cancel=lambda:None)
                self.assertEqual([j.harmonic for j in jobs],[1,1,3,3])
                self.assertEqual(profile['selected_flux'],[None]+[j.source_flux for j in ranked])
                self.assertNotEqual(jobs[0].source_flux,ranked[0].source_flux)

    def test_single_point_follows_scan_choice_and_respects_fixed_order(self):
        rml = Path(__file__).resolve().parents[1]/'files/rml/Section_12/UE48-PGM-CAT.rml'
        with tempfile.TemporaryDirectory() as output:
            cfg = core.validate_config(dict(rml_path=str(rml),output_dir=output,
                rays_per_point=2048,adaptive_rays=False,mode='PRECISION',optics_mode='fast',
                max_ray_processes=1,front_width_mm=2.,front_height_mm=1.))
            request = dict(engine=core._SCAN_INTERNAL,point=dict(energy=400.,cff=2.25))
            for hs, expected in [([1,3,5,7],1),([3],3)]:
                data = core._engine_scan_points(request,dict(cfg,harmonics=hs),lambda _:None,
                                                lambda *_:None,None)
                self.assertEqual(data['metadata']['experiment_point']['harmonic'],expected)
                self.assertIsNotNone(core.central_cone_profile(data))
                f = data['fields']
                self.assertAlmostEqual(f['transmission_percent'][0,0],
                                       100*f['beamline_flux'][0,0]/f['source_flux'][0,0])

    def test_native_cache_and_runtime_share_band(self):
        controls = core._native_scan_controls(self.document, {})
        for key in ('parameter_settings','cache_overrides'):
            band = {item['parameter']:item['value'] for item in controls[key]
                    if item['element']==self.document['source']['name']}
            self.assertEqual(band,dict(energySpreadType=0, energySpreadUnit=1, energySpread=.1))

    def test_reference_never_substituted_for_launch_in_plots(self):
        profile = dict(model=core._CENTRAL_CONE_SOURCE_PROFILE_MODEL,selected_flux=[4.,5.],
                       harmonic_overlap_curves=[dict(harmonic=3,energies=[400.,410.],flux=[3.,4.])])
        bundle = dict(energies=np.array([400.,410.]),c_values=np.array([2.,2.25]),
                      harmonic=np.array([1,1]),fields=dict(source_flux=np.full((2,2),9.)),
                      metadata=dict(mode='PRECISION',source_profile=profile),
                      allowed_mask=np.ones((2,2),bool),exact_mask=np.ones((2,2),bool))
        for field,values in [('source_flux',[9.,9.]),('central_cone_flux',[4.,5.])]:
            section = core.cross_section(bundle,2.25)
            np.testing.assert_array_equal(section['fields'][field],values)
            np.testing.assert_array_equal(core._field_matrix(bundle,field),[values,values])
            figure = core.create_plot_figure(bundle,'curve',field,2.25)
            lines = figure.axes[0].lines
            np.testing.assert_array_equal(lines[0].get_ydata(),values)
            self.assertEqual(any(line.get_linestyle()=='--' for line in lines),field=='central_cone_flux')
            core.create_plot_figure(bundle,'map',field)
        profile.pop('model')
        self.assertIsNone(core.central_cone_profile(bundle))
        np.testing.assert_array_equal(core.cross_section(bundle,2.)['fields']['source_flux'],[9.,9.])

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
