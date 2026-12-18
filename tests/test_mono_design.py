import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq

from beamline_core import workbench_gui as desktop
from beamline_core import workbench_engine as workbench
from beamline_core.map_refinement import (
    expand_map_energies, pick_refinement_points, refine_map_axes, refinement_grid, refine_map_values,
)
from beamline_core.mono_design import (
    SX700App, SX700Parameters, _calculate_pgm_design, _configure_c_axis, geometry_arrays,
    live_sideview_state, reachable_energy_intervals, solve_alpha_beta,
)
from beamline_core.mono_design_grid import (
    apply_checked_refinement, apply_design_refinement, checked_refinement_patches, design_check_points,
    extend_refinement_patches, interpolate_bragg_components, interpolate_components, patch_grid,
    precise_design_grid, refine_design_grid,
    refinement_patch_nodes, select_design_refinement, window_refinement_patch,
)
from beamline_core.ml_survey_guide import MLSurveyGuide
from beamline_core.pgm import grating_grazing_angles


class MonoDesignTests(unittest.TestCase):
    def test_sideview_zero_order_preserves_reference_mirror_angle(self):
        p = SX700Parameters()
        alpha,beta = solve_alpha_beta(1000.,2.25,p)
        theta = .5*(alpha-beta)
        low = live_sideview_state(30.,1.,p,zero_order_theta=theta)
        high = live_sideview_state(5000.,1.,p,zero_order_theta=theta)
        self.assertTrue(low['physical'] and low['zero_order'])
        self.assertAlmostEqual(low['theta_deg'],math.degrees(theta))
        self.assertAlmostEqual(low['alpha_deg'],-low['beta_deg'])
        np.testing.assert_array_equal(low['grating_segment'],high['grating_segment'])
        direction, surface = low['reflected_direction'],low['grating_unit']
        np.testing.assert_allclose(2*(direction @ surface)*surface-direction,[1.,0.],atol=1.e-14)
        self.assertFalse(geometry_arrays([30.],[1.],p)['optical'][0,0])
        order = live_sideview_state(30.,2.25,p,zero_order_theta=theta)
        self.assertTrue(order['physical'])
        self.assertFalse(order['zero_order'])

    def test_precise_grid_subdivides_both_axes_and_retains_shared_points(self):
        source_e = np.array([450., 473., 484., 489.])
        source_c = np.array([1.5, 1.53, 1.546, 1.55])
        energy, c = precise_design_grid(source_e, source_c)
        for full, original, step in ((energy, source_e, 10.), (c, source_c, .01)):
            self.assertTrue(np.isin(original, full).all())
            np.testing.assert_array_equal(full[[0, -1]], original[[0, -1]])
            self.assertLessEqual(np.diff(full).max(), step + 1.e-12)
        with self.assertRaisesRegex(ValueError, 'three million'):
            precise_design_grid(np.array([10., 50_000.]), np.array([1.1, 15.]))

    def test_precise_design_uses_direct_efficiencies_at_every_grid_point(self):
        energy, c = np.array([1000., 1010.]), np.array([1.5, 1.51, 1.52])
        grating = np.array([[13., 15.], [8., 7.5], [0.2, 1.]])
        mirror = np.ones_like(grating) * 55.
        request = dict(grid_detail='Precise', scan_grid=dict(energy_eV=energy, c=c))
        with patch.object(workbench, '_mono_design_component_maps',
                          return_value=(grating.copy(), mirror.copy())) as solver:
            _, _, geometry, optics, stats = _calculate_pgm_design(request, SX700Parameters(), Path('.'))
        self.assertTrue(geometry['optical'].all())
        self.assertEqual(solver.call_count, 1)
        self.assertEqual(solver.call_args.kwargs, {})
        np.testing.assert_array_equal(optics['grating_efficiency'], grating / 100.)
        np.testing.assert_array_equal(optics['mirror_reflectivity'], mirror / 100.)
        self.assertTrue(optics['design_support'].all())
        self.assertTrue(stats['direct_optics'])
        self.assertEqual(stats['evaluated'], grating.size)

    def test_repeated_local_refinement_adds_energy_and_c_samples_within_budget(self):
        bounds = (4470., 4990., 5.65, 6.46)
        patches = [window_refinement_patch(bounds, 96)]
        for _ in range(3):
            before, = patches
            patches = extend_refinement_patches(patches, 96)
            after, = patches
            for key, edges in zip(('energy_eV', 'c'), (bounds[:2], bounds[2:])):
                self.assertEqual((after[key][0], after[key][-1]), edges)
                self.assertTrue(np.isin(before[key], after[key]).all())
                self.assertLess(len(before[key]), len(after[key]))
                self.assertGreaterEqual(max(np.diff(before[key])), max(np.diff(after[key])))
            planned = len(after['energy_eV'])*len(after['c'])
            previous = len(before['energy_eV'])*len(before['c'])
            self.assertLessEqual(planned - previous, 96)

    def test_refine_uses_visible_region_and_continues_saved_mesh(self):
        source = SimpleNamespace(_map_check_result=None, _map_check_targets=[],
                                 _map_check_window=lambda result: [4470., 4990., 5.65, 6.46])
        before = dict(directory=Path('saved-design'), energies=np.linspace(450., 5000., 46),
                      c_values=np.linspace(1.5, 10., 70), summary={'design_grid': {'level': 'Fine'}})
        e, c, initial = SX700App._plan_design_refinement(source, before, 'Fine')
        self.assertEqual(initial['patch_source'], 'zoom')
        self.assertTrue(np.isin(before['energies'], e).all() and np.isin(before['c_values'], c).all())
        saved = dict(before, energies=e, c_values=c, summary={'design_grid': {'level': 'Fine',
                     'checked_refinement': {'patches': initial['checked_patches'], 'source': 'zoom',
                                            'window': initial['patch_window']}}})
        source._map_check_window = lambda result: None
        _, _, continued = SX700App._plan_design_refinement(source, saved, 'Fine')
        self.assertEqual(continued['patch_window'], initial['patch_window'])
        self.assertEqual(continued['patch_source'], 'zoom')
        self.assertGreater(len(continued['checked_patches'][0]['c']), len(initial['checked_patches'][0]['c']))

    def test_irregular_optical_interpolation_preserves_gaps_and_domain(self):
        energy = [100., 200., 500.]
        c = [1., 1.5, 3.5]
        mirror = np.array([[.2, np.nan, np.nan], [.4, .8, np.nan], [np.nan, np.nan, np.nan]])
        grating = np.tile([0., .2, .8], (3, 1))
        actual = interpolate_components(energy, c, [mirror, grating],
                                        [90., 100., 150., 500., 510.], [1., 1.25, 4.])
        expected = np.array([
            [[np.nan, .2, .2, np.nan, np.nan],
             [np.nan, .3, (0.2 + 0.4 + 0.8)/3, np.nan, np.nan],
             [np.nan, np.nan, np.nan, np.nan, np.nan]],
            [[np.nan, 0., .1, .8, np.nan],
             [np.nan, 0., .1, .8, np.nan],
             [np.nan, np.nan, np.nan, np.nan, np.nan]],
        ])
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)

    def test_map_check_samples_peaks_and_both_flanks_between_saved_energies(self):
        energy = np.array([450., 550., 650.])
        c = np.arange(1., 5.1, .5)
        mirror = np.broadcast_to(np.exp(-((c - 2.) / .5)**2)[:, None], (len(c), len(energy)))
        grating = np.broadcast_to(np.exp(-((c - 3.) / .7)**2)[:, None], mirror.shape)
        points = design_check_points(energy, c, [mirror, grating])
        self.assertEqual({e for e, _ in points}, {500., 600.})
        for check in (500., 600.):
            samples = [focus for e, focus in points if e == check]
            self.assertIn(2., samples)
            self.assertIn(3., samples)
            self.assertLess(min(samples), 3.)
            self.assertGreater(max(samples), 3.)
            self.assertLessEqual(len(samples), 6)
        zoomed = design_check_points(energy, c, [mirror, grating], window=(465., 525., 3.2, 4.1))
        self.assertEqual(len(zoomed), 6)
        np.testing.assert_array_equal(np.asarray(zoomed)[:, 0], np.full(6, 495.))
        np.testing.assert_allclose(np.asarray(zoomed)[:, 1], np.linspace(3.2, 4.1, 6))

    def test_flagged_map_check_refines_both_axes_and_pins_exact_values(self):
        old_e = np.linspace(450., 5000., 456)
        old_c = np.linspace(1.5, 10., 171)
        flagged = [dict(energy_eV=4750., c=5.8, error_pp=8.), dict(energy_eV=4770., c=5.85, error_pp=3.)]
        patches = checked_refinement_patches(old_e, old_c, flagged, 96, 'Fine')
        self.assertEqual(len(patches), 1)
        e, c = patch_grid(old_e, old_c, patches)
        self.assertTrue(np.isin(old_e, e).all() and np.isin(old_c, c).all())
        self.assertGreater(len(e), len(old_e))
        self.assertGreater(len(c), len(old_c))
        (rows, cols), = refinement_patch_nodes(e, c, patches)
        self.assertLessEqual(len(rows) * len(cols), 96)
        optics = np.full((2, len(c), len(e)), .25)
        support = np.zeros(optics.shape[1:], dtype=bool)
        support[rows[0], cols[0]] = True
        positions = [(i, j) for i in rows for j in cols if not support[i, j]]
        corrected, exact = apply_checked_refinement(e, c, optics, support, patches, positions,
                                                    np.tile([.5, .15], (len(positions), 1)))
        np.testing.assert_array_equal(corrected[:, support], optics[:, support])
        np.testing.assert_array_equal(corrected[:, 0, :], optics[:, 0, :])
        self.assertEqual(exact.sum(), len(positions) + 1)
        np.testing.assert_array_equal(corrected[:, rows[-1], cols[-1]], [.5, .15])
        i, j = (rows[2] + rows[3]) // 2, (cols[2] + cols[3]) // 2
        np.testing.assert_allclose(corrected[:, i, j], [.5, .15])

    def test_sotexs_mechanics_uses_rml_lengths_and_shared_density(self):
        source = Path(__file__).resolve().parents[1]/'files'/'rml/Section_04/sotexs_2400_MLtest_SH.rml'
        if not source.is_file():
            self.skipTest('SOTEXS RML fixture is unavailable.')
        document = workbench.inspect_rml(source)
        controls = workbench._internal_scan_controls(document,{'grating_line_density_l_mm':1200.})
        parameters,caption,models = workbench._mono_design_rml_optics(document,controls)
        self.assertEqual(parameters,dict(groove_density_l_mm=1200.,diffraction_order=2,
                                          mirror_length_mm=650.,grating_length_mm=150.))
        self.assertIn('1200 l/mm',caption)
        self.assertFalse(models['unavailable'])

    def test_narrow_c_axis_has_readable_labels(self):
        axis = Figure().subplots()
        _configure_c_axis(axis,SX700Parameters(c_min=1.30,c_max=1.42))
        labels = [label.get_text() for c,label in zip(axis.get_yticks(),axis.get_yticklabels())
                  if 1.30 <= c <= 1.42]
        self.assertIn('1.36',labels)
        self.assertGreaterEqual(len(labels),4)

    def test_shared_scan_grid_preserves_custom_rows_and_pending_range(self):
        app = desktop.BeamlineWorkbench.__new__(desktop.BeamlineWorkbench)
        app._raw_config = lambda: dict(energy_min_ev='925',energy_max_ev='985',
                                      energy_step_ev='25',c_values='1.31 1.36 1.42')
        app._c_range_pending = False
        energy,cs = app._mono_design_scan_grid()
        np.testing.assert_array_equal(energy,[925.,950.,975.])
        np.testing.assert_array_equal(cs,[1.31,1.36,1.42])

        app._c_range_pending = True
        app._c_range_inputs = [SimpleNamespace(get=lambda value=value: value)
                              for value in ('1.1','1.75','0.2')]
        np.testing.assert_array_equal(app._mono_design_scan_grid()[1],[1.1,1.3,1.5,1.7])
        self.assertTrue(app._c_range_pending)

    def test_design_keeps_requested_domain_and_adds_compatible_adaptive_rows(self):
        app = desktop.BeamlineWorkbench.__new__(desktop.BeamlineWorkbench)
        document = dict(rml_sha256='revision',summary=dict(filename='beamline.rml'))
        app._scan_rml_document = lambda: document
        app._mono_design_inputs = lambda: dict(parameters=dict(groove_density_l_mm=2400.,diffraction_order=2))
        app._mono_design_scan_grid = lambda: (np.array([450.,475.]),np.array([1.2,1.4]))
        app._mono_design_bragg_rows = lambda *args: np.array([])
        app.scan_grid_detail = SimpleNamespace(get=lambda: 'Fine')
        energies = np.array([450.,475.])
        refined = np.array([1.1,1.15,1.2,1.27,1.3])
        app.result = dict(energies=energies,c_values=np.array([1.1,1.2,1.3]),refined_c=refined,
                          metadata=dict(beamline=dict(document)))
        design = SX700App.__new__(SX700App)
        design.workbench = app
        with patch.object(desktop,'_pgm_component_models',return_value=dict(
                mirror_name='M2',density=2400.,order=2)):
            actual_e,actual_c = design._workbench_grid_data()
            np.testing.assert_array_equal(actual_e,energies)
            np.testing.assert_array_equal(actual_c,[1.2,1.27,1.3,1.4])
            for change in (dict(partial=True),dict(beamline=dict(document,rml_sha256='other revision'))):
                with patch.dict(app.result['metadata'],change):
                    e,cs = design._workbench_grid_data()
                    np.testing.assert_array_equal(e,energies)
                    np.testing.assert_array_equal(cs,[1.2,1.4])
            app.scan_grid_detail = SimpleNamespace(get=lambda: 'Custom')
            _,cs = design._workbench_grid_data()
            np.testing.assert_array_equal(cs,[1.2,1.4])

    def test_design_refinement_pins_calculated_points_and_retains_coverage(self):
        energies = np.array([450.,475.,500.])
        c = np.array([1.1,1.3,1.5])
        grid_e,grid_c = refine_design_grid(energies,c)
        mirror = np.ones((3,3))*.75
        grating = np.tile([[.1],[.8],[.2]],(1,3))
        interpolated = interpolate_components(energies,c,(mirror,grating),grid_e,grid_c)
        old = np.zeros(interpolated.shape[1:],dtype=bool)
        old[np.ix_(np.searchsorted(grid_c,c),np.searchsorted(grid_e,energies))] = True
        geometry = {'optical':np.ones_like(old), 'throughput_fraction':np.ones_like(old),
                    'distance_critical':np.zeros_like(old)}
        selection = select_design_refinement(geometry,interpolated,old,3)
        self.assertEqual(len(selection),3)
        updated,support = apply_design_refinement(interpolated,old,selection,[(.7,.4)]*3)
        self.assertEqual(support.sum(),12)
        np.testing.assert_array_equal(updated[:,old],interpolated[:,old])
        self.assertTrue(np.isfinite(updated).all())
        for i,j in selection:
            np.testing.assert_array_equal(updated[:,i,j],[.7,.4])

    def test_interpolation_follows_a_peak_that_shifts_between_optical_columns(self):
        scale = 1239.8419843320026e-6 * 2400. * 2
        energy = np.array([1000.,2000.])
        target = np.array([1000.,1500.,2000.])
        c = np.linspace(1.05,4.,700)
        def grating_peak(energies):
            alpha,beta = grating_grazing_angles(scale/energies[None,:],c[:,None])
            momentum = energies[None,:]*(np.sin(alpha)+np.sin(beta))/2.
            return np.exp(-.5*((momentum-130.)/1.2)**2)
        optical = grating_peak(energy)
        predicted = interpolate_bragg_components(energy,c,(optical,optical),target,c,scale)[1]
        reference = grating_peak(target)
        np.testing.assert_allclose(predicted[:,[0,-1]],reference[:,[0,-1]],atol=1.e-10)
        self.assertAlmostEqual(c[predicted[:,1].argmax()],c[reference[:,1].argmax()],places=2)
        self.assertGreater(predicted[:,1].max(),.98)

    def test_survey_guide_prior_retains_a_narrow_band_between_traces(self):
        e,c = np.array([450.,475.,500.]),np.array([1.3,1.4,1.5])
        efficiency = np.tile([[.01],[.5],[.01]],(1,3))
        guide = MLSurveyGuide(Path('guide'),e,c,np.ones_like(efficiency),efficiency)
        centre,flanks = guide.samples(475.,c[0],c[-1])
        self.assertEqual((centre,flanks),(1.4,[1.3,1.5]))
        support = []
        for energy in e:
            for index in (0,2):
                p = workbench.GridPoint(c[index],workbench.ScanJob(1,energy))
                result = SimpleNamespace(transmission_percent=.01,beamline_flux=100.,
                    resolving_power=2000.,spot_hor_um=10.,spot_ver_um=20.)
                support.append(workbench.GridValue(p,result))
        target = workbench.GridPoint(centre,workbench.ScanJob(1,475.))
        old = workbench.AdaptiveSurrogate(support).predict([target])['beamline_flux'][0]
        new = workbench.AdaptiveSurrogate(support,guide).predict([target])['beamline_flux'][0]
        self.assertGreater(new,40*old)
    def test_design_and_transport_share_the_fixed_exit_solution(self):
        q = np.array([.012, .003, .001])
        c = np.array([1.13, 2.25, 6.5])
        alpha, beta = grating_grazing_angles(q, c)
        for term, focus, a, b in zip(q, c, alpha, beta):
            tangent = brentq(lambda x: math.sqrt(1.-x*x)-math.sqrt(max(0.,1.-(focus*x)**2))-term,
                             0.,1./focus,xtol=1.e-15)
            self.assertAlmostEqual(a, math.asin(tangent), places=11)
            self.assertAlmostEqual(b, math.asin(focus*tangent), places=11)
        p = SX700Parameters()
        energies = 1239.8419843320026e-6 * p.groove_density_l_mm * p.diffraction_order/q
        normal_a, normal_b = solve_alpha_beta(energies, c, p)
        np.testing.assert_allclose(normal_a,np.pi/2.-alpha)
        np.testing.assert_allclose(normal_b,beta-np.pi/2.)
        self.assertTrue(math.isnan(grating_grazing_angles(.9,1.02)[0]))

    def test_clearance_excludes_a_full_beam_from_reachable_intervals(self):
        geometry = {'full_beam_ok':np.array([[True,True,False,True],[False,False,False,True]]),
                    'distance_critical':np.array([[False,True,False,False],[False,False,False,True]])}
        self.assertEqual(reachable_energy_intervals([100.,200.,300.,400.],geometry),
                         [[100.,100.],[400.,400.]])

    def test_uniform_profile_and_box_have_the_same_transmitted_fraction(self):
        p = SX700Parameters(beam_height_mm=3.)
        energies,c = np.linspace(320.,1400.,9),np.linspace(1.3,4.,8)
        box = geometry_arrays(energies,c,p)['throughput_fraction']
        p.incident_profile = {'y_mm':[-1.5,1.5],'cdf':[0.,1.]}
        traced = geometry_arrays(energies,c,p)['throughput_fraction']
        np.testing.assert_allclose(traced,box,atol=1.e-13)

    def test_refinement_preserves_coverage_and_never_uses_holdout_as_support(self):
        energies,c = np.array([400.,425.,450.,475.]),np.array([1.1,1.3,1.5,1.7])
        original = np.tile([[5.],[25.],[8.],[2.]],(1,4))
        bundle = dict(energies=energies,c_values=c,harmonic=np.array([1,1,3,3]),metadata={},
            fields={'beamline_flux':original},allowed_mask=np.ones(original.shape,bool),
            exact_mask=np.eye(4,dtype=bool),exact_values=[])
        fine,baseline = refinement_grid(bundle,'beamline_flux')
        points = pick_refinement_points(bundle,fine,baseline,'beamline_flux',12)
        coordinates = {(e,focus) for e,focus,_,_ in points}
        self.assertEqual(len(coordinates),len(points))
        self.assertEqual(set(energies[np.arange(4)]).difference(e for e,_,_,_ in points),set())
        rows = [dict(energy_eV=400.,cff=1.2,harmonic=1,role='support',beamline_flux=20.),
                dict(energy_eV=400.,cff=1.4,harmonic=1,role='validation',beamline_flux=999.)]
        answer,report = refine_map_values(bundle,fine,baseline,rows,'beamline_flux')
        self.assertEqual(report['count'],1)
        self.assertTrue(np.isfinite(answer).all())
        self.assertEqual(answer[np.searchsorted(fine,1.2),0],20.)
        self.assertNotEqual(answer[np.searchsorted(fine,1.4),0],999.)
        np.testing.assert_array_equal(answer[:,2:],baseline[:,2:])

    def test_energy_map_refines_existing_fine_axes_within_each_harmonic(self):
        energy,c = np.arange(450.,491.,10.),np.array([1.3,1.4,1.5])
        refined_c = np.linspace(c[0],c[-1],21)
        flux = np.outer(np.array([2.,1.,3.]),np.arange(1.,6.))
        refined = np.column_stack([np.interp(refined_c,c,column) for column in flux.T])
        mask = np.ones(flux.shape,dtype=bool)
        bundle = dict(energies=energy,c_values=c,harmonic=np.array([1,1,3,3,3]),
                      metadata={},fields={'beamline_flux':flux.copy()},allowed_mask=mask,
                      exact_mask=mask.copy(),validation_mask=np.zeros_like(mask),
                      uncertainty=np.zeros(flux.shape),exact_values=[],
                      refined_c=refined_c,refined_c_fields={'beamline_flux':refined.copy()})
        new_e,new_c = refine_map_axes(bundle,'beamline_flux','Fine')
        np.testing.assert_array_equal(new_e,[450.,455.,460.,470.,475.,480.,485.,490.])
        self.assertTrue(np.isin(refined_c,new_c).all())
        self.assertGreater(len(new_c),len(refined_c))
        expand_map_energies(bundle,new_e,{})
        native = np.isin(new_e,energy)
        np.testing.assert_array_equal(bundle['fields']['beamline_flux'][:,native],flux)
        self.assertFalse(bundle['exact_mask'][:,~native].any())
        _,values = refinement_grid(bundle,'beamline_flux',target_c=new_c)
        self.assertEqual(values.shape,(len(new_c),len(new_e)))
        points = pick_refinement_points(bundle,new_c,values,'beamline_flux',40,new_e=new_e[~native],
                                        new_c=new_c[~np.isin(new_c,refined_c)])
        self.assertTrue(any(e not in energy for e,_,_,_ in points))
        self.assertTrue(any(focus not in refined_c for _,focus,_,_ in points))


if __name__ == '__main__':
    unittest.main()
