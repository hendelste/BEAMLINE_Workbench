import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from beamline_core import workbench_gui as desktop
from beamline_core import workbench_engine as workbench
from beamline_core.misalignment import quadratic_coefficients, quadratic_stencil, transform_pose


class MisalignmentTests(unittest.TestCase):
    def test_blank_alignment_fields_use_zero_but_other_values_are_applied(self):
        reference = np.array([[0., 0., 0., 0., 0., 0., .1, .06]])
        tab = SimpleNamespace(reference=reference, values=[[' ', '', '0,05', '', '', '', '0.2', ' ']])
        delta = desktop._MisalignmentTab.input_changes(tab)
        np.testing.assert_allclose(delta + reference, [[0., 0., .05, 0., 0., 0., .2, 0.]])
        tab.values[0][7] = '-1'
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            desktop._MisalignmentTab.input_changes(tab)
        tab.values.insert(0, ['0']*8)
        tab.reference = np.vstack((np.zeros(8), reference))
        np.testing.assert_array_equal(desktop._MisalignmentTab.input_changes(tab, 1), np.zeros((1, 8)))

    def test_radius_editor_starts_at_rml_values_and_blank_means_zero_curvature(self):
        tab = SimpleNamespace(components=[{'name': 'M3'}], radius_reference={0: (549.7, 351706.)},
                              radius_values={0: ['549,7', '351706']})
        self.assertEqual(desktop._MisalignmentTab.radius_overrides(tab, 1), {})
        tab.radius_values[0][1] = ' '
        self.assertEqual(desktop._MisalignmentTab.radius_overrides(tab, 1), {1: (549.7, math.inf)})

    def test_pose_increment_uses_the_local_axes(self):
        basis = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        origin, rotated = transform_pose(np.zeros(3), basis,
                                         np.array([.5, 0., 0., 0., 0., math.pi*500., 0., 0.]))
        np.testing.assert_allclose(origin, [0., .5, 0.])
        np.testing.assert_allclose(rotated[:, 0], [-1., 0., 0.], atol=1.e-12)

    def test_quadratic_stencil_recovers_squared_and_mixed_terms(self):
        first, second, probe = quadratic_stencil(np.array([.5, 2.]))
        x, y = probe.T
        values = 10. + 2.*x - y + 3.*x*x + 5.*x*y - 2.*y*y
        np.testing.assert_allclose(quadratic_coefficients(values, first, second), [.75, 5., -8.])

    def test_selectable_observation_planes_use_the_same_source_and_stop_at_target(self):
        files = Path(__file__).resolve().parents[1] / 'files'
        energize = workbench.inspect_rml(files/'rml/Section_15/ENERGIZE_SH.rml')
        energize_planes = workbench._misalignment_observations(energize)
        self.assertEqual([name for _, name in energize_planes], ['Aperture', 'Aperture 1', 'Slit', 'Diode', 'Detector'])
        self.assertEqual(workbench._misalignment_default_observation(energize, energize_planes)[1], 'Detector')
        path = files/'rml/Section_08/NAP-LEEM_SH_gaussU.rml'
        document = workbench.inspect_rml(path)
        planes = workbench._misalignment_observations(document)
        self.assertEqual([name for _, name in planes], ['AU1', 'Slit Horizontal', 'Slit Energy', 'Sample'])
        self.assertEqual(workbench._misalignment_default_observation(document, planes)[1], 'Sample')
        fallback = dict(document, components=document['components'][:-1])
        self.assertEqual(workbench._misalignment_default_observation(fallback, planes[:-1])[1], 'Slit Energy')

        with TemporaryDirectory() as output:
            config = dict(workbench.DEFAULT_CONFIG, rml_path=str(path), output_dir=output)
            cancel = lambda: None
            launch = workbench._misalignment_launch(document, config, 500., 2.25, 3, 32768, cancel)
            positions = launch[2].position.copy()
            flux = []
            for name in ('AU1', 'Slit Energy'):
                target = next(i for i, label in planes if label == name)
                with patch.object(workbench, '_misalignment_launch', side_effect=AssertionError('source was relaunched')):
                    prepared = workbench._misalignment_prepare(document, config, 500., 2.25, 3, cancel,
                                                               target=target, launch=launch, quadratic='all')
                model, geometry, _, packets, reference, _ = prepared
                self.assertEqual(geometry[-1]['name'], name)
                self.assertIs(packets, launch[2])
                self.assertEqual(len(model.planes), target)
                precise = workbench._misalignment_precise(prepared, np.zeros_like(reference), cancel, footprint=True)
                self.assertGreater(precise['flux'], 0.)
                self.assertEqual(np.isfinite(precise['resolution']), name == 'Slit Energy')
                for incident, transmitted in ((model.reference_incident, model.reference_footprint),
                                               (precise['incident_footprint'], precise['footprint'])):
                    passed = workbench._heat_acceptance(geometry[-1], incident[:,0], incident[:,1])
                    np.testing.assert_array_equal(incident[passed], transmitted)
                if name == 'AU1':
                    np.testing.assert_allclose(model.reference['flux'], precise['flux'], rtol=.01)
                    np.testing.assert_allclose(model.reference['spot_x'], precise['spot_x'], rtol=.01)
                else:
                    maximum_y = geometry[-1]['dimensions']['opening_height_mm']/2.
                    for hits in (model.reference_footprint, precise['footprint']):
                        self.assertGreater(len(hits), 0)
                        self.assertLessEqual(np.max(abs(hits[:, 1])), maximum_y)
                    self.assertGreater(np.max(abs(precise['incident_footprint'][:,1])), maximum_y)
                    self.assertGreater(len(model.reference_incident), len(model.reference_footprint))
                    self.assertEqual(workbench._misalignment_opening(geometry[-1])[0]['height'], 2.*maximum_y)
                flux.append(precise['flux'])
            self.assertLess(flux[1], flux[0])
            np.testing.assert_array_equal(launch[2].position, positions)

    def test_nap_leem_m2_preview_agrees_with_a_paired_trace(self):
        path = Path(__file__).resolve().parents[1] / 'files/rml/Section_08/NAP-LEEM_SH_gaussU.rml'
        document = workbench.inspect_rml(path)
        with TemporaryDirectory() as output:
            config = dict(workbench.DEFAULT_CONFIG, rml_path=str(path), output_dir=output)
            prepared = workbench._misalignment_prepare(document, config, 500., 2.25, 3, lambda: None)
            model, geometry, _, _, reference, _ = prepared
            m2 = next(i for i, element in enumerate(geometry[1:]) if element['name']=='M2')
            np.testing.assert_allclose(reference[m2], [0., 0., 0., 0., 0., 0., .1, .06])
            changes = np.zeros_like(reference)
            changes[m2, 7] = .5
            with (patch.object(workbench, '_internal_transport', side_effect=AssertionError('preview traced')),
                  patch.object(workbench, '_misalignment_path', side_effect=AssertionError('preview rebuilt probes'))):
                result = model.evaluate(changes, workbench._heat_acceptance)
            traced_reference = workbench._misalignment_precise(prepared, np.zeros_like(changes), lambda: None)
            traced = workbench._misalignment_precise(prepared, changes, lambda: None)
            relative = result['resolution'] / model.reference['resolution']
            traced_relative = traced['resolution'] / traced_reference['resolution']
            self.assertLess(relative, .8)
            self.assertLess(abs(relative-traced_relative), .08)
            self.assertGreater(traced['flux'], 0.)
            self.assertIsNotNone(model.toroid)
            linear_model, *_ = workbench._misalignment_prepare(document, config, 500., 2.25, 3,
                                                              lambda: None, quadratic=False)
            for preview, exact, linear in ((model.reference, traced_reference, linear_model.reference),
                                          (result, traced, linear_model.evaluate(changes, workbench._heat_acceptance))):
                self.assertLess(abs(preview['spot_x']-exact['spot_x']), .5*abs(linear['spot_x']-exact['spot_x']))
            composed_prepared = workbench._misalignment_prepare(document, config, 500., 2.25, 3,
                                                               lambda: None, quadratic='all')
            composed = composed_prepared[0]
            self.assertEqual(len(composed.planes), len(geometry)-1)
            with (patch.object(composed.planes[m2-1], 'apply', side_effect=AssertionError('preview rebuilt upstream phase')),
                  patch.object(workbench, '_misalignment_path', side_effect=AssertionError('preview traced'))):
                edited = composed.evaluate(changes, workbench._heat_acceptance, footprint=True)
            self.assertEqual(edited['footprint'].shape[1], 3)
            self.assertAlmostEqual(edited['footprint'][:, 2].sum()/edited['flux'], 1.)
            self.assertAlmostEqual(composed.reference_footprint[:, 2].sum()/composed.reference['flux'], 1.)
            for preview, exact in ((composed.reference, traced_reference), (edited, traced)):
                self.assertLess(abs(preview['spot_x']-exact['spot_x']), .6)
            final_toroid = next(i for i, element in enumerate(geometry) if element['name']=='Toroid')
            sagittal, meridional = workbench._misalignment_radii(document['components'][final_toroid])
            radii = {final_toroid: (.99*sagittal, 1.01*meridional)}
            with (patch.object(workbench, '_internal_launch', side_effect=AssertionError('radius relaunched')),
                  patch.object(workbench, '_internal_transport', side_effect=AssertionError('radius preview traced'))):
                radius_preview = workbench._misalignment_radius_preview(composed_prepared, radii, 'all', lambda: None)
            traced_radius = workbench._misalignment_precise(prepared, np.zeros_like(changes), lambda: None, radii=radii)
            self.assertGreater(abs(traced_radius['spot_x'] - traced_reference['spot_x']), 1.)
            for key in ('spot_x', 'spot_y', 'resolution'):
                self.assertAlmostEqual(radius_preview.reference[key]/traced_radius[key], 1., delta=.06)
            self.assertNotIn('misalignment_surface', geometry[final_toroid])


if __name__ == '__main__':
    unittest.main()
