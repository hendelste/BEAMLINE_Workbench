"""Conditional illumination, sampling and cache isolation in MonoDesign."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from beamline_core import mono_dipole as dipole, workbench_engine as engine
from beamline_core.mono_design_engine import _incident_profile_cache
from beamline_core.gap_tuning import ON_AXIS, PEAK


class IncidentProfiles(unittest.TestCase):
    def test_energy_interpolation_does_not_scale_with_band_flux(self):
        profile = dict(y_mm=[-1., 0., 1.], bands=[
            dict(energy_eV=100., cdf=[0., .2, 1.], flux_ph_s=1.e12),
            dict(energy_eV=200., cdf=[0., .8, 1.], flux_ph_s=1.e10)])
        low = np.full((2, 5), -1.)
        high = np.zeros_like(low)
        high[1] = 1.
        passed = dipole.transmission(profile, [99., 100., 150., 200., 201.], low, high)
        np.testing.assert_allclose(passed[0], [.2, .2, .5, .8, .8])
        np.testing.assert_allclose(passed[1], 1.)

    def test_bands_cover_scan(self):
        edges = dipole.band_edges(30., 2000.)
        self.assertEqual((edges[0], edges[-1]), (30., 2000.))
        self.assertTrue(np.all(np.diff(edges) > 0))
        self.assertLess(np.max(np.diff(edges)/edges[:-1]), .032)
        with self.assertRaises(ValueError):
            dipole.band_edges(20., 2000.)

    def test_statistical_checks_consider_weights_and_replicates(self):
        rays = np.zeros((dipole.MIN_EFFECTIVE*2, 14))
        rays[:, 1] = 1.
        rays[:, 3] = np.repeat(np.linspace(-1., 1., len(rays)//4), 4)
        rays[:, -1] = np.arange(len(rays)) % 4
        effective, error = dipole._quality(rays, 4)
        self.assertEqual(effective, len(rays))
        self.assertEqual(error, 0.)
        rays[::4, 3] += .2
        self.assertGreater(dipole._quality(rays, 4)[1], dipole.MAX_CDF_SE)
        rays[0, 1] = 1.e6
        self.assertLess(dipole._quality(rays, 4)[0], dipole.MIN_EFFECTIVE)

    def test_cache_depends_on_source(self):
        cfg = dict(rays_per_point=65536, undulator_sync=ON_AXIS)
        request = dict(config=cfg, rml_sha256='example', premirror='M2')
        scan = dict(request, dipole_range=[30., 2000.])
        point = dict(example_energy_eV=650., example_c=2.25)
        other = dict(example_energy_eV=750., example_c=1.5)
        key = _incident_profile_cache(scan, point)
        self.assertEqual(key, _incident_profile_cache(scan, other))
        self.assertNotEqual(key, _incident_profile_cache(dict(scan, dipole_range=[80., 2000.]), point))
        self.assertNotEqual(key, _incident_profile_cache(dict(scan, config=dict(cfg, front_height_mm=1.)), point))
        undulator = _incident_profile_cache(request, point)
        self.assertNotEqual(undulator, _incident_profile_cache(request, other))
        self.assertNotEqual(undulator, _incident_profile_cache(dict(request, config=dict(cfg, undulator_sync=PEAK)), point))

    def test_ue48_h3_matches_incoming_rays_before_mirror(self):
        path = Path(__file__).resolve().parents[1]/'files/rml/Section_12/UE48-PGM-CAT.rml'
        doc = engine.inspect_rml(path)
        with tempfile.TemporaryDirectory() as output:
            cfg = engine.validate_config(dict(rml_path=str(path), output_dir=output,
                optics_mode='accurate', front_width_mm=2., front_height_mm=1.,
                rays_per_point=32768, harmonics=[3], max_ray_processes=1))
            controls = engine._internal_scan_controls(doc, cfg)
            mirror = engine._pgm_component_models(doc, controls)['mirror_name']
            request = dict(config=cfg, rml_sha256=doc['rml_sha256'], premirror=mirror)
            def quiet(*args):
                pass
            profile = engine.trace_pgm_incident_profile(request, 650., 2.25, quiet, quiet)
            self.assertEqual(profile['harmonic'], 3)
            point = profile['source_operating_point']
            self.assertEqual(point['synchronization'], ON_AXIS)
            self.assertAlmostEqual(point['resonance_ev'], 650.)
            geo, opts, rays = engine._internal_launch(doc, cfg, 650., 2.25, 3, quiet, quiet, 0)
            index = next(el['index'] for el in geo if el['name'] == mirror)
            observed = []
            def capture(element, packets):
                w = packets.watts/(packets.energy*engine._SR_E)
                observed.append((np.count_nonzero(w > 0.), w.sum()))
            engine._internal_transport(geo, opts, rays, index, Path(output), quiet, quiet,
                                       observe_target_incident=capture)
            self.assertEqual(len(observed), 1)
            self.assertEqual(observed[0][0], profile['number_of_rays'])
            np.testing.assert_allclose(observed[0][1], profile['flux_ph_s'], rtol=1.e-12)
