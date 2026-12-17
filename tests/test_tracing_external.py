"""Opt-in real RAY-UI checks: set BEAMLINE_TEST_RAYUI to its launcher."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from beamline_core import workbench_engine as core
from beamline_core.raypyng_backend import RayPyNGClient
from beamline_core.tracing import TraceRequest
from beamline_workbench.api import default_config, trace_point, run_scan, save_result, load_result


@unittest.skipUnless(os.environ.get('BEAMLINE_TEST_RAYUI'),'External RAY-UI launcher not provided')
class ExternalTracingTests(unittest.TestCase):
    def config(self,directory):
        cfg=default_config()
        cfg.update(rml_path=str(Path(__file__).resolve().parents[1]/'files/ELISA_LB_SH.rml'),
            ray_executable=os.environ['BEAMLINE_TEST_RAYUI'],output_dir=directory,
            energy_min_ev=500.,energy_max_ev=500.,energy_step_ev=10.,c_values=[2.25],
            rays_per_point=4096,mode='PRECISION',optics_mode='fast',max_ray_processes=1,adaptive_rays=False)
        return cfg

    def test_both_external_transports_and_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=self.config(d)
            request=TraceRequest(Path(cfg['rml_path']),500.,4096,('DetectorAtFocus',),
                                 parameters={'c_factor':2.25},optics={'optics_mode':'fast'})
            results=[trace_point(request,cfg,engine=backend)['DetectorAtFocus'] for backend in ('rayui','raypyng')]
            self.assertAlmostEqual(results[0].source_flux_per_s/results[1].source_flux_per_s,1.,places=8)
            for result in results:
                self.assertGreater(result.surviving_count,0)
                self.assertAlmostEqual(result.photon_weights_per_s.sum()/result.metrics['beamline_flux'],1.,places=8)
                self.assertAlmostEqual(result.statistical_weights.sum()/result.emitted_count,
                                       result.metrics['transmission_percent']/100.,places=8)

    def test_scan_callbacks_and_saved_result(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=self.config(d);events=[]
            bundle=run_scan(cfg,event_callback=events.append,engine='raypyng')
            loaded=load_result(save_result(bundle,d))
            self.assertEqual(loaded['metadata']['backend']['version'],'2.0.0a3')
            np.testing.assert_array_equal(loaded['fields']['beamline_flux'],bundle['fields']['beamline_flux'])
            self.assertTrue(events)

    def test_blocked_wait_timeout_cleans_up_real_processes(self):
        client=RayPyNGClient(Path(os.environ['BEAMLINE_TEST_RAYUI']))
        with client:
            with self.assertRaises(core.RayUITimeoutError):
                client._receive('deliberately idle wait',.01)
        self.assertIsNone(client.process)
        self.assertTrue(client.process_tree_verified)


if __name__=='__main__':
    unittest.main()
