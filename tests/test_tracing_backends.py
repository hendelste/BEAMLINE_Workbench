"""Contracts for optional tracing without requiring external RAY-UI."""
import io
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from beamline_core import tracing
from beamline_core import workbench_engine as core
from beamline_core.raypyng_backend import RayPyNGClient
from beamline_workbench import api


class TracingTests(unittest.TestCase):
    def test_optional_dependency_errors(self):
        with patch.object(tracing.sys,'version_info',(3,11)):
            with self.assertRaisesRegex(RuntimeError,'Python 3.12'):
                tracing.require_raypyng()
        with patch.object(tracing.sys,'version_info',(3,12)), patch.object(tracing,'version',side_effect=tracing.PackageNotFoundError):
            with self.assertRaisesRegex(RuntimeError,'beamline-workbench'):
                tracing.require_raypyng()
        with patch.object(tracing.sys,'version_info',(3,12)), patch.object(tracing,'version',return_value='2.0.0a3'):
            with self.assertRaisesRegex(RuntimeError,'2.0.0a4'):
                tracing.require_raypyng()

    def test_base_import_does_not_import_optional_or_gui(self):
        subprocess.run([sys.executable,'-c',
            "import sys; from beamline_workbench import api; assert 'raypyng' not in sys.modules; assert 'tkinter' not in sys.modules"],check=True)

    def test_dispatch_and_positional_callbacks(self):
        cb, preview = lambda event: None, lambda bundle: None
        cfg = api.default_config()
        with patch.object(core,'run_scan',return_value={'metadata':{}}) as execute:
            with patch.object(tracing,'require_raypyng',return_value='2.0.0a4'):
                bundle = api.run_scan(cfg,cb,'cancel',preview,engine='raypyng')
            execute.assert_called_once_with(cfg,event_callback=cb,cancel_file='cancel',preview_callback=preview,engine='raypyng')
            self.assertEqual(bundle['metadata']['backend']['version'],'2.0.0a4')
        with self.assertRaises(ValueError):
            api.run_scan(cfg,engine='unknown')

    def test_internal_dispatch_and_lock_release_on_failure(self):
        cfg=api.default_config()
        with patch.object(core,'_engine_scan',side_effect=RuntimeError('test failure')) as execute:
            with self.assertRaisesRegex(RuntimeError,'test failure'):
                api.run_scan(cfg,engine='internal')
            self.assertEqual(execute.call_args.args[0]['engine'],core._SCAN_INTERNAL)
        self.assertTrue(core._RUN_LOCK.acquire(False));core._RUN_LOCK.release()

    def test_internal_scan_callbacks_and_result_round_trip(self):
        cfg=api.default_config()
        cfg.update(rml_path=str(Path(__file__).resolve().parents[1]/'files/ELISA_LB_SH.rml'),
                   energy_min_ev=500.,energy_max_ev=500.,energy_step_ev=10.,c_values=[2.25],
                   rays_per_point=4096,mode='PRECISION',optics_mode='fast',max_ray_processes=1,
                   adaptive_rays=False)
        events,previews=[],[]
        with tempfile.TemporaryDirectory() as d:
            cfg['output_dir']=d
            bundle=api.run_scan(cfg,events.append,None,previews.append,engine='internal')
            loaded=api.load_result(api.save_result(bundle,d))
            self.assertEqual(loaded['metadata']['backend']['id'],'internal')
            cached=api.run_scan(cfg,engine='internal')
            np.testing.assert_array_equal(cached['fields']['beamline_flux'],bundle['fields']['beamline_flux'])
            np.testing.assert_array_equal(loaded['fields']['beamline_flux'],bundle['fields']['beamline_flux'])
        self.assertTrue(events)

    def test_harmonic_must_match_actual_source_type(self):
        root=Path(__file__).resolve().parents[1]
        request=tracing.TraceRequest(root/'files/ENERGIZE_SH.rml',500.,4096,
                                     ('unused',),harmonic=1)
        for backend in ('internal','rayui','raypyng'):
            with self.subTest(backend=backend), patch.object(tracing,'require_raypyng'):
                with self.assertRaisesRegex(ValueError,'this RML uses Dipole'):
                    api.trace_point(request,engine=backend)
        with patch.object(core,'_prepared_trace_rml') as prepare:
            with self.assertRaisesRegex(ValueError,'undulator source'):
                core._native_point(api.inspect_rml(request.rml_path),{},500.,2.25,1,'unused')
            prepare.assert_not_called()
        tracing.validate_harmonic('Undulator',1)
        tracing.validate_harmonic('Dipole',None)

    def test_comparison_cases_match_their_source_types(self):
        root=Path(__file__).resolve().parents[1]
        manifest=json.loads((root/'benchmarks/tracing_cases.json').read_text())
        for case in manifest['cases']:
            document=api.inspect_rml(root/'files'/case['input'])
            tracing.validate_harmonic(document['source']['type'],case.get('harmonic'))

    def test_trace_normalization_and_missing_absolute_flux(self):
        result=tracing.TraceResult([[1,2]],[[0,0,2]],[500],[.5],10,'local XY',{'id':'test'})
        np.testing.assert_array_equal(result.directions,[[0,0,1]])
        self.assertIsNone(result.photon_weights_per_s)
        self.assertIsNone(result.source_flux_per_s)
        self.assertEqual(result.surviving_count,1)
        for bad in ([[float('nan'),2]],):
            with self.assertRaises(ValueError):
                tracing.TraceResult(bad,None,[500],[1],10,'local',{})
        for weights in ([-1],[float('inf')]):
            with self.assertRaises(ValueError):
                tracing.TraceResult([[1,2]],None,[500],weights,10,'local',{})
        with self.assertRaises(ValueError):
            tracing.TraceResult([[1,2]],[[0,0,0]],[500],[1],10,'local',{})

    def test_backend_cache_separation(self):
        path=Path(__file__).resolve().parents[1]/'files/ELISA_LB_SH.rml'
        cfg=api.default_config();cfg['rml_path']=str(path)
        info=core.inspect_beamline(path); grating=core.inspect_grating(path)
        a=core.cache_context(info,grating,4096,config=cfg,fingerprints={},overrides={},backend='rayui')
        b=core.cache_context(info,grating,4096,config=cfg,fingerprints={},overrides={},backend='raypyng')
        self.assertNotEqual(a,b)
        self.assertNotEqual(core.result_paths(info,'PRECISION',cfg,overrides={},backend='rayui'),
                            core.result_paths(info,'PRECISION',cfg,overrides={},backend='raypyng'))

    def client(self):
        client=RayPyNGClient(Path('unused'))
        client._remember_owned_processes=MagicMock()
        return client

    def test_rpc_errors_timeout_cancellation_and_closed_stream(self):
        client=self.client()
        client._lines.put('WORKBENCH_RPC '+json.dumps(dict(ok=False,error='bad export')))
        with self.assertRaisesRegex(core.RayUIError,'bad export'):
            client._receive('export',1)
        with self.assertRaises(core.RayUITimeoutError):
            client._receive('trace',.001)
        import threading
        client.cancel_event=threading.Event();client.cancel_event.set()
        with self.assertRaises(core.CalculationCancelled):
            client._receive('trace',1)
        client.cancel_event=None;client._lines.put(None)
        with self.assertRaises(core.RayUIProcessClosedError):
            client._receive('trace',1)

    def test_failed_graceful_quit_terminates_and_verifies_tree(self):
        client=self.client();process=MagicMock();client.process=process
        process.poll.return_value=None
        process.wait.side_effect=[subprocess.TimeoutExpired('quit',1),None]
        client._finish_owned_processes=MagicMock()
        client.close()
        process.terminate.assert_called_once()
        client._finish_owned_processes.assert_called_once()
        self.assertIsNone(client.process)

    def test_unverified_tree_does_not_clear_process(self):
        client=self.client();client.process=MagicMock();client.process.poll.return_value=0
        client._finish_owned_processes=MagicMock(side_effect=core.RayUIError('unverified tree'))
        with self.assertRaisesRegex(core.RayUIError,'unverified'):
            client.close()
        self.assertIsNotNone(client.process)

    def test_export_and_result_translation(self):
        client=self.client();client._rpc=MagicMock(return_value=True)
        self.assertEqual(client.single_reply_command('export','"Detector" "RawRaysOutgoing" "/tmp/a b" "point_"'),
                         'export path: /tmp/a b')
        self.assertEqual(client._rpc.call_args.args[:2],('export',['Detector','RawRaysOutgoing','/tmp/a b','point_']))
        self.assertFalse(client.supports_raw_tables('Source'))

    def test_release_worker_uses_public_api(self):
        from beamline_core import raypyng_worker
        import types
        runner=MagicMock();runner.run.return_value=runner
        client=MagicMock();client.export_items.return_value=['RawRaysOutgoing']
        client.load.return_value=True;client.trace.return_value=True
        client.results.return_value=['Detector_flux=12','Detector_spotSize=0.1']
        module=types.ModuleType('raypyng.runner')
        module.RayUIRunner=MagicMock(return_value=runner)
        module.RayUIAPI=MagicMock(return_value=client)
        requests='\n'.join(json.dumps(dict(method=m,args=a)) for m,a in
                           [('load',['/tmp/input.rml']),('trace',[]),('results',['Detector'])])+'\nquit\n'
        output=io.StringIO()
        with patch.dict(sys.modules,{'raypyng':types.ModuleType('raypyng'),'raypyng.runner':module}), \
             patch.object(tracing,'require_raypyng'),patch.object(sys,'argv',['worker','/tmp/rayui',json.dumps(dict(command=['/tmp/xvfb','-a','/tmp/native','-b'],cwd='/tmp'))]), \
             patch('os.chdir') as chdir, \
             patch.object(sys,'stdin',io.StringIO(requests)),patch.object(sys,'stdout',output):
            self.assertEqual(raypyng_worker.main(),0)
        client.load.assert_called_once_with('/tmp/input.rml');client.trace.assert_called_once()
        replies=[json.loads(line[len('WORKBENCH_RPC '):]) for line in output.getvalue().splitlines()]
        self.assertEqual(replies[-1]['value'],'Detector_flux=12,Detector_spotSize=0.1')
        runner.kill.assert_called_once()
        chdir.assert_called_once_with('/tmp')
        self.assertEqual(runner._full_path,'/tmp/xvfb')
        self.assertEqual(runner._options,['-a','/tmp/native','-b'])

    def test_csv_units_and_malformed_export(self):
        client=MagicMock();client.single_reply_command.return_value='export path: /tmp'
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'point_D-RawRaysOutgoing.csv'
            path.write_text('sep=;\nD_OX;D_OY;D_EN;D_S0\ncm;um;keV;ph/s\n2;3000;0.5;10\n')
            data=core._native_xy_raw(client,'D',Path(d),False)
            np.testing.assert_allclose(data,[[20,3,500,10]])
            path.write_text('invalid\n')
            with self.assertRaisesRegex(ValueError,'delimiter'):
                core._native_xy_raw(client,'D',Path(d),False)


if __name__=='__main__':
    unittest.main()
