import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from beamline_core import workbench_engine as engine


class TraceModeTests(unittest.TestCase):
    def test_fluxonly_requires_explicit_support_and_binary_tables(self):
        client = engine._SideViewRayClient(Path("dedicated-server"))
        client._write = Mock()
        client.getparam = Mock(side_effect=lambda *_: client._read_stdout())
        client._remember_owned_processes = Mock()
        client.command = Mock(return_value=[])
        raw = b'rawdata "<element>" RawRaysOutgoing\n'
        modes = b'trace [noanalyze|noanalyse|fluxonly]\n'
        for help_text, expected in ((raw + modes, 'fluxonly'), (raw, ''), (modes, '')):
            client.process = Mock(stdout=io.BytesIO(help_text))
            assert client.supports_raw_tables('source') == (raw in help_text)
            client.trace()
            client.command.assert_called_with("trace", expected, timeout_s=engine.TRACE_TIMEOUT_S)


class SideViewSessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'beam.rml'
        self.path.write_text('<lab><param id="profileFile">data.dat</param></lab>')
        self.resource = self.path.with_name('data.dat')
        self.config = {'optics_mode': 'fast'}
        self.session = engine.SideViewSession()
        self.addCleanup(self.session.close)
        for name, value in [('RAY_BACKGROUND_EXE', self.path.with_name('rayui')),
                            ('ray_thread_policy', Mock(return_value={})),
                            ('_SideViewRayClient', Mock(side_effect=self.client))]:
            target = patch.object(engine, name, value)
            target.start()
            self.addCleanup(target.stop)

    @staticmethod
    def client(*args, **kwargs):
        client = Mock(_raw_advertised=True, _xml_backend=False)
        client.process.poll.return_value = None
        return client

    def connection(self):
        return self.session.connect(self.path, 'input', self.path, self.config)

    def test_reuse_and_invalidation(self):
        with self.connection() as (first, reused):
            self.assertFalse(reused)
        with self.connection() as (second, reused):
            self.assertTrue(reused)
            self.assertIs(first, second)
        first.load.assert_called_once_with(self.path)
        self.resource.write_bytes(b'changed')
        with self.connection() as (third, reused):
            self.assertFalse(reused)
            first.close.assert_called_once()
        third.process.poll.return_value = 1
        with self.connection() as (_, reused):
            self.assertFalse(reused)
        self.path.write_text('<lab/>')
        with self.connection() as (_, reused):
            self.assertFalse(reused)
        self.config['optics_mode'] = 'accurate'
        with self.connection() as (_, reused):
            self.assertFalse(reused)

    def test_failed_or_legacy_request_releases_client(self):
        with self.assertRaises(engine.CalculationCancelled):
            with self.connection() as (client, _):
                raise engine.CalculationCancelled()
        client.close.assert_called_once()
        with self.connection() as (legacy, reused):
            self.assertFalse(reused)
            legacy._raw_advertised = False
        legacy.close.assert_called_once()
        self.assertIsNone(self.session.client)

    def test_prepare_and_immediate_trace_share_one_session_even_after_setup_failure(self):
        path = self.path.with_suffix('.json')
        path.write_text(json.dumps(dict(config={}, energy_eV=800, c_factor=1.5, number_rays=8192)))
        for error in (None, ValueError('bad input')):
            requests = io.StringIO(json.dumps([str(path), None]) + '\n["job","out"]\n')
            with patch.object(engine.sys, 'stdin', requests), patch.object(
                    engine, 'capture_traced_sideview', return_value=True, side_effect=error) as prepare, patch.object(
                    engine, '_worker_event') as event, patch.object(
                    engine, 'run_sideview_trace_worker', return_value=0) as trace:
                self.assertEqual(engine.run_sideview_session_worker(), 0)
                self.assertTrue(prepare.call_args.kwargs['prepare_only'])
                self.assertIsNone(prepare.call_args.kwargs['output_path'])
                self.assertEqual(event.call_args.args[0]['ready'], error is None)
                trace.assert_called_once_with('job', 'out', session=prepare.call_args.kwargs['session'])

    def test_worker_stops_at_failure(self):
        requests = io.StringIO('["a","b"]\n["c","d"]\n["e","f"]\n')
        with patch.object(engine.sys, 'stdin', requests), patch.object(
                engine, 'run_sideview_trace_worker', side_effect=[0, 130]) as run:
            self.assertEqual(engine.run_sideview_session_worker(), 130)
            self.assertEqual(run.call_count, 2)
            self.assertIs(run.call_args_list[0].kwargs['session'], run.call_args_list[1].kwargs['session'])

    def test_geometry_is_private_and_bound_to_one_point_and_client(self):
        make = Mock(side_effect=lambda: {'frames': [1]})
        point = (800, 1.5, None, 8192, {'mode': 'fast'})
        with self.connection():
            data, reused = self.session.geometry(point, make, cache=True)
            self.assertFalse(reused)
            data['frames'].append(2)
            copy, reused = self.session.geometry(point, make, cache=True)
            self.assertTrue(reused)
            self.assertEqual(copy['frames'], [1])
            make.assert_called_once()
            changed = (825, *point[1:])
            self.assertFalse(self.session.geometry(changed, make, cache=True)[1])
            self.assertFalse(self.session.geometry(point, make, cache=True)[1])
        self.session.close()
        with self.connection():
            self.assertFalse(self.session.geometry(point, make, cache=True)[1])
            self.assertFalse(self.session.geometry(point, make, cache=False)[1])

    def test_scalar_batch_waits_for_barrier_and_falls_back_per_element(self):
        directory = self.path.parent / 'scalars'
        ray = Mock()

        def results(alias):
            if alias == 'end':
                # Files are not available until the target reply.
                (directory / 'scalar_a-ScalarBeamProperties.tsv').write_text(
                    'a_incoming_NO\ta_outgoing_NO\ta_flux\n#\t#\tph/s\n9\t8\t1.23456789012345\n')
                (directory / 'scalar_b-ScalarBeamProperties.csv').write_text(
                    'sep=;\nb_incoming_NO;b_outgoing_NO;b_flux\n8;6;0.7\n')
                (directory / 'scalar_c-ScalarBeamProperties.tsv').write_text(
                    'c_incoming_NO\tc_outgoing_NO\tc_flux\n6\t5\tnan\n')
            return [f'{alias}_flux=0.5']

        ray.results.side_effect = results
        rows = engine._sideview_scalars(ray, directory, ('a', 'b', 'c', 'end'), 'end', True)
        self.assertEqual([call.args[0] for call in ray.results.call_args_list], ['end', 'c'])
        self.assertEqual(dict(rows['a'])['a_flux'], 1.23456789012345)
        self.assertEqual(dict(rows['b'])['b_outgoing_NO'], 6)
        self.assertEqual(dict(rows['c'])['c_flux'], 0.5)

    def test_scalar_timeout_propagates_and_legacy_skips_batch(self):
        ray = Mock()
        ray.single_reply_command.side_effect = engine.RayUITimeoutError('timeout')
        with self.assertRaises(engine.RayUITimeoutError):
            engine._sideview_scalars(ray, self.path.parent / 'batch', ('end',), 'end', True)
        ray.results.assert_not_called()
        ray.results.return_value = ['end_flux=1']
        engine._sideview_scalars(ray, self.path.parent / 'legacy', ('end',), 'end', False)
        ray.single_reply_command.assert_called_once()


class SideViewStartupTests(unittest.TestCase):
    def setUp(self):
        from beamline_core.workbench_gui import BeamlineWorkbench
        app = self.app = BeamlineWorkbench.__new__(BeamlineWorkbench)
        app.busy = app.closing = False
        app._fresh_results = set()
        app.root = Mock()
        app.variables = {'ray_executable': Mock()}
        app.variables['ray_executable'].get.return_value = engine.sys.executable
        app.sideview_tracer = Mock()
        app.sideview_tracer.get.return_value = 'RayUI'
        app.sideview_tracer.set.side_effect = lambda value: setattr(app.sideview_tracer.get, 'return_value', value)
        app.sideview_optics_mode = Mock()
        app.sideview_optics_mode.get.return_value = 'fast'
        app._raw_config = lambda: {'rml_path': 'beam.rml'}
        app.transfer_point = lambda config, energy: config
        app._sideview_trace_request_values = lambda: (800., 1.5, 8192)
        app._sideview_process = Mock()
        self.addCleanup(app._close_sideview_session)

    def test_prepare_only_once_and_release_on_explicit_internal(self):
        app = self.app
        app._prepare_sideview()
        path, output, persistent, _ = app._sideview_process.call_args.args
        self.assertIsNone(output)
        self.assertTrue(persistent)
        self.assertEqual(json.loads(path.read_text())['config']['rml_path'], 'beam.rml')
        app._sideview_session = Mock()
        app._sideview_session.poll.return_value = None
        app._prepare_sideview()
        app.sideview_tracer.set('Internal')
        app._select_sideview_tracer(None)
        self.assertIsNone(app._sideview_session)
        app._prepare_sideview()
        app._sideview_process.assert_called_once()

    def test_missing_launcher_falls_back_and_fresh_run_skips_preparation(self):
        app = self.app
        app.variables['ray_executable'].get.return_value = 'absent-rayui-launcher'
        app._prepare_sideview()
        self.assertEqual(app.sideview_tracer.get(), 'Internal')
        app.variables['ray_executable'].get.return_value = engine.sys.executable
        app._fresh_results.add('sideview')
        app._prepare_sideview()
        self.assertEqual(app.sideview_tracer.get(), 'RayUI')
        app._sideview_process.assert_not_called()

    def test_wave_does_not_fall_back_to_internal_dipole(self):
        app = self.app
        app.rml_document = {'source': {'type': 'Undulator Source'}}
        app.variables['ray_executable'].get.return_value = 'absent-rayui-launcher'
        app._prepare_sideview()
        self.assertEqual(app.sideview_tracer.get(), 'RayUI')
        app._sideview_process.assert_not_called()


class WaveSourceTests(unittest.TestCase):
    def test_wave_uses_spectral_energy_and_rml_harmonic(self):
        source = dict(name='UE49', type='Undulator Source', parameters=[
            dict(id='photonEnergy', text='501'),
            dict(id='photonEnergyAtNthHarmonic', text='500'),
            dict(id='undulatorHarmonic', text='3')])
        self.assertEqual(engine.source_kind(source['type']), 'wave')
        self.assertEqual(engine.source_kind('Gaussian Undulator'), 'undulator')
        self.assertEqual(engine.source_kind('Dipole'), 'dipole')
        description = engine.source_description(dict(source=source))
        self.assertEqual(description['energy_ev'], 501)
        self.assertEqual(description['harmonic'], 3)
        self.assertFalse(description['harmonic_tunable'])
        ray = Mock()
        ray.getparam_float.return_value = 501.
        engine._verify_source_energy(ray, 'UE49', 'wave', 501.)
        ray.getparam_float.assert_called_once_with('UE49', 'photonEnergy')

    def test_wave_scan_preserves_device(self):
        with patch.object(engine, 'energy_grid', return_value=[500., 501.]):
            kind, _, jobs, _ = engine.prepare_source_jobs(Mock(source_type='Undulator Source'))
        self.assertEqual(kind, 'wave')
        self.assertEqual([(j.energy_eV, j.harmonic) for j in jobs], [(500., None), (501., None)])

    def test_wave_binary_phase_projects_to_source_plane(self):
        import numpy as np
        dtype = [(key, '<f8') for key in ('RN','OX','OY','OZ','DX','DY','DZ','S0')]
        rows = np.array([(1, 5, 6, 2, .5, -.5, 1, 7), (2, 0, 0, 0, 0, 0, 0, 0)], dtype=dtype)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.npy'
            np.save(path, rows)
            phase, total = engine._read_source_phase_npy(path, 'UE49')
        self.assertEqual(total, 2)
        np.testing.assert_array_equal(phase, [[4, 7, .5, -.5, 7]])


class SideViewTransportTests(unittest.TestCase):
    def test_complete_frame_and_following_reply(self):
        for buffered in (True, False):
            with self.subTest(buffered=buffered), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'rays.npy'
                client = engine._SideViewRayClient(Path('server'))
                raw = b'rawdata success\n10\n1234567890next reply\n'
                client.process = Mock(stdout=io.BytesIO(raw))
                client._write = Mock(side_effect=lambda *_: client._read_stdout())
                client._next_line = lambda *_: client._lines.get_nowait()
                result = client.receive_raw_table('S', 'RawRaysOutgoing', path, buffered=buffered)
                if buffered:
                    self.assertFalse(path.exists())
                    self.assertEqual(result[0], 10)
                    self.assertEqual(result[1].read(), b'1234567890')
                else:
                    self.assertEqual(result, 10)
                    self.assertEqual(path.read_bytes(), b'1234567890')
                self.assertEqual(client._lines.get_nowait(), 'next reply')

    def test_short_frame_never_published(self):
        client = engine._SideViewRayClient(Path('server'))
        client.process = Mock(stdout=io.BytesIO(b'rawdata success\n20\n123'))
        client._raw_destination = (Path('unused.npy'), True)
        client._read_stdout()
        self.assertEqual(client._lines.get_nowait(), 'rawdata success')
        self.assertIsNone(client._lines.get_nowait())

    def test_compact_json_matches_legacy_conversion(self):
        import numpy as np
        sample = dict(path=Path('ä'), data=[1.2345678901234567, float('nan'), float('inf')],
                      counts=np.array([1, 2]), value=np.float32(.3), coords=(0., 1.))
        expected = engine._cli_json_safe(sample)
        self.assertEqual(json.loads(engine._sideview_json_bytes(sample)), expected)
        with patch.dict('sys.modules', {'orjson': None}):
            self.assertEqual(json.loads(engine._sideview_json_bytes(sample)), expected)

    def test_large_frame_uses_file_even_when_buffered(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'large.npy'
            client = engine._SideViewRayClient(Path('server'))
            size = 16 * 1024**2 + 1
            header = f'rawdata success\n{size}\n'.encode()
            client.process = Mock(stdout=io.BytesIO(header + b'x' * size))
            client._write = Mock(side_effect=lambda *_: client._read_stdout())
            client._next_line = lambda *_: client._lines.get_nowait()
            result = client.receive_raw_table('S', 'RawRaysOutgoing', path, buffered=True)
            self.assertEqual(result, (size, path))
            self.assertEqual(path.stat().st_size, size)
