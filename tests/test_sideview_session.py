import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from beamline_core import workbench_engine as engine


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

    def test_worker_stops_at_failure(self):
        requests = io.StringIO('["a","b"]\n["c","d"]\n["e","f"]\n')
        with patch.object(engine.sys, 'stdin', requests), patch.object(
                engine, 'run_sideview_trace_worker', side_effect=[0, 130]) as run:
            self.assertEqual(engine.run_sideview_session_worker(), 130)
            self.assertEqual(run.call_count, 2)
            self.assertIs(run.call_args_list[0].kwargs['session'], run.call_args_list[1].kwargs['session'])
