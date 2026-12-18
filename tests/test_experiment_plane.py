"""Regression tests for the experiment surface shared by the workbench."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beamline_core import workbench_engine as engine
from beamline_core.rml import experiment_index


class ExperimentPlaneTests(unittest.TestCase):
    def test_project_targets(self):
        root = Path(__file__).resolve().parents[1] / 'files' / 'rml'
        for path in root.rglob('*.rml'):
            with self.subTest(path=path.name):
                doc = engine.inspect_rml(path)
                target = engine._experiment_point(doc)
                self.assertEqual(target[1], doc['summary']['target'])
                self.assertEqual(target[1], engine.inspect_beamline(path).target)
                observations = engine._misalignment_observations(doc)
                self.assertIn(target, observations)
                self.assertEqual(target, engine._misalignment_default_observation(doc, observations))
                monitors = [item for item in engine.heatload_elements(doc) if item['experiment']]
                self.assertEqual([item['index'] for item in monitors], [target[0]])

    def test_sample_surface_preserves_heatload_and_overrides_monitor(self):
        components = [dict(type='Dipole', name='Source'), dict(type='ImagePlane', name='Monitor'),
                      dict(type='Plane Mirror', name='Sample')]
        doc = dict(components=components)
        self.assertEqual(engine._experiment_point(doc), (2, 'Sample'))
        sample, = engine.heatload_elements(doc)
        self.assertEqual(sample['kind'], 'mirror')
        self.assertIn('absorbed', sample['quantities'])
        components[-1]['name'] = 'M4'
        self.assertEqual(experiment_index(components), 1)
        components[-1] = dict(type='ImagePlaneBundle', name='Focus')
        self.assertEqual(engine._experiment_point(doc), (2, 'Focus'))
        self.assertEqual(engine._heat_kind(components[-1], 2), 'imageplane')
        components[-1] = dict(type='Aperture', name='Experiment')
        self.assertEqual(experiment_index(components), 2)
        self.assertIsNone(experiment_index(components[:1]))

    def test_native_mirror_reads_incident_surface_axes(self):
        class FakeRay:
            def receive_raw_table(self, element, stream, path):
                self.stream = stream
                np.save(path, np.array([(1., 0., 2., 100., 3.)],
                                       dtype=[(k, float) for k in ('OX','OY','OZ','EN','S0')]))

        ray = FakeRay()
        with TemporaryDirectory() as folder:
            rows = engine._native_incident_sample(ray, 'Sample', Path(folder), True,
                                                  [('Sample_incoming_NO', 1)])
            self.assertEqual(ray.stream, 'RawRaysIncoming')
            np.testing.assert_array_equal(rows, [[1., 2., 100., 3.]])
            with self.assertRaises(engine.RayUIError):
                engine._native_incident_sample(ray, 'Sample', Path(folder), True,
                                               [('Sample_incoming_NO', 2)])
