import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from beamline_core import workbench_engine as engine


class DCMPointTests(unittest.TestCase):
    def test_internal_point_proposal_and_mirror_intersections(self):
        folder = Path(__file__).resolve().parents[1] / 'files/rml/Section_12'
        quiet = lambda *_: None
        for path in sorted(folder.glob('U17-DCM-*.rml')) + [folder / 'UE48-PGM-CAT.rml']:
            with self.subTest(path=path.name), tempfile.TemporaryDirectory() as output:
                dcm = '-DCM-' in path.name
                document = engine.inspect_rml(path)
                cfg = engine._diagnostic_trace_config(
                    dict(rml_path=str(path), output_dir=output, optics_mode='accurate',
                         adaptive_rays=False), 8192, engine='internal')
                with patch.object(engine, '_heat_undulator_sample', wraps=engine._heat_undulator_sample) as sample:
                    geom, options, packets = engine._internal_launch(
                        document, cfg, 3000 if dcm else 650, None if dcm else 2.25, 3, quiet, quiet, 0)
                self.assertTrue(sample.called)
                self.assertTrue(all(call.kwargs['sample_rings'] == dcm for call in sample.call_args_list))
                if not dcm:
                    continue
                target = engine._experiment_point(document)[0]
                def hits(elements):
                    return engine._internal_transport(elements, options, packets, target,
                                                      Path(output), quiet, quiet)[0]
                fast = hits(geom)
                reference = hits([dict(el, fast_intersection=False) for el in geom])
                self.assertGreater(len(fast), 0)
                np.testing.assert_allclose(fast[:, :2], reference[:, :2], rtol=0, atol=1e-5)
                np.testing.assert_array_equal(fast[:, 2], reference[:, 2])
                np.testing.assert_allclose(fast[:, 3].sum(), reference[:, 3].sum(), rtol=1e-7)
