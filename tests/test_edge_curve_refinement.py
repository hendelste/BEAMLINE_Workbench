from pathlib import Path
import tempfile
import unittest

import numpy as np

from beamline_core import contamination, rml_editing
from beamline_core import workbench_engine as engine
from beamline_core.configuration import DEFAULT_CONFIG


class EdgeCurveRefinementTests(unittest.TestCase):
    def test_refined_curve_preserves_base_grid_and_counts_exact_points(self):
        source = Path(__file__).resolve().parents[1] / 'files' / 'EMIL' / 'UE48-PGM-CAT.rml'
        original = engine.inspect_rml(source)
        index = next(i for i, optic in enumerate(original['components']) if optic['type'] == 'Plane Grating')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / source.name
            film = contamination.settings(True, 'C', 2., 5.)
            path.write_bytes(rml_editing.revised_rml(source.read_bytes(), index, original['components'][index],
                                                    {}, original=source, film=film))
            document = engine.inspect_rml(path)
            config = dict(DEFAULT_CONFIG, rml_path=str(path), output_dir=str(root), c_values=[2.25],
                          energy_min_ev=274., energy_max_ev=310., energy_step_ev=5.,
                          optics_mode='fast', refine_absorption_edges=True)
            grid, detail = engine._scan_energy_sampling(config, document)
            self.assertEqual(detail['edges'], [dict(label='C 1s', energy_eV=284.2)])
            base, _ = engine._scan_energy_sampling(dict(config, refine_absorption_edges=False), document)
            self.assertTrue(np.all(np.isin(base, grid)))
            self.assertEqual(detail['added_points'], len(grid) - len(base))
            self.assertTrue(np.all(np.diff(grid) > 0.))
            np.testing.assert_array_equal(grid[(284. <= grid) & (grid <= 284.4)],
                                          [284., 284.1, 284.2, 284.3, 284.4])
            self.assertGreaterEqual(grid[0], config['energy_min_ev'])
            self.assertLessEqual(grid[-1], config['energy_max_ev'])
            plan = engine.scan_preflight(config, engine._SCAN_INTERNAL)
            self.assertEqual(plan['grid_points'], len(grid))
            self.assertEqual(plan['edge_refinement'], detail)
            effective = engine._edge_curve_config(config, document, engine._SCAN_INTERNAL)
            self.assertEqual(effective['optics_mode'], 'accurate')
            self.assertTrue(engine._fine_optical_energy_scan(effective))

            without_c, clean_detail = engine._scan_energy_sampling(config, original)
            np.testing.assert_array_equal(without_c, base)
            self.assertEqual(clean_detail['added_points'], 0)
