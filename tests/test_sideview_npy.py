"""Numerical invariants of the streaming SideView reduction."""
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from beamline_core import workbench_engine as engine


class SideViewNpyTests(unittest.TestCase):
    def test_histograms_match_original_blockwise_sum_exactly(self):
        # Exercise a partial plane tile, a partial ray block and reverse propagation.
        rays = np.random.default_rng(42).normal(size=(8209, 5)).astype('<f8')
        rays[:, 4] = np.abs(rays[:, 4])
        stats = dict(count=len(rays), reference_z_mm=2., covariance=np.eye(6),
                     sum_weights=rays[:, 4].sum())
        result = engine._trace_projected_density(io.BytesIO(rays.tobytes()), stats, -8.,
                                                 planes=19, bins=37)
        for dim, axis in enumerate(('x', 'y')):
            for col, z in enumerate(result['z_mm']):
                values = rays[:, dim] + rays[:, dim + 2] * (z - 2.)
                low, high = values.min(), values.max()
                pad = max(1.e-9, max(abs(low), abs(high)) * 1.e-12)
                low, high = low - pad, high + pad
                width = (high - low) / 37
                indices = np.clip(((values - low) / width).astype(np.int64), 0, 36)
                counts = np.zeros(37)
                for start in range(0, len(rays), 8192):
                    block = slice(start, start + 8192)
                    counts += np.bincount(indices[block], weights=rays[block, 4], minlength=37)
                np.testing.assert_array_equal(result[axis]['values'][col], counts / width)
                np.testing.assert_array_equal(result[axis]['bin_edges_mm'][col],
                                              low + np.arange(38) * width)

    def test_alignment_checks_holdout_and_directions(self):
        ids = np.array([4, 3, 2, 1])
        positions = np.zeros((4, 3))
        directions = np.tile([0., 0., 1.], (4, 1))
        previous = [dict(id=i, position_mm=[i, 0., -1.], direction=[0., 0., 1.])
                    for i in reversed(ids)]
        positions[:, 0] = ids - 0.1

        def check():
            return engine._trace_alignment_check(
                positions, ids, np.zeros(3), np.eye(3), previous,
                allow_sx700_registration=True, local_directions=directions)

        origin, report = check()
        np.testing.assert_allclose(origin, [0.1, 0., 0.])
        self.assertEqual(report['checked_rays'], 2)
        directions[-1, 0] = 0.01
        with self.assertRaisesRegex(ValueError, 'directions disagree'):
            check()
        directions[-1, 0] = 0.
        positions[-1, 0] += 0.02
        with self.assertRaisesRegex(ValueError, 'trajectory residual'):
            check()

    def test_buffered_and_mapped_tables_have_same_blocks(self):
        fields = ('RN', 'OX', 'OY', 'OZ', 'DX', 'DY', 'DZ', 'S0')
        rays = np.zeros(8193, dtype=[(name, '<f8') for name in fields])
        rays['RN'] = np.arange(len(rays))
        rays['DZ'] = 1.
        rays['S0'] = 0.5
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'rays.npy'
            np.save(path, rays)
            small = list(engine._trace_table_blocks(path, 'test', None))
            self.assertEqual([len(a) for a in small], [8192, 1])
            # Sparse padding selects the mapped path without a large fixture.
            with path.open('r+b') as handle:
                handle.truncate(17 * 1024**2)
            mapped = list(engine._trace_table_blocks(path, 'test', None))
            self.assertEqual(len(small), len(mapped))
            for a, b in zip(small, mapped):
                np.testing.assert_array_equal(a, b)
            np.save(path, np.zeros(1))
            with self.assertRaisesRegex(ValueError, 'array layout'):
                list(engine._trace_table_blocks(path, 'test', None))
