"""A/B footprint comparisons operate on the original local photon-density cells."""
import copy
import unittest

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from beamline_core.footprint_comparison import common_stages, compare_maps, draw_maps


def record(density, extent=(0, 2, 0, 1)):
    x, y, z, w = extent
    return dict(footprint=dict(extent=extent, density={'Internal': density}),
                metrics={'Internal': dict(beamline_flux=np.mean(density)*(y-x)*(w-z))})


def point(density, extent=(0, 2, 0, 1)):
    source = dict(record([[100.]]), stream='outgoing', target='Source')
    optic = dict(record(density, extent), target='Mirror', local_vertical='Z',
                 stream='incoming', streams={'outgoing': record([[1.]]), 'absorbed':record([[2.]])},
                 observation='Incident on the optical surface')
    return dict(record([[7.]]), target='Sample', experiment_element=2,
                element_footprints={'0':source, '1':optic})


class FootprintComparisonTests(unittest.TestCase):
    def test_subcell_shift_conserves_flux_and_orientation(self):
        points = point([[1, 2]]), point([[3], [4]], (.5, 2.5, 0, 1))
        saved = copy.deepcopy(points)
        pair = compare_maps(points, 1, 'incoming')
        np.testing.assert_array_equal(pair.x, [0,.5,1,2,2.5])
        np.testing.assert_array_equal(pair.y, [0,.5,1])
        np.testing.assert_array_equal(pair.a, [[1,1,2,0],[1,1,2,0]])
        np.testing.assert_array_equal(pair.b, [[0,3,3,3],[0,4,4,4]])
        self.assertTrue(pair.different_grids)
        self.assertEqual(pair.vertical, 'Z')
        self.assertEqual(pair.at(1,.5), (2,4,2))
        self.assertEqual(pair.at(2.5,1), (0,4,4))
        self.assertIsNone(pair.at(-1,.5))
        area = np.outer(np.diff(pair.y), np.diff(pair.x))
        for data, total in zip([pair.a, pair.b, pair.difference], [3,7,4]):
            self.assertAlmostEqual(np.sum(area*data), total)
        reverse = compare_maps(points[::-1], 1, 'incoming')
        np.testing.assert_array_equal(reverse.difference, -pair.difference)
        self.assertEqual(points, saved)

    def test_disjoint_positions_and_zero_reference(self):
        pts = point([[9.]]), point([[9.]], (3, 5, 0, 1))
        pair = compare_maps(pts, 1, 'incoming')
        np.testing.assert_array_equal(pair.difference, [[-9,0,9]])
        zero = point([[0.]])
        pair = compare_maps((zero, pts[0]), 1, 'incoming')
        np.testing.assert_array_equal(pair.difference, pair.b)

    def test_legacy_and_sparse_stages_are_never_substituted(self):
        pts = point([[2.]]), point([[2.]])
        optic = pts[1]['element_footprints']['1']
        self.assertEqual(common_stages(pts, 0), ['outgoing'])
        self.assertEqual(common_stages(pts, 1), ['incoming','outgoing','absorbed'])
        self.assertEqual(common_stages(pts, 2), ['incoming'])
        self.assertEqual(compare_maps(pts, 2, 'incoming').a[0,0], 7.)
        self.assertEqual(compare_maps(pts, 1, 'outgoing').a[0,0], 1.)
        del optic['streams'], optic['stream']
        self.assertEqual(common_stages(pts, 1), ['incoming'])
        with self.assertRaises(ValueError):
            compare_maps(pts, 1, 'outgoing')
        del optic['footprint']
        self.assertFalse(common_stages(pts, 1))
        with self.assertRaises(ValueError):
            compare_maps(pts, 1, 'incoming')
        with self.assertRaises(ValueError):
            compare_maps(pts, 8, 'incoming')

    def test_invalid_or_incompatible_archives(self):
        for changes in (dict(local_vertical='Y'), dict(target='Other'),
                        dict(metrics={'Internal':dict(beamline_flux=99.)}),
                        dict(footprint={'density':{'Internal':[[np.nan]]}, 'extent':[0,1,0,1]}),
                        dict(footprint={'density':{'Internal':[[1.]]}, 'extent':[1,1,0,1]})):
            with self.subTest(changes=changes):
                pts = point([[1.]]), point([[1.]])
                pts[1]['element_footprints']['1'].update(changes)
                with self.assertRaises(ValueError):
                    compare_maps(pts, 1, 'incoming')

    def test_plot_absolute_and_signed_scales(self):
        a,b = point([[2.,5.]]),point([[7.,0.]])
        fig = Figure(figsize=(12,6))
        canvas = FigureCanvasAgg(fig)
        for left, right in ((a,b), (b,b)):
            pair = compare_maps((left,right), 1, 'incoming')
            axes = draw_maps(fig, pair, 'Mirror', 'Incoming', ['first', 'second'])
            canvas.draw()
            plots = [ax.collections[0] for ax in axes]
            self.assertIs(plots[0].norm, plots[1].norm)
            self.assertEqual(plots[0].norm.vmax, 7.)
            self.assertEqual(plots[2].norm.vmax, -plots[2].norm.vmin)
            self.assertEqual(plots[2].norm(0), .5)
            if left is right:
                self.assertTrue(any(t.get_text()=='No difference' for t in axes[2].texts))
            else:
                self.assertEqual(plots[2].norm.vmax,5.)

    def test_log_option_keeps_difference_linear(self):
        points = point([[0., 4.]]), point([[1., 0.]])
        pair = compare_maps(points, 1, 'incoming')
        fig = Figure(figsize=(12,6))
        canvas = FigureCanvasAgg(fig)
        axes = draw_maps(fig, pair, 'Mirror', 'Incoming', ['first', 'second'], log=True)
        canvas.draw()
        self.assertFalse(pair.different_grids)
        left, right, delta = [ax.collections[0].norm for ax in axes]
        self.assertIs(left, right)
        self.assertEqual(left(0.), 0.)
        self.assertAlmostEqual(left(.4), .8)
        self.assertAlmostEqual(delta(2.), .75)

    def test_equal_scale_padding_preserves_local_coordinates(self):
        pt = point([[2.]], (-1, 1, -22, 18))
        pair = compare_maps((pt, pt), 1, 'incoming')
        self.assertEqual(pair.bounds(False), [(-1.,1.),(-22.,18.)])
        self.assertEqual(pair.bounds(True), [(-13.,13.),(-22.,18.)])
        self.assertIsNone(pair.at(3., 0.))
        self.assertEqual(pair.at(.5, 0.), (2.,2.,0.))
