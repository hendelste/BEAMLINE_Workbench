from io import BytesIO
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backend_bases import ResizeEvent
import numpy as np
from PIL import Image

from beamline_core.misalignment_plot import MisalignmentFootprintPlot, MisalignmentPlot, footprint_density


class PlotPanel:
    figure = canvas = None

    def replace(self, figure):
        self.figure = figure
        self.canvas = FigureCanvasAgg(figure)


class MisalignmentPlotTests(unittest.TestCase):
    def test_footprint_pair_preserves_displacement_and_relative_flux(self):
        reference = np.array([[0., 0., 2.], [.001, 0., 1.]])
        edited = reference + [.010, 0., 0.]
        edited[:, 2] *= .5
        (before, after), extent, _ = footprint_density(reference,edited)
        bin_area = (extent[1]-extent[0])*(extent[3]-extent[2])/before.size
        self.assertAlmostEqual(before.sum()*bin_area, 100.)
        self.assertAlmostEqual(after.sum()*bin_area, 50.)
        self.assertLess(np.nonzero(before)[1].max(), np.nonzero(after)[1].min())

    def test_footprint_stretch_and_profiles_leave_the_physical_extent_and_flux_intact(self):
        panel = PlotPanel()
        plot = MisalignmentFootprintPlot(panel, dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        reference = np.array([[-.05, -.01, 2.], [.05, .01, 1.]])
        edited = np.array([[-3.5, -.11, 1.], [3.5, .11, .5]])
        plot.update(reference, edited, 'Preview')
        panel.figure.set_size_inches(7.1, 4.)
        panel.canvas.draw()
        first, second = plot.axes
        self.assertEqual(first.get_aspect(), 'auto')
        self.assertEqual(first.get_xlim(), second.get_xlim())
        self.assertEqual(first.get_ylim(), second.get_ylim())
        self.assertIs(plot.images[0].norm, plot.images[1].norm)
        self.assertTrue(all(axis.get_window_extent().height > 75. for axis in (*plot.axes, *plot.profiles)))
        for pair in plot.steps:
            for step, expected in zip(pair, (100., 50.)):
                values, edges, _ = step.get_data()
                self.assertAlmostEqual(values @ np.diff(edges), expected)

        equal_extent = plot.images[0].get_extent()
        frames = [axis.bbox.bounds for axis in (*plot.axes, *plot.profiles, plot.color.ax)]
        independent_limits = first.get_xlim(), first.get_ylim()
        plot.set_display(equal_scale=True, show_profiles=True)
        origin, dx, dy = first.transData.transform([(0., 0.), (1., 0.), (0., 1.)])
        self.assertAlmostEqual(float(np.linalg.norm(dx-origin)), float(np.linalg.norm(dy-origin)))
        np.testing.assert_allclose([axis.bbox.bounds for axis in (*plot.axes, *plot.profiles, plot.color.ax)], frames)
        self.assertEqual(first.get_xlim(), second.get_xlim())
        self.assertEqual(first.get_ylim(), second.get_ylim())
        self.assertGreater(np.ptp(first.get_ylim()), np.ptp(independent_limits[1]))
        self.assertEqual(plot.images[0].get_extent(), equal_extent)
        fitted_limits = first.get_xlim(), first.get_ylim()
        panel.figure.set_size_inches(9., 4.)
        panel.canvas.draw()
        self.assertLess(np.ptp(first.get_ylim()), np.ptp(fitted_limits[1]))
        panel.figure.set_size_inches(7.1, 4.)
        panel.canvas.draw()
        np.testing.assert_allclose((first.get_xlim(), first.get_ylim()), fitted_limits)
        top_height = first.get_position(original=True).height
        plot.set_display(equal_scale=False, show_profiles=False)
        self.assertEqual((first.get_xlim(), first.get_ylim()), independent_limits)
        self.assertGreater(first.get_position(original=True).height, top_height)
        self.assertTrue(all(not axis.get_visible() for axis in plot.profiles))
        plot.clear('No calculation yet')
        plot.set_display(equal_scale=True, show_profiles=True)
        self.assertTrue(all(not axis.get_visible() for axis in panel.figure.axes))
        plot.update(reference, edited, 'Precise')
        self.assertEqual(first.get_xlim(), second.get_xlim())
        self.assertAlmostEqual(np.ptp(first.get_xlim())/first.bbox.width, np.ptp(first.get_ylim())/first.bbox.height)
        second.set_xlim(-200., 200.)
        second.set_ylim(-20., 20.)
        panel.canvas.draw()
        self.assertAlmostEqual(np.ptp(second.get_xlim())/second.bbox.width, np.ptp(second.get_ylim())/second.bbox.height)
        self.assertTrue(all(axis.get_visible() for axis in panel.figure.axes))

        plot.set_display(equal_scale=False, show_profiles=True)
        self.assertEqual((first.get_xlim(), first.get_ylim()), ((-200., 200.), (-20., 20.)))
        panel.figure.set_size_inches(5.2, 1.73)
        ResizeEvent('resize_event', panel.canvas)._process()
        panel.canvas.draw()
        self.assertGreater(min(axis.get_position().height for axis in plot.axes), .32)
        self.assertGreater(min(axis.get_position().height for axis in plot.profiles), .14)
        renderer = panel.canvas.get_renderer()
        for axis in panel.figure.axes:
            box = axis.get_tightbbox(renderer)
            self.assertGreaterEqual(box.y0, 0.)
            self.assertLessEqual(box.y1, panel.figure.bbox.height)

    def test_footprint_hover_reads_the_displayed_cell_and_current_flux_units(self):
        panel = PlotPanel()
        plot = MisalignmentFootprintPlot(panel, dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        reference = np.array([[-.002, .001, 3.], [.004, -.003, 1.]])
        edited = reference.copy()
        edited[:, 2] *= .5
        plot.update(reference, edited, 'Preview footprint')
        self.assertEqual(plot.grid, 'Fine')
        first, second = plot.axes
        left, right, bottom, top = plot.images[0].get_extent()
        area = (right-left)*(top-bottom)/plot.images[0].get_array().size
        position = 'X = -2 µm   Y = 1 µm'
        self.assertEqual(first.format_coord(-2., 1.), f'{position}\nFlux density = {75./area:.5g} % RML/µm²')
        self.assertEqual(second.format_coord(-2., 1.), f'{position}\nFlux density = {37.5/area:.5g} % RML/µm²')
        self.assertIn('Flux density = 0 % RML/µm²', second.format_coord(right, top))
        self.assertNotIn('Flux density', second.format_coord(right+.01, top))
        self.assertFalse(any(image.get_mouseover() for image in plot.images))

        plot.update(reference, edited* [1., 1., 4.], 'Precise footprint')
        self.assertEqual(second.format_coord(-2., 1.), f'{position}\nFlux density = {150./area:.5g} % RML/µm²')
        plot.update(reference[:0], edited, 'Precise footprint')
        self.assertEqual(second.format_coord(-2., 1.), f'{position}\nFlux density = {75./area:.5g} % edited/µm²')
        plot.clear('No calculation yet')
        self.assertEqual(second.format_coord(-2., 1.), position)

    def test_ray_display_uses_all_hit_positions_and_fine_grid_preserves_flux(self):
        plot = MisalignmentFootprintPlot(PlotPanel(), dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        reference = np.array([[-.05, -.01, 2.], [.05, .01, 1.], [.0301, .0102, 1.]])
        edited = np.array([[-.2, -.11, 1.], [.2, .11, 1.]])
        plot.update(reference, edited, 'Preview footprint')
        self.assertTrue(all(ray_cloud.get_visible() for ray_cloud in plot.rays))
        self.assertTrue(all(not image.get_visible() for image in plot.images))
        for hits, ray_cloud, image in zip((reference, edited), plot.rays, plot.images):
            np.testing.assert_array_equal(ray_cloud.get_offsets(), hits[:, :2]*1000.)
            self.assertIs(ray_cloud.norm, image.norm)
            self.assertEqual(len(ray_cloud.get_array()), len(hits))

        initial_extent = plot.images[0].get_extent()
        fine_shape = plot.images[0].get_array().shape
        plot.set_display(equal_scale=False, show_profiles=True, grid='Standard')
        standard_shape = plot.images[0].get_array().shape
        self.assertEqual(fine_shape, tuple(2*size for size in standard_shape))
        plot.set_display(equal_scale=False, show_profiles=True, mode='Density', grid='Fine')
        self.assertTrue(all(not ray_cloud.get_visible() for ray_cloud in plot.rays))
        for image, total in zip(plot.images, (100., 50.)):
            density = image.get_array()
            self.assertEqual(density.shape, fine_shape)
            self.assertEqual(image.get_extent(), initial_extent)
            self.assertTrue(image.get_visible())
            left, right, bottom, top = initial_extent
            self.assertAlmostEqual(density.sum()*(right-left)*(top-bottom)/density.size, total)

        plot.set_display(equal_scale=False, show_profiles=True, mode='Rays')
        np.testing.assert_array_equal(plot.rays[1].get_offsets(), edited[:, :2]*1000.)
        area = (right-left)*(top-bottom)/plot.images[0].get_array().size
        np.testing.assert_allclose(plot.rays[0].get_array(), np.array([50., 25., 25.])/area)

    def test_incident_footprint_overlays_the_local_opening_and_beamstop(self):
        plot = MisalignmentFootprintPlot(PlotPanel(), dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        rays = np.array([[-.1, -.02, 2.], [.1, .05, 1.]])
        opening = (dict(kind='rectangle', width=.3, height=.08),
                   dict(kind='ellipse', width=.1, height=.01, blocked=True))
        plot.update(rays, rays, 'Preview incident', opening=opening)
        for axis in plot.axes:
            boundary, stop = axis.patches
            self.assertEqual(boundary.get_xy(), (-150., -40.))
            self.assertEqual((boundary.get_width(), boundary.get_height()), (300., 80.))
            self.assertEqual((stop.width, stop.height), (100., 10.))
            self.assertEqual(stop.get_linestyle(), '--')
        plot.update(rays, rays, 'Image plane')
        self.assertFalse(any(axis.patches for axis in plot.axes))
        self.assertIsNone(plot.axes[0].get_legend())

    def test_incident_clipping_uses_photon_weights_and_preserves_the_display_modes(self):
        plot = MisalignmentFootprintPlot(PlotPanel(), dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        reference = np.array([[-.1, 0., 1.], [.4, .3, 9.]])
        edited = np.array([[-.1, .01, 7.], [.4, .1, 3.]])
        accepted = (np.array([True, False]), np.array([True, False]))
        plot.update(reference, edited, 'Incident', accepted=accepted)
        self.assertEqual([axis.get_title(loc='right') for axis in plot.axes], ['Transmitted 10%', 'Transmitted 70%'])
        for hits, passed, clipped in zip((reference, edited), plot.rays, plot.clipped):
            np.testing.assert_array_equal(passed.get_offsets(), hits[:1, :2]*1000.)
            np.testing.assert_array_equal(clipped.get_offsets(), hits[1:, :2]*1000.)
        plot.set_display(equal_scale=False, show_profiles=True, mode='Density')
        self.assertTrue(all(artist.get_visible() for artist in (*plot.images, *plot.clipped)))
        plot.update(reference[:0], edited, 'Incident', accepted=(accepted[0][:0], accepted[1]))
        self.assertEqual(plot.axes[0].get_title(loc='right'), 'Transmitted —')
        plot.update(reference, edited, 'Transmitted')
        self.assertTrue(all(not artist.get_visible() for artist in plot.clipped))
        self.assertTrue(all(not axis.get_title(loc='right') for axis in plot.axes))

    def test_metrics_stay_readable_in_shallow_windows(self):
        panel = PlotPanel()
        plot = MisalignmentPlot(panel, dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        ref = dict(spot_x=40., spot_y=60., resolution=8000., flux=1.e12)
        plot.update(ref, ref, ref, ref)
        panel.figure.set_size_inches(8., 1.9)
        ResizeEvent('resize_event', panel.canvas)._process()
        plot.update(ref, dict(ref, spot_x=42.), None, None)
        panel.canvas.draw()
        self.assertIn('42.00', plot.summary[1][2].get_text())
        self.assertEqual('—', plot.summary[1][3].get_text())
        self.assertTrue(plot.summary[1][2].get_visible())
        plot.clear()
        self.assertFalse(any(t.get_visible() for t in panel.figure.texts))
        panel.figure.set_size_inches(9., 5.)
        ResizeEvent('resize_event', panel.canvas)._process()
        plot.update(ref, ref, ref, ref)
        self.assertTrue(all(axis.get_visible() for axis in panel.figure.axes))
        self.assertFalse(any(t.get_visible() for t in panel.figure.texts))

    def test_edit_reuses_artists_and_export_contains_the_bars(self):
        panel = PlotPanel()
        plot = MisalignmentPlot(panel, dict(canvas='white', ink='black', grid='lightgray', muted='black'))
        reference = dict(spot_x=40., spot_y=60., resolution=8000., flux=1.e12)
        plot.update(reference, reference, None, None)
        axis = panel.figure.axes[0]
        preview_bar, preview_label = plot.artists[0][1][0]
        redraws = []
        panel.canvas.mpl_connect('draw_event', redraws.append)
        old_image = np.array(panel.canvas.buffer_rgba())
        plot.update(reference, dict(reference, spot_x=42.), None, None)

        self.assertIs(panel.figure.axes[0], axis)
        self.assertEqual(preview_bar.get_width(), 105.)
        self.assertIn('42.00', preview_label.get_text())
        self.assertFalse(redraws)
        self.assertFalse(np.array_equal(old_image, np.array(panel.canvas.buffer_rgba())))

        axis.set_xlim(85., 115.)
        plot.update(reference, dict(reference, spot_x=43.), None, None)
        self.assertEqual(axis.get_xlim(), (85., 115.))
        export = BytesIO()
        panel.figure.savefig(export, format='png', dpi=140)
        export.seek(0)
        pixels = np.asarray(Image.open(export).convert('RGB'))
        # A translucent bar is composited over the current plot background.
        rgb = np.array(preview_bar.get_facecolor()[:3])
        alpha = preview_bar.get_alpha()
        background = np.array(axis.get_facecolor()[:3])
        expected = np.round(255 * (alpha * rgb + (1 - alpha) * background))
        distance = np.abs(pixels.astype(int) - expected).max(axis=-1)
        self.assertGreater(np.count_nonzero(distance <= 2), 10)
        plot.update(reference, dict(reference, spot_x=44.), None, None)
        self.assertEqual(preview_bar.get_width(), 110.)
        self.assertEqual(axis.get_xlim(), (85., 115.))
