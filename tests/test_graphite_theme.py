"""Graphite is local to the Workbench, even when it runs inside Spyder."""
import io
import unittest

from matplotlib import rcParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb, to_rgba
from PIL import Image

from beamline_core import theme
from beamline_core.plot_theme import Figure


class GraphiteTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(theme.set_light, theme.is_light)
        theme.set_light(False)

    def test_live_export_switch_preserves_data_and_view(self):
        figure = Figure(figsize=(5, 3))
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_subplot()
        mesh = ax.pcolormesh([[1., 2.], [3., 4.]], cmap='viridis')
        line, = ax.plot([0, 1], [1, 2], color=theme.AMBER, label='H1')
        ax.set_title('Flux')
        ax.legend()
        ax.set_xlim(.2, 1.8)
        canvas.draw()
        colors = mesh.get_facecolors().copy()
        for light in (True, False, True):
            theme.set_light(light)
            canvas.draw()
            self.assertEqual(ax.get_facecolor(), to_rgba('white' if light else theme.BASE))
            self.assertEqual(to_rgba(ax.title.get_color()), to_rgba(theme.INK))
            self.assertEqual(to_rgba(line.get_color()), to_rgba(theme.AMBER))
            self.assertEqual(ax.get_xlim(), (.2, 1.8))
            self.assertTrue((mesh.get_facecolors() == colors).all())
            output = io.BytesIO()
            figure.savefig(output, format='png')
            output.seek(0)
            self.assertEqual(Image.open(output).getpixel((0, 0)),
                             tuple(round(c*255) for c in to_rgba(theme.PANEL)))

    def test_light_contrast(self):
        theme.set_light(True)
        self.assertEqual(theme.PANEL, '#ffffff')
        self.test_controls_have_readable_contrast()

    def test_controls_have_readable_contrast(self):
        def luminance(color):
            channels = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in to_rgb(color)]
            return sum(c*w for c,w in zip(channels, (.2126, .7152, .0722)))

        for ink, surface in [(theme.ON_AMBER, theme.AMBER), (theme.AMBER, theme.SELECTED),
                             (theme.MUTED, theme.PANEL), (theme.INK, theme.FIELD),
                             (theme.GREEN, theme.SUCCESS), (theme.RED, theme.ERROR),
                             (theme.BLUE, theme.INFO), (theme.DISABLED, theme.FIELD)]:
            dark, light = sorted(map(luminance, (ink, surface)))
            self.assertGreaterEqual((light+.05)/(dark+.05), 4.5, (ink, surface))

    def test_figures_and_exports_keep_spyder_defaults(self):
        keys = ('axes.facecolor', 'text.color', 'axes.prop_cycle', 'grid.color')
        before = {k: rcParams[k] for k in keys}
        figure = Figure(figsize=(6, 3))
        canvas = FigureCanvasAgg(figure)
        axis = figure.add_subplot(121)
        axis.plot([1, 2], [3, 5], label='H3', color=theme.harmonic_color(3))
        axis.set_title('Flux')
        axis.legend()
        surface = figure.add_subplot(122, projection='3d')
        surface.set_zlabel('Density')
        canvas.draw()
        self.assertEqual(to_rgba(axis.get_legend().get_texts()[0].get_color()), to_rgba(theme.INK))
        self.assertEqual(to_rgba(surface.zaxis.label.get_color()), to_rgba(theme.INK))
        self.assertEqual(axis.get_facecolor(), to_rgba(theme.BASE))
        stream = io.BytesIO()
        figure.savefig(stream, format='png')
        stream.seek(0)
        self.assertEqual(Image.open(stream).getpixel((0, 0)), tuple(round(255*c) for c in to_rgba(theme.PANEL)))
        self.assertEqual(before, {k: rcParams[k] for k in keys})

    def test_harmonic_colors_do_not_depend_on_visible_branches(self):
        self.assertEqual([theme.harmonic_color(h) for h in (1, 3, 5, 7)],
                         [theme.AMBER, theme.BLUE, theme.CYAN, theme.RED])
