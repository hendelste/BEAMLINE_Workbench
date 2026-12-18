import unittest
from unittest.mock import patch

import numpy as np
from matplotlib.colors import LogNorm, Normalize, PowerNorm

from beamline_core import workbench_engine as engine
from beamline_core import workbench_gui as gui


class PlotRenderingTests(unittest.TestCase):
    def test_bragg_point_uses_workbench_colormap(self):
        from beamline_core.plot_theme import map_cmap
        from beamline_core.thermal_scan import create_bragg_point_figure

        setting = dict(energy_eV=800, c_factor=2.25, theta_deg=2., alpha_deg=1.)
        optic = dict(name='M2', x_edges_mm=[-1, 0, 1], y_edges_mm=[-1, 0, 1],
                     density_W_mm2=np.ones((2, 2)), absorbed_W=4.,
                     footprint_width_mm=0., footprint_length_mm=0.)
        fig = create_bragg_point_figure(dict(setting=setting, optics=[optic]))
        self.assertEqual(fig.axes[0].collections[0].cmap.name, map_cmap().name)

    def test_home_diagram_fits_canvas(self):
        from pathlib import Path
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from beamline_core.plot_theme import Figure
        for name in ('rml/Section_15/ENERGIZE_SH.rml', 'rml/Section_12/UE48-PGM-CAT.rml'):
            document = engine.inspect_rml(Path(__file__).resolve().parents[1]/'files'/name)
            layout = engine.build_beamline_layout(document, schematic=True)
            for w,h,dpi in ((680,132,100), (2800,332,200)):
                figure = Figure(figsize=(w/dpi,h/dpi), dpi=dpi)
                canvas = FigureCanvasAgg(figure)
                gui.build_schematic_figure(layout, figure, compact=True)
                canvas.draw()
                axis, = figure.axes
                for item in [*axis.texts, *axis.lines]:
                    if item.pickable():
                        box = item.get_window_extent(canvas.get_renderer())
                        self.assertGreaterEqual(min(box.x0, box.y0), 0.)
                        self.assertLessEqual(box.x1, w)
                        self.assertLessEqual(box.y1, h)

    def test_mono_limits_mark_visible_contours(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from types import SimpleNamespace
        from beamline_core.mono_design_gui import _plot_angle_limits, _plot_critical_distance
        figure = Figure()
        canvas = FigureCanvasAgg(figure)
        ax = figure.subplots()
        p = SimpleNamespace(theta_min_deg=76., theta_max_deg=89., beta_min_deg=65.,
                            beta_max_deg=89., crit_distance=2.36)
        energy = np.arange(10., 110., 10.)
        c = np.arange(1., 5.)
        x, y = np.meshgrid(energy, c)
        data = dict(theta_deg=72.+x/10, beta_abs_deg=63.+x/10,
                    optical=y>0, mirror_grating_distance_mm=x/20.)
        _plot_angle_limits(ax, energy, c, data, p)
        _plot_critical_distance(ax, energy, c, data, p)
        canvas.draw()
        self.assertEqual([t.get_text() for t in ax.texts if t.get_visible()],
                         ['M2 Θ min = 76°', 'Grating |β| min = 65°', 'Collision limit · 2.36 mm'])
        ax.set_xlim(50, 100)
        self.assertFalse(any(t.get_visible() for t in ax.texts))
        ax.set_xlim(10, 100)
        self.assertTrue(all(t.get_visible() for t in ax.texts))

    def test_map_limits_follow_zoom_and_scales(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from beamline_core.plot_theme import Figure, map_cmap
        fig = Figure(figsize=(7, 4), layout='constrained')
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        mesh = ax.pcolormesh([30, 2000], [1.5, 10], [[1.]], cmap=map_cmap(),
                             norm=LogNorm(.015, 85.96))
        bar = fig.colorbar(mesh, ax=ax)
        for scale, x, y in [('linear', (30, 2000), (1.5, 10)),
                            ('log', (30, 2000), (1.5, 10)),
                            ('log', (101, 107), (1.52, 1.58)),
                            ('linear', (80.5, 1996.5), (1.31, 1.42))]:
            ax.set_xscale(scale)
            ax.set_yscale(scale)
            ax.set_xlim(x)
            ax.set_ylim(y)
            canvas.draw()
            for axis, limits in [(ax.xaxis, x), (ax.yaxis, y), (bar.ax.yaxis, (.015, 85.96))]:
                np.testing.assert_allclose(axis.get_view_interval(), limits)
                labels = [t.get_text().strip() for t in axis.get_majorticklabels()]
                self.assertGreater(len(labels), 2)
                self.assertEqual((float(labels[0]), float(labels[-1])), limits)
                self.assertEqual(len(set(labels)), len(labels))

    def test_map_palettes_update_footprints_and_bars_without_rescaling(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import LinearSegmentedColormap
        from beamline_core import plot_theme

        self.addCleanup(plot_theme.set_map_palette, 'Inferno')
        self.assertEqual(plot_theme.MAP_PALETTES[0], 'Inferno')
        classic = LinearSegmentedColormap.from_list(
            'Workbench efficiency', ['#180e32', '#384397', '#0787bb', '#31c8a9', '#f2ed7c'])
        density = np.array([[0., 1., 4.], [2., 3., 9.]])
        record = dict(target='Sample', energy=400., hits={'Internal': 5},
                      metrics={'Internal': {'beamline_flux': 19.}},
                      footprint=dict(extent=(-1., 2., -1., 1.), density={'Internal': density}))
        for view in ('2D heatmap', '3D surface', '3D footprint'):
            fig = engine._experiment_figure(dict(metadata=dict(experiment_point=record)), view=view)
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            artist = next(plot_theme._map_artists(fig))
            original = artist.get_array().copy()
            norm = artist.norm
            for name in ('Classic', 'Coolwarm', 'Magma', 'Inferno'):
                with self.subTest(view=view, name=name):
                    plot_theme.set_map_palette(name)
                    canvas.draw()
                    self.assertEqual(artist.cmap.name, name.lower())
                    self.assertEqual(fig.axes[1]._colorbar.mappable.cmap.name, name.lower())
                    self.assertIs(artist.norm, norm)
                    np.testing.assert_array_equal(artist.get_array(), original)
                    if name == 'Classic':
                        steps = np.linspace(0, 1, 256)
                        np.testing.assert_array_equal(artist.cmap(steps), classic(steps))

    def test_map_limit_summary_describes_the_displayed_scan(self):
        from types import SimpleNamespace
        from beamline_core.mono_design_gui import _map_limits_caption
        p = SimpleNamespace(theta_min_deg=68, theta_max_deg=90, beta_min_deg=68,
                            beta_max_deg=90, crit_distance=2.66)
        geom = dict(optical=[True, True, False], theta_ok=[True, True, False],
                    beta_ok=[True, True, False], mirror_grating_distance_mm=[3.24, 5.73, 0.])
        result = dict(p=p, geometry=geom, summary={'touch_diff_deg': np.nan})
        caption = _map_limits_caption(result)
        self.assertIn('Within angle limits', caption)
        self.assertIn('3.24–5.73 mm', caption)
        self.assertIn('no crossing', caption)
        geom['beta_ok'][1] = False
        result['summary']['touch_diff_deg'] = 1.67229
        caption = _map_limits_caption(result)
        self.assertIn('Angle limits crossed', caption)
        self.assertIn('1.672°', caption)

    def test_compact_3d_keeps_statistics_outside_projection(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        record = dict(target='ImagePlane', energy=400., hits={'Internal': 12345},
                      metrics={'Internal': {'beamline_flux': 3.e12, 'resolving_power': 3800.}},
                      footprint=dict(extent=(-.3, .3, -.06, .06),
                                     density={'Internal': np.arange(9).reshape(3,3)*1.e14}))
        fig = Figure(figsize=(4.95, 3.43), dpi=150)
        canvas = FigureCanvasAgg(fig)
        for view in ('3D footprint', '3D surface'):
            engine._experiment_figure(dict(metadata=dict(experiment_point=record)), figure=fig, view=view)
            canvas.draw()
            axis = fig.axes[0]
            self.assertGreater(axis.bbox.height, .5*fig.bbox.height)
            stats = next(t for t in fig.texts if 'FWHM X' in t.get_text())
            self.assertLess(stats.get_window_extent(canvas.get_renderer()).y1, axis.bbox.y0)
            self.assertFalse(axis.zaxis.get_offset_text().get_text())

    def test_density_scale_and_readout_use_the_saved_bins(self):
        density = np.array([[0., 1., 4.], [2., 3., 9.]])
        record = dict(target='Sample', energy=400., hits={'Internal': 5},
                      metrics={'Internal': {'beamline_flux': 19.}},
                      footprint=dict(extent=(-1., 2., -1., 1.), density={'Internal': density}))
        bundle = dict(metadata=dict(experiment_point=record))
        for view in ('2D heatmap', '3D surface', '3D footprint'):
            for colour, norm in [('Linear', Normalize), ('Log', LogNorm), ('Power (0.5)', PowerNorm)]:
                with self.subTest(view=view, colour=colour):
                    fig = engine._experiment_figure(bundle, view=view, colour=colour)
                    axis, bar = fig.axes
                    self.assertIs(type(bar._colorbar.norm), norm)
                    if norm is PowerNorm:
                        self.assertAlmostEqual(bar._colorbar.norm(1.), 1/3)
                    if view == '2D heatmap':
                        self.assertIn('Z=1 ph/s/mm²', axis.format_coord(.1, -.2))
                        self.assertIn('Z=9 ph/s/mm²', axis.format_coord(2., 1.))
                        self.assertNotIn('ph/s', axis.format_coord(2.1, 1.))
                        np.testing.assert_array_equal(axis.images[0].get_array().filled(0), density)
                    if view == '3D surface':
                        self.assertEqual(axis.get_zlabel(), 'Flux density')
                        self.assertEqual(axis.get_zlim(), (0., 9.))
        record['local_vertical'] = 'Z'
        axis = engine._experiment_figure(bundle, view='2D heatmap').axes[0]
        self.assertIn('Z=0.25 mm, Density=3 ph/s/mm²', axis.format_coord(.25, .25))

    def test_cross_section_and_bragg_setting_follow_displayed_axes(self):
        c = np.array([1.5, 2., 2.5])
        bundle = dict(energies=np.array([100., 110., 120.]), harmonic=np.ones(3),
                      c_values=c, metadata={}, fields={})
        section = engine.create_plot_figure(bundle, kind='c_section', c_section=(100., 1),
                                            c_samples=(c, np.array([1., 4., 1.])),
                                            x_scale='linear', y_scale='log', scale='power')
        self.assertEqual(section.axes[0].get_xscale(), 'log')
        self.assertEqual(section.axes[0].get_yscale(), 'function')
        bundle['metadata'] = dict(scan_axis='bragg_energy',
                                  bragg_curve=dict(c=c, half_power_overlap=[True]*3,
                                                   unavailable_reason=[None]*3))
        bragg = engine.create_plot_figure(bundle, kind='bragg', scale='log', y_scale='linear')
        self.assertEqual(bragg.axes[0].get_yscale(), 'log')
        np.testing.assert_array_equal(bragg.axes[0].lines[0].get_ydata(), c)


class PlotControlTests(unittest.TestCase):
    def test_switching_views_restores_only_applicable_controls(self):
        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError as exc:
            self.skipTest(str(exc))
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        self.addCleanup(root.destroy)
        # The desktop controller normally imports Tk lazily in __init__.
        desktop = patch.multiple(gui, tk=tk, ttk=ttk, create=True)
        desktop.start()
        self.addCleanup(desktop.stop)
        app = gui.BeamlineWorkbench.__new__(gui.BeamlineWorkbench)
        app.result = None
        app.scan_buttons = []
        app.overview_label = 'Overview'
        app.scan_view_fields = {'Overview': None, 'Flux': 'beamline_flux', 'Spot': 'spot_hor_um'}
        app.scan_views = {k: tk.StringVar(root, 'Flux') for k in ('2d', 'map')}
        app._energy_result_view = tk.StringVar(root, '2d')
        app.plot_x_scale, app.plot_y_scale, app.plot_scale = [tk.StringVar(root) for _ in range(3)]
        app.show_trace_points, app.shared_spot_scale = tk.BooleanVar(root), tk.BooleanVar(root)
        row = ttk.Frame(root)
        row.pack()
        app._axis_button = ttk.Button(row)
        app._energy_edges_button = ttk.Button(row)
        app._energy_view_slot = ttk.Frame(row)
        app._energy_view_slot.pack()
        app._axis_options = ttk.Frame(root)
        app._axis_options_open = True
        app._energy_axis_editors = app._build_axis_scale_tools(app._axis_options, lambda: None, spot_control=True)

        def labels(key, view):
            app._energy_result_view.set(key)
            app.scan_views[key].set(view)
            app._sync_energy_scale_controls()
            return [w.axis_label.cget('text') for w in app._energy_axis_editors.values() if w.winfo_manager()]

        self.assertEqual(labels('2d', 'Spot'), ['X', 'Y'])
        self.assertTrue(app._spot_toggle.winfo_manager())
        self.assertEqual(labels('2d', gui._FOOTPRINT_VIEW), [])
        self.assertFalse(app._axis_options.winfo_manager())
        self.assertFalse(app._points_toggle.winfo_manager())
        self.assertEqual(labels('map', 'Flux'), ['X', 'Y · c', 'Z · colour'])
        self.assertTrue(app._axis_options.winfo_manager())
        self.assertFalse(app._spot_toggle.winfo_manager())
        self.assertEqual(labels('map', gui._TRANSMISSION_C_VIEW), ['X · c', 'Y · transmission'])
        self.assertFalse(app._energy_edges_button.winfo_manager())
        self.assertEqual(labels('2d', 'Flux'), ['X', 'Y'])
        self.assertTrue(app._energy_edges_button.winfo_manager())
        app.result = dict(metadata=dict(scan_axis='energy'))
        self.assertEqual(labels('map', 'Overview'), ['X', 'Y'])
        self.assertEqual(labels('map', gui._BRAGG_CURVE_VIEW), ['X', 'Y · c'])
        app.statistics_scale_editors = app._build_axis_scale_controls(ttk.Frame(root))
        for name, spec in gui.STATISTIC_SPECS.items():
            app.statistics_metric = tk.StringVar(root, name)
            for axis in ('energy', 'energy_c'):
                app.result['metadata']['scan_axis'] = axis
                app._sync_statistics_scale_controls()
                visible = [w.axis_label.cget('text') for w in app.statistics_scale_editors.values()
                           if w.winfo_manager()]
                expected = ['X'] if axis == 'energy' else ['X', 'Y · c']
                if not spec.get('categorical'):
                    expected.append('Y' if axis == 'energy' else 'Z · colour')
                self.assertEqual(visible, expected)
