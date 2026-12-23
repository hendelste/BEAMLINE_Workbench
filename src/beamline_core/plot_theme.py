"""Workbench figures with the same palette on screen and in saved graphics.

Keep the styling local to our figures. Spyder may have unrelated open plots.
"""
from weakref import WeakSet

import numpy as np
from matplotlib.collections import Collection
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib import rc_context, cycler, colormaps
from matplotlib.figure import Figure as MatplotlibFigure
from matplotlib.colors import LinearSegmentedColormap, to_rgba

from . import theme as paint


_figures = WeakSet()
MAP_PALETTES = ('Inferno', 'Magma', 'Coolwarm', 'Classic')
# Original MonoDesign efficiency scale, also available on other quantitative maps.
_CLASSIC = LinearSegmentedColormap.from_list(
    'classic', ['#180e32', '#384397', '#0787bb', '#31c8a9', '#f2ed7c'])
_palette = MAP_PALETTES[0]


def map_cmap():
    """Fresh, low-to-high scale. Individual plots may mask missing samples."""
    cmap = _CLASSIC.copy() if _palette == 'Classic' else colormaps[_palette.lower()]
    cmap._workbench_map = True
    return cmap


def _map_artists(figure):
    for ax in figure.axes:
        bar = getattr(ax, '_colorbar', None)
        # A standalone colour bar can have its own ScalarMappable (e.g. 3D).
        artists = (bar.mappable,) if bar else (*ax.images, *ax.collections)
        for artist in artists:
            if getattr(getattr(artist, 'cmap', None), '_workbench_map', False):
                yield artist


def has_maps(figure):
    return next(_map_artists(figure), None) is not None


class _MapNumbers(ticker.ScalarFormatter):
    """Keep the shared exponent without rounding fractional scan limits to integers."""
    def __call__(self, value, pos=None):
        if value in self.axis.get_view_interval():
            lo, hi = self.axis.get_view_interval()
            span = abs(hi-lo)
            # Avoid spurious precision while keeping distinct limits when zoomed.
            digits = 5 if span == 0 else min(15, max(5, int(np.log10(max(abs(lo),abs(hi))/span))+5))
            return self.fix_minus(f'{(value-self.offset) / 10.**self.orderOfMagnitude:.{digits}g}')
        return super().__call__(value, pos)


class _MapTicks(ticker.Locator):
    """Keep both visible limits, thinning nearby labels in screen space."""
    def __init__(self, base):
        self.base = base

    def nonsingular(self, vmin, vmax):
        return self.base.nonsingular(vmin, vmax)

    def view_limits(self, vmin, vmax):
        return self.base.view_limits(vmin, vmax)

    def __call__(self):
        axis = self.axis
        lo, hi = sorted(axis.get_view_interval())
        ticks = np.asarray(self.base())
        inner = np.unique(ticks[(ticks > lo) & (ticks < hi)])
        if axis.get_scale() == 'log' and lo > 0 and len(inner) < 3 and hi / lo < 1000:
            # A zoom can sit entirely between consecutive decades.
            if hi / lo < 10:
                extra = ticker.MaxNLocator(nbins=6).tick_values(lo, hi)
            else:
                extra = ticker.LogLocator(subs=(1., 2., 5.), numticks=15).tick_values(lo, hi)
            inner = extra[(extra > lo) & (extra < hi)]
        values = np.r_[lo, inner, hi]
        positions = axis.get_transform().transform(values)
        span = positions[-1] - positions[0]
        if not np.isfinite(span) or span <= 0:
            return ticks
        ax = axis.axes
        horizontal = axis.axis_name == 'x'
        length = ax.bbox.width if horizontal else ax.bbox.height
        size = axis.majorTicks[0].label1.get_size() * ax.figure.dpi / 72
        spacing = (5 if horizontal else 1.4) * size
        if ax.name == '3d':
            length = min(ax.bbox.width, ax.bbox.height) * (.55 if horizontal else .35)
            spacing = (4.8 if axis.axis_name != 'z' else 1.7) * size
        pixels = (positions - positions[0]) * length / span
        keep = [0]
        for i in range(1, len(values)-1):
            if min(pixels[i]-pixels[keep[-1]], length-pixels[i]) >= spacing:
                keep.append(i)
        return values[keep + [-1]]


def _include_map_limits(ax):
    bar = getattr(ax, '_colorbar', None)
    if bar is not None:
        if not getattr(bar.mappable.cmap, '_workbench_map', False):
            return
        axes = [ax.yaxis if bar.orientation == 'vertical' else ax.xaxis]
    elif any(getattr(artist.cmap, '_workbench_map', False)
             for artist in (*ax.images, *ax.collections)):
        axes = [ax.xaxis, ax.yaxis]
        if ax.name == '3d':
            axes.append(ax.zaxis)
    else:
        return
    for axis in axes:
        locator = axis.get_major_locator()
        formatter = axis.get_major_formatter()
        if isinstance(locator, (_MapTicks, ticker.NullLocator)) or isinstance(
                formatter, (ticker.NullFormatter, ticker.FixedFormatter)):
            continue
        if isinstance(locator, ticker.FixedLocator) and len(locator.locs) < 2:
            continue  # intentionally empty or single-point axis
        axis.set_major_locator(_MapTicks(locator))
        # A logarithmic formatter normally suppresses non-decade labels.
        if isinstance(formatter, ticker.LogFormatter):
            axis.set_major_formatter(ticker.FuncFormatter(lambda x, i: f'{x:.5g}'))
            axis.set_minor_formatter(ticker.NullFormatter())
        elif type(formatter) is ticker.ScalarFormatter:
            axis.set_major_formatter(_MapNumbers(useOffset=False))
        if isinstance(axis.get_minor_locator(), ticker.AutoMinorLocator):
            # AutoMinorLocator assumes uniformly spaced major ticks.
            axis.set_minor_locator(ticker.NullLocator())


def _sync_maps(figure):
    changed = False
    for artist in _map_artists(figure):
        old = artist.cmap
        if old.name == _palette.lower():
            continue
        cmap = map_cmap()
        cmap.set_bad(old.get_bad())
        if old.get_under()[3] == 0:
            cmap.set_under((0., 0., 0., 0.))
        artist.set_cmap(cmap)
        if getattr(getattr(artist, 'axes', None), '_workbench_zero_background', False):
            artist.axes.set_facecolor(cmap(0.))
        changed = True
    return changed


def set_map_palette(name):
    """Switch display colours only, preserving camera, zoom, norm and data."""
    global _palette
    if name not in MAP_PALETTES:
        raise ValueError(f'Unknown map palette {name!r}')
    if name == _palette:
        return
    _palette = name
    for figure in list(_figures):
        canvas = figure.canvas
        if hasattr(canvas, 'get_tk_widget') and canvas.get_tk_widget().winfo_exists():
            if _sync_maps(figure):
                canvas.draw_idle()


def map_control(parent):
    """One session-wide selection shared by plot controls and popup windows."""
    import tkinter as tk
    from tkinter import ttk

    root = parent._root()
    if not hasattr(root, '_workbench_palette'):
        root._workbench_palette = tk.StringVar(root, value=_palette)
    frame = ttk.Frame(parent, style='Card.TFrame')
    ttk.Label(frame, text='Colormap', style='Card.TLabel').pack(side='left', padx=(4, 5))
    editor = ttk.Combobox(frame, textvariable=root._workbench_palette, values=MAP_PALETTES,
                          width=10, state='readonly', style='Compact.TCombobox')
    editor.pack(side='left')
    editor.bind('<<ComboboxSelected>>', lambda event: set_map_palette(editor.get()))
    return frame


def refresh_figures():
    for figure in list(_figures):
        canvas = figure.canvas
        if hasattr(canvas, 'get_tk_widget') and canvas.get_tk_widget().winfo_exists():
            canvas.draw_idle()


def _defaults():
    return {
        'axes.facecolor': paint.BASE, 'axes.edgecolor': paint.EDGE,
        'axes.labelcolor': paint.INK, 'axes.titlecolor': paint.INK,
        'axes.labelsize': 10, 'axes.titlesize': 11,
        'xtick.color': paint.MUTED, 'ytick.color': paint.MUTED,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'grid.color': paint.GRID, 'text.color': paint.INK,
        'axes.prop_cycle': cycler(color=paint.SERIES),
    }


_BLACK = to_rgba('black')
_WHITE = to_rgba('white')


def _label(text):
    if text.get_visible() and to_rgba(text.get_color()) == _BLACK:
        text.set_color(paint.INK)


def _legend(legend):
    if legend is None:
        return
    frame = legend.get_frame()
    if frame.get_facecolor()[:3] == _WHITE[:3]:
        frame.set_facecolor(paint.FIELD)
        frame.set_edgecolor(paint.EDGE)
    _label(legend.get_title())
    for text in legend.get_texts():
        _label(text)


def _recolour(figure):
    # Only match Workbench palette entries. Never remap numerical colour arrays.
    lookup = {to_rgba(old)[:3]: to_rgba(new)[:3] for old, new in paint.replacements().items()}

    def change(obj, prop):
        value = getattr(obj, 'get_' + prop)()
        if value is None or isinstance(value, str) and value in ('auto', 'none'):
            return
        rgba = to_rgba(value)
        if rgba[3] and rgba[:3] in lookup:
            getattr(obj, 'set_' + prop)((*lookup[rgba[:3]], rgba[3]))

    for artist in figure.findobj():
        if isinstance(artist, Text):
            change(artist, 'color')
            box = artist.get_bbox_patch()
            if box is not None:
                change(box, 'facecolor')
                change(box, 'edgecolor')
            if getattr(artist, 'arrow_patch', None) is not None:
                change(artist.arrow_patch, 'edgecolor')
        elif isinstance(artist, Line2D):
            for prop in ('color', 'markerfacecolor', 'markeredgecolor'):
                change(artist, prop)
        elif isinstance(artist, Patch):
            change(artist, 'facecolor')
            change(artist, 'edgecolor')
        elif isinstance(artist, Collection) and artist.get_array() is None:
            for prop in ('facecolor', 'edgecolor'):
                colors = getattr(artist, 'get_' + prop)()
                if len(colors) == 1:
                    rgba = colors[0]
                    if rgba[3] and tuple(rgba[:3]) in lookup:
                        getattr(artist, 'set_' + prop)((*lookup[tuple(rgba[:3])], rgba[3]))
    if figure.get_facecolor() != to_rgba(paint.PANEL):
        figure.set_facecolor(paint.PANEL)
        figure.set_edgecolor(paint.PANEL)


class Figure(MatplotlibFigure):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault('facecolor', paint.PANEL)
        kwargs.setdefault('edgecolor', paint.PANEL)
        super().__init__(*args, **kwargs)
        _figures.add(self)
        self._light = paint.is_light

    def savefig(self, fname, **kwargs):
        """Keep publication settings local to Workbench figures, including toolbar saves."""
        kwargs.setdefault('dpi', 300)
        kwargs.setdefault('facecolor', self.get_facecolor())
        if kwargs.get('bbox_inches') == 'tight':
            kwargs.setdefault('pad_inches', .16)
        with rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.transparent': False}):
            return super().savefig(fname, **kwargs)

    def add_subplot(self, *args, **kwargs):
        with rc_context(_defaults()):
            return super().add_subplot(*args, **kwargs)

    def add_axes(self, *args, **kwargs):
        with rc_context(_defaults()):
            return super().add_axes(*args, **kwargs)

    def draw(self, renderer):
        # Labels, twins, legends and tables can be added after axes creation.
        # Live views may also clear their axes before a redraw.
        _sync_maps(self)
        if paint.is_light or self._light != paint.is_light:
            _recolour(self)
            self._light = paint.is_light
        for text in self.texts:
            _label(text)
        for legend in self.legends:
            _legend(legend)
        for ax in self.axes:
            _include_map_limits(ax)
            if paint.is_light and ax.get_facecolor() == to_rgba(paint.BASE):
                ax.set_facecolor(paint.PANEL)
            elif not paint.is_light and ax.get_facecolor() in (_WHITE, to_rgba(paint.PANEL)):
                ax.set_facecolor(paint.BASE)
            for spine in ax.spines.values():
                if spine.get_edgecolor() == _BLACK:
                    spine.set_edgecolor(paint.EDGE)
            axes = (ax.xaxis, ax.yaxis, ax.zaxis) if ax.name == '3d' else (ax.xaxis, ax.yaxis)
            for axis in axes:
                _label(axis.label)
                _label(axis.get_offset_text())
                if axis.majorTicks and to_rgba(axis.majorTicks[0].label1.get_color()) == _BLACK:
                    axis.set_tick_params(which='both', colors=paint.MUTED)
                if ax.name == '3d':
                    axis.set_pane_color(to_rgba(paint.FIELD, .75))
                    axis._axinfo['grid']['color'] = to_rgba(paint.EDGE, .65)
            for text in (*ax.texts, ax.title, ax._left_title, ax._right_title):
                _label(text)
            _legend(ax.get_legend())
            for table in ax.tables:
                for cell in table.get_celld().values():
                    if cell.get_facecolor() == _WHITE:
                        cell.set_facecolor(paint.PANEL)
                    _label(cell.get_text())
        with rc_context(_defaults()):
            super().draw(renderer)
