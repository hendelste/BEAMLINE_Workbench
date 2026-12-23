"""Draw the live comparison of metrics and sample footprints."""

from beamline_core import theme as paint
import math

from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from beamline_core.plot_theme import Figure, map_cmap
from matplotlib.patches import Ellipse, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
import numpy as np


class MisalignmentPlot:
    SERIES = (('RML', paint.MUTED), ('Preview', paint.CYAN), ('Precise', paint.PURPLE))
    METRICS = (
        ('Focus size at sample', ('spot_x', 'spot_y'), ('Horizontal', 'Vertical')),
        ('Resolving power', ('resolution',), ('E/ΔE',)),
        ('Photon flux at sample', ('flux',), ('Flux',)),
    )
    DEFAULT_LIMIT = 180.

    def __init__(self, panel, theme):
        self.panel = panel
        self.theme = theme
        self.background = None
        self.renderer = None
        self.artists = []
        self.auto_limits = []
        self.compact = False
        self.summary = []
        self.table_values = {}
        self.has_metrics = False

    def _create(self):
        figure = Figure(facecolor=self.theme['canvas'], layout='constrained')
        for axis, (title, keys, labels) in zip(figure.subplots(3, 1), self.METRICS):
            axis.set_title(title, loc='left', fontsize=10, color=self.theme['ink'], weight='bold')
            axis.set_yticks(range(len(keys)), labels)
            axis.set_ylim(len(keys)-.55, -.45)
            axis.set_xlim(0., self.DEFAULT_LIMIT)
            axis.axvline(100., lw=.8, color=paint.MUTED, linestyle=':', alpha=.65)
            axis.set_xlabel('% of corresponding RML reference', fontsize=8)
            axis.grid(axis='x', color=self.theme['grid'], alpha=.65)
            axis.set_axisbelow(True)
            axis.tick_params(labelsize=8, colors=self.theme['muted'])
            rows = []
            for _, colour in self.SERIES:
                bars = axis.barh(range(len(keys)), 0., height=.205, color=colour, alpha=.9, animated=True)
                labels = [axis.annotate('', (0., y), xytext=(5, 0), textcoords='offset points',
                                        va='center', fontsize=8, color=colour, animated=True)
                          for y in range(len(keys))]
                rows.append(list(zip(bars, labels)))
            self.artists.append(rows)
            self.auto_limits.append(self.DEFAULT_LIMIT)
        self.panel.replace(figure)
        # At high display scaling the three stacked bar charts can become
        # shorter than their own labels. Reuse the values in a compact table.
        for r, title in enumerate(('Metric', 'X FWHM', 'Y FWHM', 'E/ΔE', 'Flux')):
            cells = []
            for col, x in enumerate((.015, .225, .425, .715)):
                text = title if col == 0 else self.SERIES[col-1][0] if r == 0 else ''
                cells.append(figure.text(x,.90-.195*r,text,va='center',fontsize=9,
                                         weight='bold' if r == 0 else 'normal', visible=False,
                                         color=self.SERIES[col-1][1] if col else self.theme['ink']))
            self.summary.append(cells)
        self.panel.canvas.mpl_connect('resize_event', self._fit_metrics)
        self.panel.canvas.mpl_connect('draw_event', self._background_drawn)
        self._fit_metrics()

    def _fit_metrics(self, _event=None):
        figure = self.panel.figure
        compact = figure.get_figheight() < 3.65
        if compact != self.compact:
            self.background = None
            self.compact = compact
            figure.set_layout_engine('none' if compact else 'constrained')
        for axis in figure.axes:
            axis.set_visible(self.has_metrics and not compact)
        for row in self.summary:
            for cell in row:
                cell.set_visible(self.has_metrics and compact)
        if compact:
            self._fill_table()

    def _fill_table(self):
        short = self.panel.figure.get_figwidth() < 7.5
        for cell, value in self.table_values.items():
            cell.set_text(value.split('  (')[0] if short else value)

    def _background_drawn(self, event):
        canvas = event.canvas
        if canvas.is_saving():
            return
        self.renderer = event.renderer
        self.background = canvas.copy_from_bbox(self.panel.figure.bbox)
        # TkAgg copies the finished Agg buffer to Tk after this event returns.
        self._paint()

    def _paint(self):
        for axis, rows in zip(self.panel.figure.axes, self.artists):
            if axis.get_visible():
                for row in rows:
                    for bar, label in row:
                        if bar.get_visible():
                            axis.draw_artist(bar)
                        if label.get_visible():
                            axis.draw_artist(label)

    def clear(self):
        if self.panel.figure is None:
            return
        self.background = None
        self.has_metrics = False
        self._fit_metrics()
        for i, axis in enumerate(self.panel.figure.axes):
            axis.set_visible(False)
            axis.set_xlim(0., self.DEFAULT_LIMIT)
            self.auto_limits[i] = self.DEFAULT_LIMIT
        self.panel.canvas.draw_idle()

    @staticmethod
    def _value_text(name, key, value, ratio):
        if key.startswith('spot'):
            text = f'{value:.2f} µm'
        elif key == 'resolution':
            text = f'{value:,.0f}'
        elif name == 'Precise':
            text = f'{value:.3g} ph/s'
        else:
            return f'{ratio:.1f}%'
        return text if name == 'RML' else f'{text}  ({ratio-100:+.1f}%)'

    def update(self, reference, preview, traced, trace_reference, *, observation=None):
        if self.panel.figure is None:
            self._create()
        figure = self.panel.figure
        if not self.has_metrics:
            self.has_metrics = True
            self._fit_metrics()
        if observation is not None:
            for axis, title in ((figure.axes[0], f'Beam size at {observation}'),
                                (figure.axes[-1], f'Photon flux at {observation}')):
                if axis.get_title(loc='left') != title:
                    axis.set_title(title, loc='left', fontsize=10, color=self.theme['ink'], weight='bold')
        values = (reference, preview, traced)
        baselines = (reference, reference, trace_reference)
        row_count = sum(v is not None for v in values)
        for i, (axis, (_, keys, _), rows) in enumerate(zip(figure.axes, self.METRICS, self.artists)):
            maximum = 100.
            for j, ((name, _), data, baseline, row) in enumerate(zip(self.SERIES, values, baselines, rows)):
                for k, (key, (bar, label)) in enumerate(zip(keys, row)):
                    cell = self.summary[(1, 3, 4)[i]+k][j+1]
                    label.set_visible(data is not None)
                    if data is None:
                        bar.set_visible(False)
                        label.set_text('')
                        self.table_values[cell] = '—'
                        continue
                    value, ref = data[key], baseline[key]
                    valid = math.isfinite(value) and math.isfinite(ref) and ref > 0.
                    ratio = 100.*value/ref if valid else 0.
                    maximum = max(maximum, ratio)
                    y = k + .24*(sum(v is not None for v in values[:j]) - (row_count-1)/2)
                    bar.set_visible(valid)
                    bar.set_y(y-bar.get_height()/2.)
                    bar.set_width(ratio)
                    label.xy = (ratio, y)
                    text = self._value_text(name, key, value, ratio) if valid else 'Unavailable'
                    label.set_text(f'{name}  {text}')
                    self.table_values[cell] = text
            # Leave room for the text. Separate grow and shrink thresholds
            # let consecutive edits update the bars without redrawing the grid.
            previous = self.auto_limits[i]
            if axis.get_xlim() == (0., previous) and (maximum*1.35 > previous or maximum*1.8 < previous):
                limit = max(self.DEFAULT_LIMIT, 20.*math.ceil(maximum*1.55/20.))
                if limit != previous:
                    axis.set_xlim(0., limit)
                    self.auto_limits[i] = limit
        canvas = self.panel.canvas
        if self.compact:
            self._fill_table()
        if self.compact or self.background is None or figure.stale or canvas.get_renderer() is not self.renderer:
            canvas.draw_idle()
        else:
            canvas.restore_region(self.background)
            self._paint()
            canvas.blit()


def footprint_density(reference, edited, *, fine=False):
    """Use identical bins and a common flux normalization for the pair."""
    positions = np.concatenate((reference[:, :2], edited[:, :2])) * 1000.
    if len(positions):
        lo, hi = positions.min(axis=0), positions.max(axis=0)
        padding = np.maximum(.05*(hi-lo), .05)
        lo, hi = lo-padding, hi+padding
    else:
        lo, hi = (-1., -1.), (1., 1.)
    longest = max(24, min(80, int(math.sqrt(max(len(reference), len(edited))))))
    span = np.subtract(hi, lo)
    bins = np.maximum(12, np.rint(longest*span/span.max()).astype(int))
    if fine:
        bins *= 2
    x, y = [np.linspace(a, b, n+1) for a,b,n in zip(lo,hi,bins)]
    area = (x[1]-x[0])*(y[1]-y[0])
    flux = reference[:, 2].sum()
    if flux > 0.:
        scale, normalization = 100./flux, 'RML'
    else:
        scale, normalization = 100./max(edited[:, 2].sum(), 1.e-300), 'edited'
    densities = [np.histogram2d(points[:, 0]*1000., points[:, 1]*1000., bins=(x,y),
                                weights=points[:, 2]*scale/area)[0].T for points in (reference,edited)]
    return densities, (x[0],x[-1],y[0],y[-1]), normalization


class _FootprintAxes(Axes):
    """Keep the shared plot rectangles fixed while fitting equal data units."""

    _equal_units = False
    _requested_limits = _fitted_limits = None

    def set_equal_units(self, enabled):
        if enabled == self._equal_units:
            return
        self._equal_units = enabled
        if not enabled and self._requested_limits is not None:
            current = self.get_xlim(), self.get_ylim()
            # Keep a navigation change that has not been drawn yet.
            if current == self._fitted_limits:
                self.set_xlim(*self._requested_limits[0])
                self.set_ylim(*self._requested_limits[1])
        self._requested_limits = self._fitted_limits = None

    def apply_aspect(self, position=None):
        super().apply_aspect(position)
        if not self._equal_units or min(self.bbox.width, self.bbox.height) <= 0.:
            return
        current = self.get_xlim(), self.get_ylim()
        if current != self._fitted_limits:
            self._requested_limits = current
        xlim, ylim = self._requested_limits
        xspan, yspan = (abs(hi-lo) for lo, hi in (xlim, ylim))
        units_per_pixel = max(xspan/self.bbox.width, yspan/self.bbox.height)
        fitted = []
        for limits, pixels, span in zip((xlim, ylim), (self.bbox.width, self.bbox.height), (xspan, yspan)):
            extra = max(0., pixels*units_per_pixel-span)*.5
            extra = math.copysign(extra, limits[1]-limits[0])
            fitted.append((limits[0]-extra, limits[1]+extra))
        self._fitted_limits = tuple(fitted)
        if current[0] != fitted[0]:
            self.set_xlim(*fitted[0])
        if current[1] != fitted[1]:
            self.set_ylim(*fitted[1])


class MisalignmentFootprintPlot:
    MODES = ('Rays', 'Density')
    GRID_LEVELS = ('Standard', 'Fine')
    CLIPPED_COLOR = paint.PINK

    def __init__(self, panel, theme):
        self.panel, self.theme = panel, theme
        self.axes = []
        self.equal_scale = False
        self.show_profiles = True
        self.has_data = False
        self.compact = None
        self.normalization = 'RML'
        self.mode = self.MODES[0]
        self.grid = 'Fine'
        self.hits = None
        self.accepted = None
        self.opening = ()
        self.opening_artists = []

    def _create(self):
        figure = Figure(facecolor=self.theme['canvas'], layout='none')
        self.layout = figure.add_gridspec(2, 3, width_ratios=(1, 1, .035), height_ratios=(2.1, 1))
        first = figure.add_subplot(self.layout[0, 0], axes_class=_FootprintAxes)
        second = figure.add_subplot(self.layout[0, 1], sharex=first, sharey=first)
        second.tick_params(labelleft=False)
        self.axes = first, second
        self.norm = Normalize(0.,1.)
        cmap = map_cmap().with_extremes(bad=paint.PANEL)
        self.images, self.rays, self.clipped, self.empty = [], [], [], []
        for axis, title in zip(self.axes, ('RML reference', 'With edits')):
            axis.set_title(title, fontsize=10, loc='left')
            axis.set_xlabel('X [µm]', fontsize=9)
            axis.set_facecolor(paint.PANEL)
            image = axis.imshow([[0.]], origin='lower', extent=(-1,1,-1,1), aspect='auto',
                                interpolation='nearest', norm=self.norm, cmap=cmap)
            image.set_mouseover(False)
            axis.format_coord = lambda x, y, image=image: self._footprint_readout(image, x, y)
            self.images.append(image)
            rays = axis.scatter([], [], c=[], norm=self.norm, cmap=cmap, marker='.', s=7,
                                linewidths=0, alpha=.77, rasterized=True)
            rays.set_mouseover(False)
            self.rays.append(rays)
            clipped = axis.scatter([], [], color=self.CLIPPED_COLOR, marker='.', s=7, linewidths=0,
                                   alpha=.65, rasterized=True, label='Clipped rays', visible=False)
            clipped.set_mouseover(False)
            self.clipped.append(clipped)
            self.empty.append(axis.text(.5,.5,'No transmitted rays',ha='center',va='center',transform=axis.transAxes))
        first.set_ylabel('Y [µm]', fontsize=9)
        first.xaxis.set_major_locator(MaxNLocator(nbins=5))
        first.yaxis.set_major_locator(MaxNLocator(nbins=5))
        self.color = figure.colorbar(self.images[0], cax=figure.add_subplot(self.layout[0, 2]))
        self.color.locator = MaxNLocator(nbins=5)
        self.color.update_ticks()
        self.profiles = tuple(figure.add_subplot(self.layout[1, col]) for col in range(2))
        self.steps = []
        for axis, coordinate in zip(self.profiles, ('X', 'Y')):
            other = 'Y' if coordinate == 'X' else 'X'
            axis.set_title(f'{coordinate} profile · integrated over {other}', loc='left', fontsize=9)
            axis.set_xlabel(f'{coordinate} [µm]', fontsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.grid(color=self.theme['grid'], alpha=.65)
            axis.set_axisbelow(True)
            self.steps.append(tuple(axis.stairs([0.], [-1., 1.], baseline=None, color=colour, label=label)
                                    for label, colour in (('RML reference', paint.MUTED), ('With edits', paint.CYAN))))
        for axis in (*self.axes, self.color.ax, *self.profiles):
            axis.tick_params(labelsize=8,colors=self.theme['muted'])
        self.title = figure.suptitle('', fontsize=12, color=self.theme['ink'], wrap=True)
        self.panel.replace(figure)
        self.panel.canvas.mpl_connect('resize_event', self._format_display)

    def _footprint_readout(self, image, x, y):
        if x is None or y is None:
            return ''
        position = f'X = {x:.5g} µm   Y = {y:.5g} µm'
        left, right, bottom, top = image.get_extent()
        if not self.has_data or not (left <= x <= right and bottom <= y <= top):
            return position
        data = image.get_array()
        rows, columns = data.shape
        column = min(int((x-left)/(right-left)*columns), columns-1)
        row = min(int((y-bottom)/(top-bottom)*rows), rows-1)
        value = data[row, column]
        density = 0. if np.ma.is_masked(value) else value
        return f'{position}\nFlux density = {density:.5g} % {self.normalization}/µm²'

    def set_display(self, *, equal_scale, show_profiles, mode=None, grid=None):
        """Change the rendering using the hits from the current result."""
        mode = self.mode if mode is None else mode
        grid = self.grid if grid is None else grid
        layout_changed = (equal_scale, show_profiles) != (self.equal_scale, self.show_profiles)
        mode_changed, grid_changed = mode != self.mode, grid != self.grid
        if not (layout_changed or mode_changed or grid_changed):
            return
        self.equal_scale, self.show_profiles = equal_scale, show_profiles
        self.mode, self.grid = mode, grid
        if self.axes:
            if layout_changed:
                self._apply_display()
            if self.hits is not None:
                if grid_changed:
                    self._update_density()
                elif mode_changed and self.mode == 'Rays':
                    self._update_rays()
            if mode_changed:
                self._show_footprint_mode()
            self.panel.canvas.draw_idle()

    def _apply_display(self):
        for col, axis in enumerate((*self.axes, self.color.ax)):
            axis.set_subplotspec(self.layout[0, col] if self.show_profiles else self.layout[:, col])
            axis.set_visible(self.has_data)
        self.axes[0].set_equal_units(self.equal_scale)
        for axis in self.profiles:
            visible = self.has_data and self.show_profiles
            axis.set_visible(visible)
            axis.set_in_layout(visible)
        self._format_display()

    def _format_display(self, _event=None):
        figure = self.panel.figure
        compact = figure.get_figheight() < 3.2
        if compact != self.compact:
            self.compact = compact
            # Reserve room for the tick labels at either scale without moving the plot frames.
            if compact:
                self.layout.update(left=.12, right=.89, bottom=.205, top=.83, wspace=.28, hspace=.58)
            else:
                self.layout.update(left=.105, right=.885, bottom=.10, top=.88, wspace=.28, hspace=.54)
            for axis in figure.axes:
                axis.set_subplotspec(axis.get_subplotspec())
            font_size = 8 if compact else 9
            self.title.set_fontsize(8 if compact else 12)
            for axis in (*self.axes, self.color.ax, *self.profiles):
                axis.tick_params(labelsize=font_size, length=2 if compact else 3.5, pad=2 if compact else 3.5)
            for axis in (*self.axes, *self.profiles):
                axis.xaxis.label.set_size(font_size+1)
                axis.yaxis.label.set_size(font_size+1)
                axis.xaxis.labelpad = 2 if compact else 4
            for axis, coordinate in zip(self.profiles, ('X', 'Y')):
                other = 'Y' if coordinate == 'X' else 'X'
                title = f'{coordinate} profile' if compact else f'{coordinate} profile · integrated over {other}'
                axis.set_title(title, loc='left', fontsize=8 if compact else 9, pad=3 if compact else 6)
                axis.yaxis.set_major_locator(MaxNLocator(nbins=3 if compact else 4))
            for axis in self.axes:
                axis.set_title(axis.get_title(loc='left'), loc='left', fontsize=8 if compact else 10,
                               pad=3 if compact else 6)
                axis.set_title(axis.get_title(loc='right'), loc='right', fontsize=8 if compact else 9,
                               color=self.theme['muted'], pad=3 if compact else 6)
            self.axes[0].yaxis.set_major_locator(MaxNLocator(nbins=3 if compact else 5))
            self.color.locator = MaxNLocator(nbins=3 if compact else 5)
            self.color.update_ticks()
            self.profiles[0].legend(loc='upper right', fontsize=6 if compact else 7,
                                    ncols=2 if compact else 1, framealpha=.88,
                                    borderaxespad=.25, borderpad=.25, columnspacing=.8)
        for axis in self.axes:
            axis.set_xlabel('' if compact and self.show_profiles else 'X [µm]')
        self._format_flux_labels()

    def _format_flux_labels(self):
        label = f'[% {self.normalization}/µm²]'
        if not self.compact:
            label = 'Flux density\n' + label
        self.color.set_label(label, fontsize=8 if self.compact else 9)
        self.profiles[0].set_ylabel(f'[% {self.normalization}/µm]')
        self.profiles[1].set_ylabel('' if self.compact else f'[% {self.normalization}/µm]')

    def clear(self, message):
        if self.panel.figure is None:
            self.panel.placeholder.configure(text=message)
            return
        self.has_data = False
        self._show_clipping(None)
        self.hits = None
        self._show_opening(())
        self._apply_display()
        self.title.set_text(message)
        self.panel.canvas.draw_idle()

    def update(self, reference, edited, caption, *, opening=(), accepted=None):
        if self.panel.figure is None:
            self._create()
        if not self.has_data:
            self.has_data = True
            self._apply_display()
        self.hits = reference, edited
        self.title.set_text(caption)
        self._show_clipping(accepted)
        self._update_density()
        self._show_opening(opening)
        left, right, bottom, top = self.images[0].get_extent()
        self.axes[0].set_xlim(left, right)
        self.axes[0].set_ylim(bottom, top)
        for label, points in zip(self.empty, self.hits):
            label.set_text('No incident rays' if accepted is not None else 'No transmitted rays')
            label.set_visible(not len(points))
        self._show_footprint_mode()
        self.panel.canvas.draw_idle()

    def _show_opening(self, opening):
        if opening == self.opening:
            return
        self.opening = opening
        for artist in self.opening_artists:
            artist.remove()
        self.opening_artists.clear()
        for axis in self.axes:
            for outline in opening:
                self.opening_artists.extend(self._draw_opening(axis, outline))
        self._update_legend()

    def _show_clipping(self, accepted):
        legend_changed = (self.accepted is None) != (accepted is None)
        self.accepted = accepted
        for index, (axis, clipped) in enumerate(zip(self.axes, self.clipped)):
            if accepted is None:
                clipped.set_visible(False)
                axis.set_title('', loc='right')
                continue
            hits, passed = self.hits[index], accepted[index]
            clipped.set_offsets(hits[~passed, :2]*1000.)
            clipped.set_visible(True)
            incident_flux = hits[:, 2].sum()
            percent = f'{100.*hits[passed, 2].sum()/incident_flux:.4g}%' if incident_flux > 0. else '—'
            axis.set_title(f'Transmitted {percent}', loc='right', fontsize=8 if self.compact else 9,
                           color=self.theme['muted'], pad=3 if self.compact else 6)
        if legend_changed:
            self._update_legend()

    def _update_legend(self):
        axis = self.axes[0]
        legend = axis.get_legend()
        if legend is not None:
            legend.remove()
        handles, _ = axis.get_legend_handles_labels()
        visible = [artist for artist in handles if artist.get_visible()]
        if visible:
            axis.legend(handles=visible, loc='upper right', fontsize=6 if self.compact else 7, framealpha=.88)

    @staticmethod
    def _draw_opening(axis, outline):
        blocked = outline.get('blocked', False)
        style = dict(color=paint.AMBER, linewidth=1.1, linestyle='--' if blocked else '-', zorder=5,
                     label='Obstruction' if blocked else 'Opening',
                     path_effects=[withStroke(linewidth=2.2, foreground=paint.BASE)])
        width, height = (outline[key]*1000. if outline[key] is not None else None for key in ('width', 'height'))
        if outline['kind'] == 'polygon':
            patch = Polygon(np.asarray(outline['vertices_mm'])*1000., closed=True, fill=False, **style)
        elif width is not None and height is not None:
            patch = (Ellipse((0., 0.), width, height, fill=False, **style) if outline['kind'] == 'ellipse'
                     else Rectangle((-width/2., -height/2.), width, height, fill=False, **style))
        else:
            if width is None and height is None:
                return []
            draw, span = (axis.axhline, height) if width is None else (axis.axvline, width)
            first = draw(-span/2., **style)
            return [first, draw(span/2., **dict(style, label='_nolegend_'))]
        axis.add_patch(patch)
        return [patch]

    def _update_density(self):
        densities, extent, self.normalization = footprint_density(*self.hits, fine=self.grid == 'Fine')
        vmax = max(1.e-300, *(data.max() for data in densities))
        self.norm.vmax = vmax if vmax > 1.e-300 else 1.
        self._format_flux_labels()
        for image, density in zip(self.images, densities):
            image.set_data(np.ma.masked_equal(density,0.))
            image.set_extent(extent)
        self._update_profiles(densities, extent)
        if self.mode == 'Rays':
            self._update_rays()

    def _update_rays(self):
        selected = self.accepted if self.accepted is not None else (slice(None),)*len(self.rays)
        for hits, image, rays, keep in zip(self.hits, self.images, self.rays, selected):
            points = hits[keep, :2]*1000.
            left, right, bottom, top = image.get_extent()
            data = image.get_array()
            rows, columns = data.shape
            col = np.minimum(((points[:, 0]-left)/(right-left)*columns).astype(int), columns-1)
            row = np.minimum(((points[:, 1]-bottom)/(top-bottom)*rows).astype(int), rows-1)
            rays.set_offsets(points)
            rays.set_array(data[row, col])

    def _show_footprint_mode(self):
        for image, rays in zip(self.images, self.rays):
            image.set_visible(self.mode == 'Density')
            rays.set_visible(self.mode == 'Rays')

    def _update_profiles(self, densities, extent):
        ny, nx = densities[0].shape
        x = np.linspace(*extent[:2], nx+1)
        y = np.linspace(*extent[2:], ny+1)
        for axis, steps, edges, reduce_axis, width in zip(
                self.profiles, self.steps, (x, y), (0, 1), (y[1]-y[0], x[1]-x[0])):
            peak = 0.
            for step, density in zip(steps, densities):
                values = density.sum(axis=reduce_axis)*width
                step.set_data(values=values, edges=edges)
                peak = max(peak, float(values.max()))
            axis.set_xlim(edges[0], edges[-1])
            axis.set_ylim(0., 1.12*peak if peak > 0. else 1.)
