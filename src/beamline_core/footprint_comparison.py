"""Compare saved local photon densities without resampling any rays."""
from beamline_core import theme as paint
from beamline_core.plot_theme import map_cmap
from dataclasses import dataclass

import numpy as np

from .photon_balance import balance_engine, primary_stage


@dataclass(frozen=True)
class FootprintPair:
    x: np.ndarray
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray
    vertical: str
    openings: tuple
    metrics: tuple
    different_grids: bool

    @property
    def difference(self):
        return self.b - self.a

    def bounds(self, equal):
        # Pad narrow axes so the physical aspect ratio leaves room for tick labels.
        spans = [v[-1]-v[0] for v in (self.x, self.y)]
        minimum = .65*max(spans) if equal else 0.
        limits = []
        for v, span in zip((self.x, self.y), spans):
            pad = max(0., minimum-span)/2
            limits.append((v[0]-pad, v[-1]+pad))
        return limits

    def at(self, x, y):
        """Read the actual plotted cell, including the final right/top boundary."""
        if not (self.x[0] <= x <= self.x[-1] and self.y[0] <= y <= self.y[-1]):
            return None
        i = min(np.searchsorted(self.x, x, side='right'), len(self.x)-1) - 1
        j = min(np.searchsorted(self.y, y, side='right'), len(self.y)-1) - 1
        return self.a[j, i], self.b[j, i], self.b[j, i]-self.a[j, i]


def _records(point, index):
    stop = int(point['experiment_element'])
    items = {int(i): item for i, item in point['element_footprints'].items() if int(i) < stop}
    items[stop] = point
    engine = balance_engine(items.values())
    if not engine or index not in items:
        raise ValueError('No unambiguous footprint at this station.')
    item = items[index]
    primary = primary_stage(item, index == stop)
    records = {} if index == stop else dict(item.get('streams', {}))
    records[primary] = item
    return item, engine, records


def common_stages(points, index):
    sides = [_records(point, index) for point in points]
    return [s for s in ('incoming', 'outgoing', 'absorbed', 'blocked')
            if all(engine in ((records.get(s, {}).get('footprint') or {}).get('density') or {})
                   for _, engine, records in sides)]


def _grid(item, engine, records, stage):
    data = records.get(stage) or {}
    maps = data.get('footprint') or {}
    density = np.asarray((maps.get('density') or {}).get(engine), dtype=float)
    extent = np.asarray(maps.get('extent'), dtype=float)
    if (density.ndim != 2 or not density.size or not np.isfinite(density).all() or
            np.any(density < 0) or extent.shape != (4,) or not np.isfinite(extent).all()):
        raise ValueError(f'Missing or invalid {stage} footprint for {item.get("target", "station")}.')
    x = np.linspace(*extent[:2], density.shape[1]+1)
    y = np.linspace(*extent[2:], density.shape[0]+1)
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError('The saved footprint has invalid cell boundaries.')
    metrics = (data.get('metrics') or {}).get(engine) or {}
    flux = metrics.get('beamline_flux')
    integral = density.mean() * (x[-1]-x[0]) * (y[-1]-y[0])
    if flux is None or not np.isfinite(flux) or not np.isclose(integral, flux, rtol=1e-6, atol=0):
        raise ValueError('The saved density does not integrate to the recorded photon flux.')
    return x, y, density, metrics


def _expand(grid, x, y):
    # Every union cell lies entirely within one original cell or outside the
    # full hit extent. Split the area only, preserving each cell's density.
    sx, sy, density, _ = grid
    if np.array_equal(sx, x) and np.array_equal(sy, y):
        return density
    i = np.searchsorted(sx, x[:-1], side='right') - 1
    j = np.searchsorted(sy, y[:-1], side='right') - 1
    valid_x = (i >= 0) & (i < len(sx)-1)
    valid_y = (j >= 0) & (j < len(sy)-1)
    result = np.zeros((len(y)-1, len(x)-1))
    result[np.ix_(valid_y, valid_x)] = density[np.ix_(j[valid_y], i[valid_x])]
    return result


def compare_maps(points, index, stage):
    left, right = (_records(p, index) for p in points)
    a, b = left[0], right[0]
    vertical = a.get('local_vertical', 'Y')
    if a.get('target') != b.get('target') or vertical != b.get('local_vertical', 'Y'):
        raise ValueError('Station names or local coordinate axes differ.')
    g, h = _grid(*left, stage), _grid(*right, stage)
    x, y = np.union1d(g[0], h[0]), np.union1d(g[1], h[1])
    different = not (np.array_equal(g[0], h[0]) and np.array_equal(g[1], h[1]))
    return FootprintPair(x, y, _expand(g, x, y), _expand(h, x, y), vertical,
                         (a.get('openings', ()), b.get('openings', ())), (g[3], h[3]), different)


def draw_maps(fig, pair, station, stage, captions, *, equal=False, log=False):
    """Absolute A and B on one scale, signed change on a symmetric linear scale."""
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib import patheffects
    from matplotlib.ticker import MaxNLocator
    from .footprint_plot import _outline

    fig.clear()
    fig.set_facecolor(paint.PANEL)
    fig.set_layout_engine('constrained')
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    titles = ('A', 'B', 'B − A')
    colours = (paint.CYAN, paint.BLUE, paint.INK)
    fig.suptitle(f'{station}   /   {stage.capitalize()}\n' + '\n'.join(
        f'{key}   {caption}' for key, caption in zip('AB', captions)),
        fontsize=10, color=paint.INK, weight='bold', parse_math=False)
    diff = pair.difference
    peak = max(pair.a.max(), pair.b.max())
    limit = np.abs(diff).max()
    shared = LogNorm(peak*1e-5, peak, clip=True) if log and peak else Normalize(0, peak or 1.)
    norms = shared, Normalize(-(limit or 1.), limit or 1.)
    fa, fb = (m['beamline_flux'] for m in pair.metrics)
    limits = pair.bounds(equal)
    images = []
    for i, (ax, data, flux) in enumerate(zip(axes, (pair.a, pair.b, diff), (fa, fb, fb-fa))):
        ax.set_gid('comparison_'+str(i))
        ax.set_facecolor(paint.GRID)
        image = ax.pcolormesh(pair.x, pair.y, data, shading='flat', rasterized=True,
                              norm=norms[int(i==2)], cmap=map_cmap())
        images.append(image)
        rate = f'{flux:+.4g}' if i==2 else f'{flux:.4g}'
        ax.set_title(f'{titles[i]}   ·   {rate} ph/s', color=colours[i], weight='bold', fontsize=10, pad=8)
        ax.set_aspect('equal' if equal else 'auto', adjustable='box')
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.tick_params(labelsize=9)
        ax.set_xlabel('Local X [mm]', fontsize=10)
        if i==0:
            ax.set_ylabel(f'Local {pair.vertical} [mm]', fontsize=10)
        for side, shapes in enumerate(pair.openings):
            if i != side and (i != 2 or (side and pair.openings[0] == shapes)):
                continue
            for shape in shapes:
                for xs, ys in _outline(shape, limits):
                    line, = ax.plot(xs, ys, '--' if side and pair.openings[0] != shapes else '-',
                                    linewidth=1.3, color=paint.AMBER, scalex=False, scaley=False)
                    line.set_path_effects([patheffects.withStroke(linewidth=2.7, foreground=paint.BASE)])
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    for artist, group, title, maximum in (
            (images[0], axes[:2], 'A and B   ·   photon flux density [ph/s/mm²]' +
             ('   ·   log' if log else ''), peak),
            (images[2], [axes[2]], 'B − A   ·   [ph/s/mm²]', limit)):
        bar = fig.colorbar(artist, ax=group, orientation='horizontal', pad=.1,
                           aspect=35 if len(group)==2 else 18, fraction=.09)
        if maximum and not isinstance(artist.norm, LogNorm):
            bar.locator = MaxNLocator(5, symmetric=len(group)==1)
            bar.update_ticks()
        elif not maximum:
            bar.set_ticks([0.])
            bar.ax.set_visible(False)
            for ax in group:
                ax.text(.5, .5, 'No difference' if len(group)==1 else 'No photons',
                        transform=ax.transAxes, ha='center', va='center', fontsize=10,
                        bbox=dict(facecolor=paint.PANEL, edgecolor='none', alpha=.9))
        bar.set_label(title, fontsize=9.5)
        bar.ax.tick_params(labelsize=9)
    return axes
