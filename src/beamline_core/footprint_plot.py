"""Views of saved photon-weighted histograms. No ray tracing on view changes."""
from beamline_core import theme as paint
from beamline_core.plot_theme import map_cmap
from types import SimpleNamespace
import math

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LogNorm, Normalize, PowerNorm


def _density_readout(x, y, density, vertical):
    """Report the original histogram bin, independent of the colour transform."""
    def format_coord(u, v):
        if u is None or v is None:
            return ''
        position = f'X={u:.5g} mm, {vertical}={v:.5g} mm'
        if not (x[0] <= u <= x[-1] and y[0] <= v <= y[-1]):
            return position
        col = min(np.searchsorted(x, u, side='right') - 1, len(x)-2)
        row = min(np.searchsorted(y, v, side='right') - 1, len(y)-2)
        label = 'Density' if vertical == 'Z' else 'Z'
        return f'{position}, {label}={density[row, col]:.5g} ph/s/mm²'
    return format_coord


def stage_data(point, element, stream):
    record = point.get('element_footprints', {}).get(str(element), point)
    return record.get('streams', {}).get(stream, record)


def peak_density(record):
    arrays = record.get('footprint', {}).get('density', {}).values()
    return max((np.max(np.asarray(a), initial=0.) for a in arrays), default=0.)


def _outline(shape, limits):
    if shape['kind'] == 'polygon':
        vertices = np.asarray(shape['vertices_mm'])
        yield np.vstack([vertices, vertices[0]]).T
        return
    w, h = shape['width'], shape['height']
    if not w or not h:
        for sign in (-.5, .5):
            if w:
                yield [w*sign]*2, limits[1]
            if h:
                yield limits[0], [h*sign]*2
    elif shape['kind'] == 'ellipse':
        t = np.linspace(0, 2*np.pi, 257)
        yield w*.5*np.cos(t), h*.5*np.sin(t)
    else:
        yield w*np.array([-.5,.5,.5,-.5,-.5]), h*np.array([-.5,-.5,.5,.5,-.5])


def draw_footprint(fig, point, draw_3d, *, view, equal, colour, limit, full):
    maps = point['footprint']
    vertical = point.get('local_vertical', 'Y')
    stream = point.get('stream', point.get('observation', 'Incoming')).capitalize()
    shapes = point.get('openings', ())
    title = [point['target'], stream, f"{point['energy']:g} eV"]
    if point.get('cff') is not None:
        title.append(f"c = {point['cff']:g}")
    if point.get('harmonic'):
        title.append(f"H{point['harmonic']}")
    if point.get('resolution_window_pct'):
        title.append(f"Flux 0.1% · E/ΔE window {point['resolution_window_pct']:g}%")
    if verified := point.get('verified_source'):
        title.append(f"On-axis · K = {verified['k']:.6g} · {verified['current_mA']:g} mA")
    for shape in shapes:
        size = ' × '.join(f'{v:g}' if v else '∞' for v in (shape['width'], shape['height']))
        title.append(('Stop ' if shape.get('blocked') else 'Opening ') + size + ' mm')
    spatial = view.startswith('3D')
    # A long text2D inside a 3D axes can force constrained_layout to shrink
    # that axes to almost zero. Place the annotations outside the projection.
    fig.set_layout_engine('none' if spatial else 'constrained')
    fig.set_facecolor(paint.PANEL)
    warning = point.get('width_warning')
    caption = '  ·  '.join(title)
    if warning:
        caption += '\n'+warning
    fig.suptitle(caption, fontsize=10 if warning else 12, weight='bold', color=paint.RED if warning else paint.INK)
    if not maps['density']:
        fig.text(.5, .5, 'No hits recorded for this selection.', ha='center')
        return fig
    limits = np.array(maps['extent'], dtype=float).reshape(2, 2)
    if full:
        for shape in shapes:
            for path in _outline(shape, limits):
                for bounds, coords in zip(limits, path):
                    bounds[0] = min(bounds[0], min(coords))
                    bounds[1] = max(bounds[1], max(coords))
    limits += np.diff(limits, axis=1)*np.array([-.04, .04])
    peak = peak_density(point)
    maximum = limit or peak or 1.
    if colour == 'Log':
        norm = LogNorm(maximum*1.e-5, maximum)
    elif colour == 'Power (0.5)':
        norm = PowerNorm(.5, vmin=0., vmax=maximum)
    else:
        norm = Normalize(0., maximum)
    cmap = map_cmap()
    flat = view == '3D footprint'
    axes = []
    units = 'Photon flux density [ph/s/mm²]'
    for index, (name, data) in enumerate(maps['density'].items()):
        if spatial:
            cell = .80 / len(maps['density'])
            center = cell*(index+.5)
            ax = fig.add_axes((center-.44*cell, .19, .88*cell, .62), projection='3d')
        else:
            ax = fig.add_subplot(1, len(maps['density']), index+1)
        axes.append(ax)
        ax.set_gid(f'footprint_{index}')
        ax.set_facecolor(paint.GRID)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        density = np.array(data)
        x0, x1, y0, y1 = maps['extent']
        x = np.linspace(x0, x1, density.shape[1]+1)
        y = np.linspace(y0, y1, density.shape[0]+1)
        if spatial:
            grid = SimpleNamespace(x_edges=x, y_edges=y, density=density)
            image = draw_3d(ax, grid, None, flat, equal, cmap, norm, peak)
            if not flat:
                # The colour bar carries the units. Keep the z exponent off the label.
                ax.set_zlabel('Flux density')
            from matplotlib.ticker import FuncFormatter, MaxNLocator
            if not flat:
                # Axes3D places the scientific offset over the rotated z label.
                ax.zaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:.3g}'.replace('e+', 'e')))
                ax.zaxis.set_major_locator(MaxNLocator(4))
                ax.zaxis.labelpad = 3
            for coordinate in (ax.xaxis, ax.yaxis):
                coordinate.set_major_locator(MaxNLocator(4))
                coordinate.labelpad = 4
            ax.tick_params(labelsize=8, pad=0)
            xx, yy = np.meshgrid((x[:-1]+x[1:])/2, (y[:-1]+y[1:])/2)
            ax._workbench_csv_columns = (['X [mm]', f'{vertical} [mm]', f'{name} {units}'],
                                         [xx.ravel(), yy.ravel(), density.ravel()])
        else:
            image = ax.imshow(np.ma.masked_less_equal(density, 0), extent=maps['extent'], origin='lower',
                              aspect='equal' if equal else 'auto', cmap=cmap, norm=norm, interpolation='nearest')
            ax.format_coord = _density_readout(x, y, density, vertical)
        ax._workbench_csv_harmonic = point.get('harmonic')
        for shape in shapes:
            for xs, ys in _outline(shape, limits):
                line, = ax.plot(xs, ys, '--' if shape.get('blocked') else '-', color=paint.AMBER,
                                linewidth=1.6, zorder=5, **({'zs': 0.} if spatial else {}))
                line.set_path_effects([patheffects.withStroke(linewidth=3, foreground=paint.BASE)])
                line._workbench_csv_skip = True
        metrics = point['metrics'][name]
        hits = point['hits'][name]
        summary = f"{metrics['beamline_flux']:.4g} ph/s  ·  {hits:,} hits" if hits else 'No ray hits'
        if spatial:
            sep = '\n' if len(maps['density']) > 1 else '  ·  '
            fig.text(center, .865, name+sep+summary, ha='center', va='center', fontsize=9, color=paint.INK)
        else:
            ax.set_title(f'{name}  ·  {summary}', fontsize=10, color=paint.INK, pad=9)
        ax.set_xlabel('Local X [mm]')
        ax.set_ylabel(f'Local {vertical} [mm]')
        def widths(*keys):
            return ' × '.join(f'{metrics[k]:.1f}' if math.isfinite(metrics.get(k, math.nan)) else '—' for k in keys)
        rp = metrics.get('resolving_power', math.nan)
        details = [f"FWHM X × {vertical}  {widths('spot_hor_um', 'spot_ver_um')} µm",
                   f"RMS  {widths('rms_x_um', 'rms_y_um')} µm"]
        if math.isfinite(rp) and rp > 0:
            details.append(f"ΔE (FWHM)  {1000*point['energy']/rp:.3g} meV")
        if spatial:
            if len(maps['density']) > 1:
                caption = '\n'.join(details)
            else:
                caption = details[0]+'\n'+'   ·   '.join(details[1:])
            fig.text(center, .07, caption, ha='center', va='center', fontsize=8.5, color=paint.INK)
        else:
            label = ax.set_xlabel('Local X [mm]\n'+'\n'.join(details))
            # Keep each value with its units when the Tk pane is resized.
            if len(maps['density']) == 1:
                label._workbench_footprint_details = tuple(details)
                if fig.get_figwidth() >= 8:
                    label.set_text('Local X [mm]\n'+'   ·   '.join(details))
    cax = fig.add_axes((.866, .19, .016, .62)) if spatial else None
    bar = fig.colorbar(image, ax=axes, cax=cax, pad=.025, shrink=.86,
                       extend='max' if peak > maximum else 'neither')
    if spatial:
        bar.ax.tick_params(labelsize=8)
    bar.set_label(units, **({'fontsize': 8.5} if spatial else {}))
    bar.ax.set_gid('colorbar_footprint')
    return fig
