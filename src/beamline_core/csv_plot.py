"""Export plotted quantities as named numeric columns."""

from itertools import zip_longest
from pathlib import Path
import re

import numpy as np

from .csv_export import csv_table


def _filled(values):
    return np.ma.asarray(values, dtype=float).filled(np.nan)


def _harmonic_column(artist, count):
    harmonic = getattr(artist, '_workbench_csv_harmonic',
                       getattr(artist.axes, '_workbench_csv_harmonic', None))
    if harmonic is None:
        return np.broadcast_to(np.int64(0), (count,))
    return np.broadcast_to(np.asarray(harmonic,dtype=np.int64).ravel(), (count,))


def _artist_label(artist):
    label = getattr(artist, '_workbench_csv_label', None) or artist.get_label()
    return label if label and not label.startswith('_') else ''


def _value_label(artist, fallback):
    colorbar = getattr(artist, 'colorbar', None)
    if colorbar:
        return colorbar.ax.get_ylabel() or colorbar.ax.get_xlabel() or fallback
    return fallback


def _legacy_energy_lines(axis):
    """Recover branch numbers from the labels used before plots carried export metadata."""
    if hasattr(axis, '_workbench_csv_headers') or not (axis.get_gid() or '').startswith(('energy_', 'dashboard_')):
        return {}
    branches = {}
    for line in axis.lines:
        if not line.get_visible() or line.get_transform() != axis.transData:
            continue
        label = line.get_label()
        harmonic = re.fullmatch(r'H([0-9]+)', label or '')
        if harmonic:
            branches[line] = int(harmonic[1])
        elif label == 'Dipole / RML':
            branches[line] = 0
    return branches


def _map_data(artist, x, y, value_label, shared_color):
    from matplotlib.collections import LineCollection, PathCollection, QuadMesh
    from matplotlib.image import AxesImage

    data = artist.get_array()
    if data is None:
        return
    values = _filled(data)
    label = _value_label(artist, shared_color)
    headers = x, y, value_label(label)
    if isinstance(artist, AxesImage):
        if values.ndim != 2:
            return
        left, right, bottom, top = artist.get_extent()
        x_edges = np.linspace(left, right, values.shape[1] + 1)
        y_edges = np.linspace(bottom, top, values.shape[0] + 1)
        if artist.origin == 'upper':
            y_edges = y_edges[::-1]
        xx, yy = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2,
                             (y_edges[:-1] + y_edges[1:]) / 2)
    elif isinstance(artist, QuadMesh):
        grid = artist.get_coordinates()
        if values.size == np.prod(grid.shape[:2]):
            xx, yy = np.moveaxis(grid, -1, 0)
        elif values.size == np.prod(np.asarray(grid.shape[:2]) - 1):
            centers = (grid[:-1, :-1] + grid[1:, 1:]) / 2
            xx, yy = np.moveaxis(centers, -1, 0)
        else:
            return
    elif isinstance(artist, PathCollection):
        xx, yy = _filled(artist.get_offsets()).T
    elif isinstance(artist, LineCollection):
        segments = artist.get_segments()
        if not segments:
            return
        centers = np.asarray(segments).mean(axis=1)
        xx, yy = centers.T
    else:
        return
    return headers, (xx.ravel(), yy.ravel(), values.ravel())


def _axis_tables(axis, shared_color):
    """Keep overlays and series on different coordinate grids in their own columns."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.patches import StepPatch

    x_label = axis.get_xlabel()
    if not x_label:
        shared = axis.get_shared_x_axes().get_siblings(axis)
        x_label = next((other.get_xlabel() for other in shared if other.get_xlabel()), '')
    x = x_label.split('\n')[0] or 'X'
    y = axis.get_ylabel().split('\n')[0] or 'Y'
    title = (getattr(axis, '_workbench_csv_name', '') or axis.get_title() or axis.get_title(loc='left'))
    title = title.split('\n')[0].strip()
    x, y = getattr(axis, '_workbench_csv_headers', (x, y))
    legacy_lines = _legacy_energy_lines(axis)
    if legacy_lines:
        x = 'Energy [eV]'
        if title == 'Photon flux at sample' or axis.get_gid().endswith('_beamline_flux'):
            y = f'Flux [{y}]'
    grouped = {}
    overlays = {}
    curves = {}
    intervals = {}
    references = []

    def map_label(unit):
        explicit = getattr(axis, '_workbench_csv_value_label', '')
        if explicit:
            return explicit
        if '[' in unit or (title and unit.startswith(title)):
            return unit
        if title:
            return f'{title} [{unit}]' if unit else title
        return unit or 'Value'

    for artist in (*axis.images, *axis.collections):
        if not artist.get_visible() or getattr(artist, '_workbench_csv_skip', False):
            continue
        label = _artist_label(artist)
        if isinstance(artist, PathCollection) and artist.get_offset_transform() != axis.transData:
            continue
        if isinstance(artist, (LineCollection, PolyCollection)) and artist.get_transform() != axis.transData:
            continue
        weights = getattr(artist, '_workbench_csv_weights', None)
        if weights is not None:
            weight_label, values = weights
            xx, yy = _filled(artist.get_offsets()).T
            table = ((x, y, weight_label), (xx, yy, values))
        else:
            table = _map_data(artist, x, y, map_label, shared_color)
        if table is None:
            if isinstance(artist, PathCollection) and label:
                table = ((x, y), tuple(_filled(artist.get_offsets()).T))
            elif isinstance(artist, LineCollection) and label:
                points = artist.get_segments()
                if points:
                    table = ((x, y), tuple(np.concatenate(points).T))
            elif isinstance(artist, PolyCollection) and label:
                paths = artist.get_paths()
                if paths:
                    table = ((x, y), tuple(np.concatenate([path.vertices for path in paths]).T))
        if table is not None:
            headers, columns = table
            columns = (*columns, _harmonic_column(artist,len(columns[0])))
            if label or len(headers) == 2:
                label = label or 'Segments'
                headers = tuple(f'{header} · {label}' for header in headers)
                overlays.setdefault(headers, []).append(columns)
            else:
                grouped.setdefault(headers, []).append(columns)

    for line in axis.lines:
        if not line.get_visible() or getattr(line, '_workbench_csv_skip', False):
            continue
        xx, yy = _filled(line.get_xdata(orig=False)), _filled(line.get_ydata(orig=False))
        if not xx.size or not yy.size:
            continue
        label = _artist_label(line)
        transform = line.get_transform()
        if transform == axis.transData:
            if line in legacy_lines:
                # The older renderer added a separate marker line for the same
                # samples. The branch line already contains the full data.
                harmonic = np.broadcast_to(np.int64(legacy_lines[line]), (len(xx),))
                curves.setdefault('', []).append((xx, yy, harmonic))
            elif not (legacy_lines and not label and line.get_linestyle() == 'None'):
                series = getattr(line, '_workbench_csv_series', label)
                harmonic = _harmonic_column(line,len(xx))
                curves.setdefault(series, []).append((xx, yy, harmonic))
                uncertainty = getattr(line,'_workbench_csv_uncertainty',None)
                if uncertainty is not None:
                    intervals.setdefault(series,[]).append((xx,_filled(uncertainty),harmonic))
        elif label:
            if transform == axis.get_xaxis_transform() and np.all(xx == xx[0]):
                references.append((f'{label} · {x}', xx[:1]))
            elif transform == axis.get_yaxis_transform() and np.all(yy == yy[0]):
                references.append((f'{label} · {y}', yy[:1]))

    for patch in axis.patches:
        if not isinstance(patch,StepPatch) or not patch.get_visible():
            continue
        values, edges, _ = patch.get_data()
        values = getattr(patch, '_workbench_component', values)
        if patch.orientation=='vertical' and len(values):
            centers = (edges[:-1]+edges[1:])/2
            curves.setdefault(_artist_label(patch),[]).append(
                (centers,_filled(values),_harmonic_column(patch,len(values))))

    for container in axis.containers:
        if not hasattr(container, 'datavalues') or not hasattr(container, 'orientation'):
            continue
        vertical = container.orientation == 'vertical'
        positions = [patch.get_x() + patch.get_width()/2 if vertical else patch.get_y() + patch.get_height()/2
                     for patch in container.patches if patch.get_visible()]
        values = [value for patch, value in zip(container.patches, container.datavalues) if patch.get_visible()]
        headers = (x, y) if vertical else (y, x)
        if positions:
            yield headers, (np.asarray(positions), np.asarray(values)), 1, None

    for tables in (grouped, overlays):
        for headers, chunks in tables.items():
            *columns, harmonic = _join_chunks(chunks)
            yield headers, tuple(columns), 2 if len(headers)==3 else 0, harmonic
    for series, chunks in curves.items():
        metric = f'{y} · {series}' if series and len(curves) > 1 else y
        xx, yy, harmonic = _join_chunks(chunks)
        if legacy_lines and not series:
            order = np.argsort(xx, kind='stable')
            xx, yy, harmonic = xx[order], yy[order], harmonic[order]
        if grouped:
            curve_name = series or 'Curve'
            yield (f'{x} · {curve_name}', f'{y} · {curve_name}'), (xx, yy), 1, harmonic
        else:
            yield (x, metric), (xx, yy), 1, harmonic
        if series in intervals:
            xx,halfwidth,harmonic = _join_chunks(intervals[series])
            yield (x,f'{metric} · 95% CI half-width [meV]'), (xx,halfwidth), 1, harmonic
    for header, column in references:
        yield (header,), (column,), 0, None


def _join_chunks(chunks):
    return chunks[0] if len(chunks) == 1 else tuple(np.concatenate(parts) for parts in zip(*chunks))


def _plot_tables(figure):
    colorbars = {axis.get_ylabel() or axis.get_xlabel() for axis in figure.axes
                 if getattr(axis, '_colorbar', None) is not None}
    shared_color = next(iter(colorbars)) if len(colorbars) == 1 else ''
    references = []
    for axis in figure.axes:
        if not axis.get_visible():
            continue
        if getattr(axis, '_colorbar', None) is not None:
            units = axis.get_title() or axis.get_ylabel() or axis.get_xlabel()
            references.extend((f'{label} · {units}' if units else label, [value])
                              for label, value in getattr(axis, '_workbench_csv_references', ()))
        elif hasattr(axis, '_workbench_csv_columns'):
            headers, columns = axis._workbench_csv_columns
            yield headers, columns, len(headers)-1, None
        elif axis.axison and axis.name != '3d':
            yield from _axis_tables(axis, shared_color)
    for header, column in references:
        yield (header,), (column,), 0, None


def export_plot_csv(figure, path, *, profile=None, context=None):
    """Write the displayed plot, sharing coordinate columns for identical grids.

    Older Workbench controllers still pass context. The plot supplies the columns.
    """
    headers, columns = [], []
    grids = {}
    used = set()
    harmonic_columns = set()
    tables = [table for table in _plot_tables(figure) if len(table[1][0])]
    tagged = [i for i,(_,_,_,harmonic) in enumerate(tables)
              if harmonic is not None and np.any(harmonic>0)]
    if tagged:
        # Start an overview with its main data grid. Coordinates from
        # independent overlays or source curves follow in separate columns.
        primary = max(tagged,key=lambda i:tables[i][2])
        tables.insert(0,tables.pop(primary))
    for names, values, coordinate_count, harmonic in tables:
        if harmonic is not None and np.any(harmonic>0):
            names = ('Harmonic', *names)
            values = (harmonic, *values)
            coordinate_count += 1
        if coordinate_count:
            coordinates = values[:coordinate_count]
            matching = grids.setdefault((names[:coordinate_count], len(values[0])), [])
            if any(all(np.array_equal(a,b,equal_nan=True) for a,b in zip(coordinates,previous))
                   for previous in matching):
                names, values = names[coordinate_count:], values[coordinate_count:]
            else:
                matching.append(coordinates)
        for name, column in zip(names, values):
            header = name
            number = 2
            while header in used:
                header = f'{name} ({number})'
                number += 1
            used.add(header)
            if name == 'Harmonic':
                harmonic_columns.add(len(headers))
            headers.append(header)
            columns.append(column)
    if not headers:
        raise ValueError('The current plot has no numeric series to export.')
    with csv_table(path, headers, profile=profile) as write_row:
        for row in zip_longest(*columns):
            if harmonic_columns:
                row = [None if i in harmonic_columns and value is not None and value<=0 else value
                       for i,value in enumerate(row)]
            write_row(row)
    return str(Path(path).resolve())
