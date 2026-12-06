"""Export the numerical series visible in a Workbench figure."""

from itertools import chain
from pathlib import Path

import numpy as np

from .csv_export import csv_table


_HEADER = ('panel', 'series', 'kind', 'x', 'y', 'value', 'x_axis', 'y_axis',
           'value_axis', 'x_low', 'x_high', 'y_low', 'y_high')


def _filled(values):
    return np.ma.asarray(values, dtype=float).filled(np.nan)


def _label(artist, fallback):
    name = artist.get_label()
    return name if name and not name.startswith('_') else fallback


def _grid_cells(coordinates, values):
    lower_left, upper_right = coordinates[:-1, :-1], coordinates[1:, 1:]
    first, last = lower_left.reshape(-1, 2), upper_right.reshape(-1, 2)
    centers = .5*(first+last)
    return zip(centers[:, 0], centers[:, 1], values.ravel(),
               np.minimum(first[:, 0], last[:, 0]), np.maximum(first[:, 0], last[:, 0]),
               np.minimum(first[:, 1], last[:, 1]), np.maximum(first[:, 1], last[:, 1]))


def _value_label(artist, fallback):
    colorbar = getattr(artist, 'colorbar', None)
    return (colorbar.ax.get_ylabel() or colorbar.ax.get_xlabel() or fallback) if colorbar else fallback


def _plot_rows(figure):
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection, QuadMesh

    colorbars = [axis.get_ylabel() or axis.get_xlabel() for axis in figure.axes
                 if getattr(axis, '_colorbar', None) is not None]
    shared_color = colorbars[0] if colorbars and len(set(colorbars))==1 else ''
    empty_bounds = (None,)*4
    for index,axis in enumerate(figure.axes,1):
        if (not axis.get_visible() or not axis.axison or axis.name=='3d' or
                getattr(axis,'_colorbar',None) is not None):
            continue
        x_label = axis.get_xlabel().split('\n')[0]
        y_label = axis.get_ylabel().split('\n')[0]
        name = (getattr(axis,'_workbench_csv_name','') or axis.get_title() or axis.get_title(loc='left') or y_label or
                axis.get_gid() or f'Panel {index}')

        def row(series,kind,x=None,y=None,value=None,value_label='',bounds=empty_bounds):
            return (name,series,kind,x,y,value,x_label,y_label,value_label,*bounds)

        for line_index,line in enumerate(axis.lines,1):
            if not line.get_visible():
                continue
            series = _label(line, f'Curve {line_index}')
            x,y = _filled(line.get_xdata(orig=False)),_filled(line.get_ydata(orig=False))
            transform = line.get_transform()
            if transform==axis.transData:
                for xx,yy in zip(x,y):
                    yield row(series,'curve',xx,yy)
            elif line.get_label() and not line.get_label().startswith('_') and x.size and y.size:
                if transform==axis.get_xaxis_transform() and np.all(x==x[0]):
                    yield row(series,'reference',x=x[0])
                elif transform==axis.get_yaxis_transform() and np.all(y==y[0]):
                    yield row(series,'reference',y=y[0])

        for image in axis.images:
            if not image.get_visible():
                continue
            values = _filled(image.get_array())
            if values.ndim!=2:
                continue
            left,right,bottom,top=image.get_extent()
            x = np.linspace(left,right,values.shape[1]+1)
            y = np.linspace(bottom,top,values.shape[0]+1)
            if image.origin=='upper':
                y=y[::-1]
            grid = np.stack(np.meshgrid(x,y),axis=-1)
            unit = _value_label(image,shared_color)
            for xx,yy,value,*bounds in _grid_cells(grid,values):
                yield row(_label(image,'Image'),'cell',xx,yy,value,unit,bounds)

        for collection in axis.collections:
            if not collection.get_visible():
                continue
            if isinstance(collection,QuadMesh):
                grid = collection.get_coordinates()
                values = _filled(collection.get_array())
                unit = _value_label(collection,shared_color)
                if values.size==np.prod(np.asarray(grid.shape[:2])-1):
                    for xx,yy,value,*bounds in _grid_cells(grid,values):
                        yield row(_label(collection,'Map'),'cell',xx,yy,value,unit,bounds)
                elif values.size==np.prod(grid.shape[:2]):
                    for (xx,yy),value in zip(grid.reshape(-1,2),values.ravel()):
                        yield row(_label(collection,'Map'),'grid point',xx,yy,value,unit)
            elif isinstance(collection,PathCollection) and collection.get_offset_transform()==axis.transData:
                points = _filled(collection.get_offsets())
                weights = getattr(collection,'_workbench_csv_weights',None)
                data = collection.get_array()
                if weights is not None:
                    value_label,values = weights
                else:
                    value_label = _value_label(collection,shared_color) if data is not None else ''
                    values = _filled(data).ravel() if data is not None else [None]*len(points)
                series = _label(collection,'Markers')
                for (xx,yy),value in zip(points,values):
                    yield row(series,'point',xx,yy,value,value_label)
            elif isinstance(collection,LineCollection) and collection.get_transform()==axis.transData:
                for segment_index,segment in enumerate(collection.get_segments(),1):
                    for xx,yy in segment:
                        yield row(f'{_label(collection,"Line segment")} {segment_index}','segment',xx,yy)
            elif isinstance(collection,PolyCollection) and collection.get_transform()==axis.transData:
                for region_index,path in enumerate(collection.get_paths(),1):
                    for xx,yy in path.vertices:
                        yield row(f'{_label(collection,"Band")} {region_index}','boundary',xx,yy)

        for container in axis.containers:
            if hasattr(container,'datavalues') and hasattr(container,'orientation'):
                for patch,value in zip(container.patches,container.datavalues):
                    if not patch.get_visible():
                        continue
                    x,y=patch.get_x(),patch.get_y()
                    w,h=patch.get_width(),patch.get_height()
                    if container.orientation=='vertical':
                        yield row(_label(container,'Bars'),'bar',x+.5*w,value,bounds=(x,x+w,None,None))
                    else:
                        yield row(_label(container,'Bars'),'bar',value,y+.5*h,bounds=(None,None,y,y+h))


def export_plot_csv(figure,path,*,profile='origin',context=None):
    """Write one rectangular table, keeping the plot and units with each series."""
    data = _plot_rows(figure)
    first = next(data,None)
    if first is None:
        raise ValueError('The current plot has no numeric series to export.')
    context = context or {}
    with csv_table(path,(*_HEADER,*context),profile=profile) as write_row:
        for row in chain((first,),data):
            write_row((*row,*context.values()))
    return str(Path(path).resolve())
