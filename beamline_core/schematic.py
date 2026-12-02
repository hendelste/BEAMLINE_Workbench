"""Presentation view of an RML reference layout, independent of the tracer."""

from pathlib import Path
import math
import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as MarkerPath
from matplotlib.textpath import TextPath

from .beam_guide import guide_profile


_INK = '#142f43'
_MUTED = '#506678'
_RULE = '#b3c2ce'
_BEAM = '#e9a822'
_ENVELOPE = '#f1bb3f'
_OPTICS = {
    'source': ('Source', '#263e50'),
    'mirror': ('Mirror', '#b13a48'),
    'grating': ('Grating', '#087768'),
    'crystal': ('Crystal', '#704e97'),
    'aperture': ('Aperture', '#455c70'),
    'slit': ('Slit', '#25354a'),
    'foil': ('Filter', '#93641d'),
    'detector': ('Image plane', '#286d9b'),
    'unknown': ('Other element', '#778691'),
}


def _schematic_kind(component):
    name = component.get('type', '').lower().replace(' ', '')
    if any(label in name for label in ('imageplane', 'detector', 'screen')):
        return 'detector'
    return component['kind']


def _schematic_stations(layout, longitudinal_range):
    """Keep the stored beamline order and use verified distances for the ruler."""
    components = layout['components']
    stations = []
    distance = 0.
    for index, component in enumerate(components):
        drift = component.get('beam_distance_mm')
        if index:
            if drift is None:
                drift = component.get('distance_preceding_mm')
            if distance is not None:
                distance = distance + drift if drift is not None and drift >= 0. else None
        point = component.get('hit_mm') or component.get('position_mm')
        if point is not None:
            stations.append(dict(component=component, point=point, distance=distance))
    if longitudinal_range is not None and stations:
        lo, hi = longitudinal_range
        indices = [i for i, station in enumerate(stations) if lo <= station['point'][2]/1000. <= hi]
        if not indices:
            centre = (lo+hi)*500.
            indices = [min(range(len(stations)), key=lambda i: abs(stations[i]['point'][2]-centre))]
        stations = stations[max(0, indices[0]-1):indices[-1]+2]
    return stations


def _schematic_spacing(stations):
    if len(stations) == 1:
        return np.array([.5])
    gaps = []
    for before, after in zip(stations, stations[1:]):
        a, b = before['distance'], after['distance']
        gap = b-a if a is not None and b is not None else math.dist(before['point'], after['point'])
        gaps.append(math.sqrt(max(0., gap)))
    scale = np.asarray(gaps) / sum(gaps) if any(gaps) else np.full(len(gaps), 1./len(gaps))
    return np.r_[0., np.cumsum(.66/len(gaps)+.34*scale)]


def _schematic_symbol(axis, kind, x, y, angle, scale):
    colour = _OPTICS[kind][1]
    if kind in ('mirror', 'grating', 'crystal'):
        marker = MarkerStyle([(-1.,-.26), (1.,-.26), (1.,.26), (-1.,.26), (-1.,-.26)]).rotated(deg=angle)
        size = 23.
    elif kind in ('slit', 'aperture'):
        half = .17 if kind=='slit' else .24
        top = [(-half,.22), (half,.22), (half,1.), (-half,1.), (-half,.22)]
        commands = [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.CLOSEPOLY]
        marker = MarkerPath(top+[(xx,-yy) for xx,yy in top],commands*2)
        size = 16.
    else:
        marker, size = {'source':('s',15.),'foil':('d',10.),'detector':('o',11.)}.get(kind,('D',8.))
    icon, = axis.plot(x, y, marker=marker, markersize=size*scale, linestyle='none',
                      markerfacecolor=colour, markeredgecolor='white', markeredgewidth=.55*scale, zorder=5)
    icon.set_gid(f'schematic-symbol-{kind}')


def _label_stations(axis, stations, x, y, size):
    width_pt = axis.get_position().width * axis.figure.get_figwidth() * 72.
    # Use the measured text width to stagger closely spaced optic names.
    last_right = [-math.inf]*3
    lanes = (.57, .81, 1.05)
    for station, xx, yy in zip(stations, x, y):
        component = station['component']
        name = component['name'].replace('_', ' ')
        lines = textwrap.wrap(name, width=20) or ['Element']
        widest = max(TextPath((0.,0.), line, size=size).get_extents().width for line in lines)
        half = (widest/2.+3.5)*np.ptp(axis.get_xlim())/width_pt
        lane = next((i for i,right in enumerate(last_right) if xx-half>=right),
                    min(range(len(last_right)), key=last_right.__getitem__))
        yy_text = lanes[lane]
        last_right[lane] = xx+half
        axis.plot([xx,xx], [yy+.085,yy_text-.05], color=_RULE, lw=.6, zorder=1)
        label = axis.text(xx, yy_text, '\n'.join(lines), ha='center', va='bottom', color=_INK,
                          fontsize=size, linespacing=1.02, zorder=6)
        label.set_gid(f'schematic-label-{component["index"]}')


def _schematic_profiles(segments, transverse):
    profiles = {}
    for key, segment in segments.items():
        guide = segment.get('beam_guide')
        if not guide or not segment.get('transmitted', True):
            continue
        length = guide['length_mm']
        if length <= 0.:
            continue
        distances = np.linspace(0., length, 41)
        profile = guide_profile(segment, transverse, distances)
        waist = profile['waist_mm']
        if waist is not None and 0. < waist < length:
            distances = np.sort(np.r_[distances, waist])
            profile = guide_profile(segment, transverse, distances)
        widths = profile['sigma_mm']
        if np.all(np.isfinite(widths)) and np.any(widths > 0.):
            profiles[key] = (distances/length, widths)
    return profiles


def _draw_projection(axis, stations, x, segments, transverse, scale, *, names=False):
    points = np.asarray([station['point'] for station in stations])
    coordinates = points[:, transverse]
    span = float(np.ptp(coordinates))
    y = (coordinates-(coordinates.max()+coordinates.min())/2.)*(.65/span) if span>1.e-6 else np.zeros(len(x))
    axis.set(xlim=(-.05,1.05), ylim=(-.67,1.34) if names else (-.60,.79))
    axis.set_axis_off()
    axis.text(0., .98, 'Top view  ·  Z / X' if transverse==0 else 'Side view  ·  Z / Y',
              transform=axis.transAxes, ha='left', va='top', color=_INK, fontsize=11*scale, weight='bold')
    axes_box=axis.get_position()
    slope_scale=(axes_box.height*axis.figure.get_figheight() /
                (axes_box.width*axis.figure.get_figwidth()) * 1.1/np.ptp(axis.get_ylim()))
    profiles = _schematic_profiles(segments, transverse)
    max_width = max((float(widths.max()) for _, widths in profiles.values()), default=1.)
    units_per_point = np.ptp(axis.get_ylim())/(axes_box.height*axis.figure.get_figheight()*72.)
    slopes = np.diff(y)/np.diff(x)
    angles = np.degrees(np.arctan(slopes*slope_scale))
    for i, (start, end) in enumerate(zip(stations, stations[1:])):
        key = (start['component']['name'], end['component']['name'])
        segment = segments.get(key)
        available = segment is not None and segment.get('transmitted', True)
        if key in profiles:
            fraction, widths = profiles[key]
            xs = x[i]+fraction*(x[i+1]-x[i])
            centre = y[i]+fraction*(y[i+1]-y[i])
            # Compress the range so the waist stays legible at slide scale.
            half_width = (1.25+7.25*np.sqrt(widths/max_width))*scale*units_per_point
            band = axis.fill_between(xs, centre-half_width, centre+half_width,
                        facecolor=_ENVELOPE, edgecolor=_ENVELOPE, linewidth=.45, alpha=.30, zorder=1.7)
            band.set_gid('schematic-envelope')
        line_width = (1.8 if key in profiles else 3.4) if available else 1.5
        line, = axis.plot(x[i:i+2], y[i:i+2], color=_BEAM if available else _RULE,
                          lw=line_width*scale, ls='-' if available else '--',
                          solid_capstyle='round', zorder=2)
        line.set_gid('schematic-beam' if available else 'schematic-reference')
    for i, station in enumerate(stations):
        kind = _schematic_kind(station['component'])
        nearby = angles[max(0, i-1):i+1]
        angle = float(nearby.mean()) if len(nearby) else 0.
        _schematic_symbol(axis, kind, x[i], y[i], angle, scale)
    if names:
        _label_stations(axis, stations, x, y, 9.0*scale)


def _draw_path_ruler(axis, stations, x, scale):
    axis.set(xlim=(-.05,1.05), ylim=(0.,1.))
    axis.set_axis_off()
    axis.text(0., .96, 'Cumulative beam path [m]', transform=axis.transAxes, va='top',
              color=_INK, fontsize=10*scale, weight='bold')
    axis.hlines(.45, x[0], x[-1], colors=_RULE, linewidth=1.3)
    axis.vlines(x, .38, .52, colors=_MUTED, linewidth=.9)
    # Ticks identify every station. Label only the values that have room.
    since = -math.inf
    for station, position in zip(stations,x):
        distance = station['distance']
        if distance is None or position-since<.066 or (0.<x[-1]-position<.066 and stations[-1]['distance'] is not None):
            continue
        number = f'{distance/1000.:.3f}'.rstrip('0').rstrip('.')
        axis.text(position,.25,number,color=_MUTED,ha='center',va='center',fontsize=8.5*scale)
        since = position


def build_schematic_figure(layout, figure=None, *, longitudinal_range=None, view_label=None):
    """Draw two coordinated, deliberately rescaled beamline projections."""
    figure = Figure(figsize=(16.,9.), dpi=100) if figure is None else figure
    figure.clear()
    figure.set_facecolor('white')
    stations = _schematic_stations(layout, longitudinal_range)
    if not stations:
        figure.text(.5,.53,'Beamline geometry unavailable',ha='center',va='center',fontsize=16,color=_INK)
        return figure
    scale = min(1.25, max(.7, min(figure.get_figwidth()/11., figure.get_figheight()/5.4)))
    x = _schematic_spacing(stations)
    filename = layout['summary']['filename']
    title = Path(filename).stem.replace('_',' ')
    figure.text(.06,.918,title,va='baseline',fontsize=23*scale,weight='bold',color=_INK)
    settings = ['Beamline schematic']
    reference = layout.get('reference', {})
    for key, fmt in (('energy_ev','{:g} eV'),('cff','c = {:g}'),('line_density_l_mm','{:g} lines/mm')):
        value = reference.get(key)
        if value is not None:
            settings.append(fmt.format(value))
    if view_label:
        settings.append(view_label)
    figure.text(.06,.862,'  ·  '.join(settings),va='baseline',fontsize=10.6*scale,color=_MUTED)
    segments = {(s['from'],s['to']):s for s in layout['segments']}
    kinds = {_schematic_kind(station['component']) for station in stations}
    handles = [Line2D([], [], lw=3, color=_BEAM, label='Nominal beam')]
    handles.extend(Line2D([],[], marker='s', markersize=6.5, ls='none', color=colour, label=label)
                   for kind,(label,colour) in _OPTICS.items() if kind in kinds)
    has_continuation = any(not segments.get((a['component']['name'],b['component']['name']), {}).get('transmitted', False)
                           for a,b in zip(stations,stations[1:]))
    if has_continuation:
        handles.append(Line2D([],[], lw=1.4, ls='--', color=_RULE, label='Stored element order'))
    figure.legend(handles=handles, loc='upper left', bbox_to_anchor=(.054,.835), ncol=len(handles),
                  frameon=False, handlelength=1.4, handletextpad=.45, columnspacing=1.4, fontsize=8.6*scale)
    top = figure.add_axes((.06,.491,.88,.268))
    side = figure.add_axes((.06,.237,.88,.214))
    _draw_projection(top,stations,x,segments,0,scale,names=True)
    _draw_projection(side,stations,x,segments,1,scale)
    _draw_path_ruler(figure.add_axes((.06,.081,.88,.141)),stations,x,scale)
    has_envelope = any(item.get_gid()=='schematic-envelope' for axis in (top, side) for item in axis.collections)
    footer = ('Paraxial beam envelope and layout scaled for illustration. Ruler shows physical distances.'
              if has_envelope else 'Schematic layout. Beam envelope unavailable for this view. Ruler shows physical distances.')
    figure.text(.06,.040,'RML reference  ·  '+footer,fontsize=8.5*scale,color=_MUTED,va='baseline')
    return figure
