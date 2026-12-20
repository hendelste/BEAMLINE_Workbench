"""Presentation view of an RML reference layout, independent of the tracer."""

from beamline_core import theme as paint
from pathlib import Path
import math
import textwrap

import numpy as np
from matplotlib.collections import PolyCollection
from beamline_core.plot_theme import Figure
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as MarkerPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import ScaledTranslation

from .beam_guide import clip_envelope_to_surface, guide_profile


_INK = paint.INK
_MUTED = paint.MUTED
_RULE = paint.EDGE
_SOURCE_AXIS = '#7b8d9b'
_SOURCE_AXIS_STYLE = (0, (4, 3))
_BEAM = paint.AMBER
_ENVELOPE = paint.BRIGHT
_TURN_TOLERANCE = 1.e-6  # radians, above RML direction rounding
_OPTICS = {
    'source': ('Source', paint.INK),
    'mirror': ('Mirror', paint.RED),
    'grating': ('Grating', paint.CYAN),
    'crystal': ('Crystal', paint.PURPLE),
    'aperture': ('Aperture', paint.MUTED),
    'slit': ('Slit', paint.INK),
    'foil': ('Filter', paint.AMBER),
    'detector': ('Image plane (passive)', paint.BLUE),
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
            stations.append(dict(component=component, point=point, distance=distance, drift=drift))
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


def _schematic_symbol(axis, kind, x, y, angle, scale, *, beam_in_front, turn, outline_only=False):
    colour = _OPTICS[kind][1]
    transform = axis.transData
    if kind in ('mirror', 'grating', 'crystal'):
        half_height = .26
        marker = MarkerStyle([(-1.,-half_height), (1.,-half_height), (1.,half_height),
                              (-1.,half_height), (-1.,-half_height)]).rotated(deg=angle)
        size = 23.
        if turn is not None and abs(turn)>_TURN_TOLERANCE:
            # Move only the graphic, by half the symbol thickness on the
            # back side of the reflecting edge. Marker size is in points.
            shift_in = -math.copysign(.5*size*scale*half_height/72., turn)
            radians = math.radians(angle)
            transform = transform + ScaledTranslation(-shift_in*math.sin(radians), shift_in*math.cos(radians),
                                                       axis.figure.dpi_scale_trans)
    elif kind in ('slit', 'aperture'):
        half = .17 if kind=='slit' else .24
        top = [(-half,.22), (half,.22), (half,1.), (-half,1.), (-half,.22)]
        commands = [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.LINETO, MarkerPath.CLOSEPOLY]
        marker = MarkerPath(top+[(xx,-yy) for xx,yy in top],commands*2)
        size = 16.
    else:
        marker, size = {'source':('s',15.),'foil':('d',10.),'detector':('o',11.)}.get(kind,('D',8.))
    icon, = axis.plot(x, y, marker=marker, markersize=size*scale, linestyle='none',
                      markerfacecolor='none' if outline_only else colour,
                      markeredgecolor=colour if outline_only else 'white',
                      markeredgewidth=(.85 if outline_only else .55)*scale,
                      zorder=1.9 if beam_in_front else 5, transform=transform)
    icon.set_gid(f'schematic-symbol-{kind}')
    return icon


def _home_labels(axis, stations, x, y, size):
    """Fit the names in rows measured in points, independent of the beam offset."""
    box = axis.get_position()
    width = box.width * axis.figure.get_figwidth() * 72.
    height = box.height * axis.figure.get_figheight() * 72.
    names = [textwrap.wrap(s['component']['name'].replace('_', ' '), width=20)
             or ['Element'] for s in stations]
    widths = [max(TextPath((0, 0), line, size=1.).get_extents().width for line in lines)
              for lines in names]
    # Fit the top half of the small Home canvas. Keep the end labels in
    # bounds, even for long source and detector names at high DPI.
    while True:
        rows, right, heights = [], [], []
        for xx, lines, units in zip(x, names, widths):
            half = (units * size * .54 + 2.) / width * 1.1
            centre = np.clip(xx, -.05 + half, 1.05 - half)
            lane = next((i for i, end in enumerate(right) if centre-half >= end), len(right))
            if lane == len(right):
                right.append(0.)
                heights.append(0.)
            right[lane] = centre + half
            heights[lane] = max(heights[lane], size * 1.35 * len(lines))
            rows.append((lane, centre))
        if sum(heights) <= height * .48 or size <= 5.:
            break
        size -= .5
    for station, xx, yy, lines, (row, centre) in zip(stations, x, y, names, rows):
        span = np.ptp(axis.get_ylim())
        top = axis.get_ylim()[1] - span * sum(heights[row+1:]) / height
        bottom = top - span * size * 1.35 * len(lines) / height
        axis.plot([xx, centre], [yy+.085, bottom], color=_RULE, lw=.6, zorder=1)
        index = station['component']['index']
        label = axis.text(centre, top, '\n'.join(lines), ha='center', va='top', color=_INK,
                          fontsize=size, linespacing=1.02, zorder=6, picker=True, label=index)
        label.set_gid(f'schematic-label-{index}')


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


def _projected_turn(component, transverse):
    before, after = component.get('incident_direction'), component.get('exit_direction')
    if before is None or after is None:
        return None
    along, across = before[2], before[transverse]
    next_along, next_across = after[2], after[transverse]
    if min(math.hypot(along, across), math.hypot(next_along, next_across)) < _TURN_TOLERANCE:
        return None
    return math.atan2(along*next_across-across*next_along, along*next_along+across*next_across)


def _label_turn(axis, component, x, y, turn, scale, *, above):
    # The opening between the beam legs is supplementary to the change in
    # propagation direction. Use the actual projection before diagram scaling.
    deflection = math.degrees(abs(turn))
    decimals = max(1, math.ceil(-math.log10(deflection)))
    opening = f'{180.-deflection:.{decimals}f}'.rstrip('0').rstrip('.')
    label = axis.annotate(f'{opening}°', (x,y), xytext=(0.,11.*scale if above else -11.*scale),
                          textcoords='offset points', ha='center',
                          va='bottom' if above else 'top', fontsize=7.1*scale, color=_MUTED, zorder=6)
    label.set_gid(f"schematic-angle-{component['index']}")


def _monochromator_indices(components):
    indices = set()
    for i, component in enumerate(components):
        if component['kind'] == 'grating':
            indices.add(component['index'])
            if i and components[i-1]['type'].casefold() == 'plane mirror':
                indices.add(components[i-1]['index'])
    if not indices:
        crystals = [c['index'] for c in components if c['kind'] == 'crystal']
        if len(crystals) >= 2:
            indices.update(crystals[:2])
    return indices


def _draw_end_offset(axis, x, beam_y, axis_y, offset_mm, transverse, scale):
    box = axis.get_position()
    width_pt = box.width*axis.figure.get_figwidth()*72.
    height_pt = box.height*axis.figure.get_figheight()*72.
    dimension_x = x+11.*scale*np.ptp(axis.get_xlim())/width_pt
    if abs(beam_y-axis_y)*height_pt/np.ptp(axis.get_ylim()) >= 7.*scale:
        axis.hlines([beam_y,axis_y],x,dimension_x,color=_SOURCE_AXIS,lw=.6,zorder=1.5,clip_on=False)
        axis.annotate('',(dimension_x,beam_y), (dimension_x,axis_y),
                      arrowprops=dict(arrowstyle='<->', color=_MUTED, lw=.7, mutation_scale=7.*scale,
                                      shrinkA=0., shrinkB=0.), annotation_clip=False)
    if offset_mm >= 1000.:
        value, unit = f'{offset_mm/1000.:.3f}', 'm'
    else:
        value, unit = f'{offset_mm:.2f}', 'mm'
    value = value.rstrip('0').rstrip('.')
    coordinate = 'X' if transverse==0 else 'Y'
    label = axis.annotate(f'Δ{coordinate} {value} {unit}',(dimension_x,(beam_y+axis_y)/2.),
                          xytext=(3.*scale,0.),textcoords='offset points',ha='left',va='center',
                          fontsize=7.1*scale,color=_MUTED,annotation_clip=False)
    label.set_gid('schematic-end-offset')


def _schematic_surface_angle(component, transverse, before, after, turn):
    """Keep the RML incidence/diffraction asymmetry under schematic scaling."""
    tangent = component['basis']['z']
    incident = component['incident_direction']
    relative = math.atan2(incident[2]*tangent[transverse] - incident[transverse]*tangent[2],
                          incident[2]*tangent[2] + incident[transverse]*tangent[transverse])
    # The tangent is an undirected surface. Use the orientation nearest the incoming ray.
    relative = 0.5 * math.atan2(math.sin(2. * relative), math.cos(2. * relative))
    fraction = relative / turn
    return before + (after-before) * (fraction if 0. < fraction < 1. else 0.5)


def _draw_projection(axis, stations, x, segments, transverse, scale, *, names=False,
                     source_axis=None, dimension_end=False, variable_angles=(), physical_faces=False,
                     compact=False):
    points = np.asarray([station['point'] for station in stations])
    keys = [(a['component']['name'], b['component']['name']) for a,b in zip(stations,stations[1:])]
    turns = [_projected_turn(station['component'], transverse) for station in stations]
    # Keep one straight line between physical bends even where diagram stations
    # are spaced apart for readability. Break the line at missing geometry.
    anchors = [i for i,turn in enumerate(turns) if i in (0,len(stations)-1)
               or turn is None or abs(turn)>_TURN_TOLERANCE
               or keys[i-1] not in segments or keys[i] not in segments]
    coordinates = points[:, transverse]
    reference = None
    if source_axis is not None:
        origin, direction = source_axis
        axis_at_stations = origin[transverse]+(points[:,2]-origin[2])*direction[transverse]/direction[2]
        # Preserve the transverse offsets at physical stations while drawing
        # a straight source axis through the schematic longitudinal scale.
        coordinates = coordinates-axis_at_stations
        reference = axis_at_stations
        if len(x)>1:
            reference = np.interp(x, x[[0,-1]], axis_at_stations[[0,-1]])
    coordinates = np.interp(x, x[anchors], coordinates[anchors])
    if reference is not None:
        coordinates += reference
    extent = coordinates if reference is None else np.r_[coordinates,reference]
    centre = (extent.max()+extent.min())/2.
    span = float(np.ptp(extent))
    magnification = .65/span if span>1.e-6 else 0.
    y = (coordinates-centre)*magnification
    ylim = (-.50,1.50) if compact else (-.67,1.34) if names else (-.60,.79)
    if compact:
        height_pt = axis.get_position().height * axis.figure.get_figheight() * 72.
        # Reserve the rotated mirror symbol plus its offset from the beam.
        margin = 2. * 15. * scale / height_pt
        pad = .325 / max(.16, 1.-2.*margin)
        ylim = (-max(.50, pad), 3.*max(.50, pad))
    axis.set(xlim=(-.05,1.05), ylim=ylim)
    axis.set_axis_off()
    if not compact:
        axis.text(0., .98, 'Top view  ·  Z / X' if transverse==0 else 'Side view  ·  Z / Y',
                  transform=axis.transAxes, ha='left', va='top', color=_INK, fontsize=11*scale, weight='bold')
    axes_box=axis.get_position()
    if reference is not None and not compact:
        axis_y = (reference-centre)*magnification
        line, = axis.plot(x[[0,-1]], axis_y[[0,-1]], color=_SOURCE_AXIS, lw=.7*scale,
                          ls=_SOURCE_AXIS_STYLE, zorder=1.5)
        line.set_gid('schematic-source-axis')
        if dimension_end:
            end_offset = abs(float(points[-1,transverse]-axis_at_stations[-1]))
            _draw_end_offset(axis,x[-1],y[-1],axis_y[-1],end_offset,transverse,scale)
    slope_scale=(axes_box.height*axis.figure.get_figheight() /
                (axes_box.width*axis.figure.get_figwidth()) * 1.1/np.ptp(axis.get_ylim()))
    profiles = _schematic_profiles(segments, transverse)
    max_width = max((float(widths.max()) for _, widths in profiles.values()), default=1.)
    units_per_point = np.ptp(axis.get_ylim())/(axes_box.height*axis.figure.get_figheight()*72.)
    slopes = np.diff(y)/np.diff(x)
    angles = np.degrees(np.arctan(slopes*slope_scale))
    faces = {}
    if physical_faces:
        for i, station in enumerate(stations[1:-1], 1):
            component = station['component']
            turn = turns[i]
            if (component['index'] not in variable_angles or not component.get('basis') or
                    turn is None or abs(turn) <= _TURN_TOLERANCE):
                continue
            angle = _schematic_surface_angle(component,transverse,angles[i-1],angles[i],turn)
            slope = math.tan(math.radians(angle)) / slope_scale
            faces[i] = (angle, slope, math.copysign(1.,turn))
    for i, key in enumerate(keys):
        segment = segments.get(key)
        available = segment is not None and segment.get('transmitted', True)
        if key in profiles:
            fraction, widths = profiles[key]
            xs = x[i]+fraction*(x[i+1]-x[i])
            centre = y[i]+fraction*(y[i+1]-y[i])
            # Compress the range so the waist stays legible at slide scale.
            half_width = (1.25+7.25*np.sqrt(widths/max_width))*scale*units_per_point
            vertices = np.column_stack((np.r_[xs,xs[::-1]],
                                        np.r_[centre-half_width,(centre+half_width)[::-1]]))
            for end in (i,i+1):
                if end in faces:
                    _, slope, beam_side = faces[end]
                    vertices = clip_envelope_to_surface(vertices,(x[end],y[end]),slope,beam_side)
            if len(vertices) >= 3:
                band = PolyCollection([vertices],facecolor=_ENVELOPE,edgecolor=_ENVELOPE,
                                      linewidth=.45,alpha=.30,zorder=1.7)
                band.set_gid('schematic-envelope')
                axis.add_collection(band,autolim=False)
        line_width = (1.8 if key in profiles else 3.4) if available else 1.5
        line, = axis.plot(x[i:i+2], y[i:i+2], color=_BEAM if available else _RULE,
                          lw=line_width*scale, ls='-' if available else '--',
                          solid_capstyle='butt' if physical_faces else 'round', zorder=2)
        line.set_gid('schematic-beam' if available else 'schematic-reference')
    for i, station in enumerate(stations):
        component = station['component']
        kind = _schematic_kind(component)
        nearby = angles[max(0, i-1):i+1]
        angle = faces[i][0] if i in faces else float(nearby.mean()) if len(nearby) else 0.
        beam_in_front = False
        if kind in ('mirror', 'grating', 'crystal'):
            depth_turn = _projected_turn(component, 1-transverse)
            if depth_turn is not None:
                # Top view shows the beam through vertically steering optics.
                # With +Z right and +Y up, the side view looks from −X.
                if transverse==0:
                    beam_in_front = (abs(depth_turn)>_TURN_TOLERANCE and turns[i] is not None
                                     and abs(turns[i])<=_TURN_TOLERANCE)
                else:
                    beam_in_front = depth_turn < -_TURN_TOLERANCE
            if (not compact and component['index'] not in variable_angles and turns[i] is not None
                    and abs(turns[i])>_TURN_TOLERANCE):
                _label_turn(axis, component, x[i], y[i], turns[i], scale, above=not names and turns[i]>0.)
        projected_footprint = physical_faces and component['index'] in variable_angles and beam_in_front
        icon = _schematic_symbol(axis,kind,x[i],y[i],angle,scale,beam_in_front=beam_in_front,
                                 turn=turns[i],outline_only=projected_footprint)
        if compact:
            icon.set_label(component['index'])
            icon.set_picker(max(6., icon.get_markersize()/2.))
        if projected_footprint:
            hit, = axis.plot(x[i],y[i],marker='o',ms=2.6*scale,mfc=paint.PANEL,mec=_OPTICS[kind][1],
                             mew=.8,ls='none',zorder=6)
            hit.set_gid('schematic-reflection-point')
    if names:
        label_stations = _home_labels if compact else _label_stations
        label_stations(axis, stations, x, y, 9.0*scale)


def _draw_path_ruler(axis, stations, x, scale):
    axis.set(xlim=(-.05,1.05), ylim=(0.,1.))
    axis.set_axis_off()
    for y, title in ((.98,'Distance between elements [m]'),(.14,'Cumulative beam path [m]')):
        axis.text(0., y, title, transform=axis.transAxes, va='top',
                  color=_INK, fontsize=9.6*scale, weight='bold')
    axis.hlines(.50, x[0], x[-1], colors=_RULE, linewidth=1.3)
    axis.vlines(x, .43, .57, colors=_MUTED, linewidth=.9)
    size = 8.5*scale
    if len(x)>1:
        width_pt = axis.get_position().width*axis.figure.get_figwidth()*72.
        size = min(size, float(np.diff(x).min())*width_pt/np.ptp(axis.get_xlim())/3.6)
    for i, (start,end) in enumerate(zip(stations,stations[1:])):
        a,b = start['distance'],end['distance']
        gap = b-a if a is not None and b is not None else None
        if gap is None and end['component']['index']==start['component']['index']+1:
            gap = end['drift']
        if gap is not None and gap>=0.:
            number = f'{gap/1000.:.3f}'.rstrip('0').rstrip('.')
            label = axis.text((x[i]+x[i+1])/2.,.61,number,color=_MUTED,ha='center',va='center',fontsize=size)
            label.set_gid('schematic-gap-distance')
    for station, position in zip(stations,x):
        distance = station['distance']
        if distance is not None:
            number = f'{distance/1000.:.3f}'.rstrip('0').rstrip('.')
            label = axis.text(position,.30,number,color=_MUTED,ha='center',va='center',fontsize=size)
            label.set_gid('schematic-path-distance')


def build_schematic_figure(layout, figure=None, *, longitudinal_range=None, view_label=None, compact=False):
    """Draw a compact side view or two coordinated, rescaled projections."""
    if figure is None:
        figure = Figure(figsize=(11.,1.6) if compact else (16.,9.), dpi=100)
    figure.clear()
    figure.set_facecolor(paint.PANEL)
    stations = _schematic_stations(layout, longitudinal_range)
    if not stations:
        figure.text(.5,.53,'Beamline geometry unavailable',ha='center',va='center',fontsize=16,color=_INK)
        return figure
    scale = min(1.25, max(.7, min(figure.get_figwidth()/11., figure.get_figheight()/5.4)))
    x = _schematic_spacing(stations)
    segments = {(s['from'],s['to']):s for s in layout['segments']}
    components = layout['components']
    source = components[0]
    origin = source.get('hit_mm') or source.get('position_mm')
    direction = source.get('exit_direction')
    source_axis = None
    if source['kind']=='source' and origin is not None and direction is not None and abs(direction[2])>1.e-9:
        source_axis = (origin,direction)
    if compact:
        figure.set_facecolor(paint.BASE)
        axis = figure.add_axes((.045,.055,.91,.89))
        scale = min(1., max(.70, figure.get_figwidth()/11.))
        _draw_projection(axis, stations, x, segments, 1, scale, names=True, source_axis=source_axis, compact=True)
        return figure
    title = Path(layout['summary']['filename']).stem.replace('_',' ')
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
    kinds = {_schematic_kind(station['component']) for station in stations}
    handles = [Line2D([], [], lw=3, color=_BEAM, label='Nominal beam')]
    if source_axis is not None:
        handles.append(Line2D([],[], lw=.85, ls=_SOURCE_AXIS_STYLE, color=_SOURCE_AXIS, label='Source axis'))
    handles.extend(Line2D([],[], marker='o' if kind == 'detector' else 's', markersize=6.5, ls='none', color=colour, label=label)
                   for kind,(label,colour) in _OPTICS.items() if kind in kinds)
    has_continuation = any(not segments.get((a['component']['name'],b['component']['name']), {}).get('transmitted', False)
                           for a,b in zip(stations,stations[1:]))
    if has_continuation:
        handles.append(Line2D([],[], lw=1.4, ls='--', color=_RULE, label='Stored element order'))
    figure.legend(handles=handles, loc='upper left', bbox_to_anchor=(.054,.835), ncol=len(handles),
                  frameon=False, handlelength=1.4, handletextpad=.45, columnspacing=1.4, fontsize=8.6*scale)
    top = figure.add_axes((.06,.491,.88,.268))
    side = figure.add_axes((.06,.237,.88,.214))
    pgm_range = (layout.get('range_hints_m') or {}).get('pgm')
    pgm_detail = longitudinal_range is not None and pgm_range is not None and np.allclose(longitudinal_range,pgm_range)
    projection_options = dict(source_axis=source_axis, dimension_end=stations[-1]['component'] is components[-1],
                              variable_angles=_monochromator_indices(components),physical_faces=pgm_detail)
    _draw_projection(top,stations,x,segments,0,scale,names=True,**projection_options)
    _draw_projection(side,stations,x,segments,1,scale,**projection_options)
    _draw_path_ruler(figure.add_axes((.06,.081,.88,.141)),stations,x,scale)
    has_envelope = any(item.get_gid()=='schematic-envelope' for axis in (top, side) for item in axis.collections)
    footer = ('Paraxial beam envelope and layout scaled for illustration. Ruler shows physical distances.'
              if has_envelope else 'Schematic layout. Beam envelope unavailable for this view. Ruler shows physical distances.')
    if any((label.get_gid() or '').startswith('schematic-angle-') for axis in (top, side) for label in axis.texts):
        footer += ' Angles are between the projected beam legs.'
    figure.text(.06,.040,'RML reference  ·  '+footer,fontsize=8.5*scale,color=_MUTED,va='baseline')
    return figure
