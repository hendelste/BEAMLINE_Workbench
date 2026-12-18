"""Conservative ribbons for the photon streams already stored in a trace point."""
from beamline_core import theme as paint
from dataclasses import dataclass
import math

COLOURS = {'Beam': paint.CYAN, 'Blocked': paint.AMBER, 'Absorbed': paint.RED,
           'Other': paint.PURPLE, 'Before': paint.PINK, 'Unresolved': '#8291a3'}
_OTHER_NOTE = 'Other = remaining local loss, including unselected grating orders.'


@dataclass(frozen=True)
class Station:
    name: str
    delivered: float
    losses: tuple


def stations(rows):
    """Split only recorded loss channels. Never interpolate a missing station."""
    if len(rows) < 2 or rows[0].index != 0 or not rows[-1].endpoint:
        raise ValueError('A source and a target with element footprints are required.')
    result = []
    previous = None
    for i, row in enumerate(rows):
        if row.index != i:
            raise ValueError('Missing stations prevent a continuous photon balance.')
        value = row.outgoing_ph_s
        if row.endpoint or (value is None and (row.cumulative_percent is not None or row.stage == 'recorded')):
            value = row.incoming_ph_s
        if value is None:
            raise ValueError(f'No transmitted or observed rate recorded at {row.element}.')
        if not i and not value:
            raise ValueError('No photons were launched in this trace.')
        parts = []
        if i:
            tol = result[0].delivered * 1e-12
            remaining = previous - value
            for label, amount in (('Before', row.before_ph_s), ('Blocked', row.blocked_ph_s),
                                  ('Absorbed', row.absorbed_ph_s), ('Other', row.other_ph_s)):
                if amount is not None:
                    if amount < -tol:
                        raise ValueError(f'Negative {label.lower()} rate at {row.element}.')
                    if amount > 0:
                        parts.append((label, amount))
                        remaining -= amount
            if remaining < -tol:
                raise ValueError(f'Inconsistent photon rates at {row.element}. Check the saved trace.')
            if remaining > tol:
                parts.append(('Unresolved', remaining))
        result.append(Station(f'{i+1}  {row.element}', value, tuple(parts)))
        previous = value
    return result


@dataclass(frozen=True)
class Comparison:
    a: Station
    b: Station
    plane: str
    local_a: float | None
    local_b: float | None
    path_pp: float | None

    @property
    def local_pp(self):
        if self.local_a is not None and self.local_b is not None:
            return self.local_b - self.local_a

    @property
    def flux_percent(self):
        if self.a.delivered:
            return 100 * (self.b.delivered - self.a.delivered) / self.a.delivered


def compare_stations(left, right):
    """Match physical observations before comparing rates, including single-stage files."""
    flows = stations(left), stations(right)
    if len(left) != len(right):
        raise ValueError('Different beamline lengths. Choose two traces with the same stations.')
    pairs = []
    for i, (a, b) in enumerate(zip(left, right)):
        if a.element != b.element or a.endpoint != b.endpoint:
            raise ValueError(f'Station {i+1} differs ({a.element} / {b.element}). Check the beamline order.')
        use_out = not a.endpoint and None not in (a.outgoing_ph_s, b.outgoing_ph_s)
        if not use_out and None in (a.incoming_ph_s, b.incoming_ph_s):
            raise ValueError(f'No common observation at {a.element}. Choose two traces with matching stages.')
        aligned = []
        path = []
        preceding = (pairs[-1].a, pairs[-1].b) if i else (None, None)
        for row, flow, previous in zip((a, b), flows, preceding):
            station = flow[i]
            value = row.outgoing_ph_s if use_out else row.incoming_ph_s
            if i:
                # A legacy mirror may only have incident light. When a plane shifts,
                # the original interval breakdown no longer applies to these endpoints.
                if station.delivered != value or previous.delivered != flow[i-1].delivered:
                    loss = previous.delivered - value
                    if loss < -flow[0].delivered * 1e-12:
                        raise ValueError(f'Inconsistent photon rates at {row.element}.')
                    station = Station(station.name, value, (('Unresolved', loss),) if loss > 0 else ())
                if row.before_ph_s is not None and previous.delivered and previous.delivered == flow[i-1].delivered:
                    path.append(100 * row.incoming_ph_s / previous.delivered)
            aligned.append(station)
        pairs.append(Comparison(*aligned, 'out' if use_out else 'in', a.local_percent, b.local_percent,
                                path[1]-path[0] if len(path)==2 else None))
    return pairs


def _stream(ax, visible, x, scale, colour, spread):
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch, Rectangle
    def ribbon(a, b, x0, x1, width, colour):
        if width <= 0:
            return
        mid = (a+b)/2
        points = [(x0,a), (x0,mid), (x1,mid), (x1,b), (x1+width,b),
                  (x1+width,mid), (x0+width,mid), (x0+width,a), (x0,a)]
        path = Path(points, [1,4,4,4,2,4,4,4,79])
        ax.add_patch(PathPatch(path, facecolor=colour, lw=0, alpha=.76))

    def branch(a, b, pos, parts):
        for j, (category, rate) in enumerate(parts):
            w = rate*scale
            end = pos+spread+.005*j
            ribbon(a, b, pos, end, w, COLOURS[category])
            ax.add_patch(Rectangle((end, b), w, .055, color=COLOURS[category], lw=0))
            pos += w

    for i, station in enumerate(visible):
        y = i+.19
        width = station.delivered * scale
        if i:
            # Keep the entire incident beam up to this station. Only losses
            # between recorded planes may peel off before the station bar.
            local = [(k,v) for k,v in station.losses if k in ('Blocked','Absorbed','Other')]
            path = [(k,v) for k,v in station.losses if k in ('Before','Unresolved')]
            incident = width + sum(v for _,v in local)*scale
            ribbon(y-1+.045, y-.045, x, x, incident, colour)
            if path:
                ribbon(y-1+.045, y-.60, x+incident, x+incident, sum(v for _,v in path)*scale, colour)
                branch(y-.60, y-.24, x+incident, path)
            branch(y-.045, y+.28, x+width, local)
        ax.add_patch(Rectangle((x, y-.045), width, .09, color=colour, lw=0))
        # Tick marks identify true sub-pixel beams without inflating the ribbon.
        ax.plot([x-.008, x-.002], [y, y], color=paint.INK, lw=1.2)


def draw_sankey(figure, data, caption, start=0):
    """The width scale is constant along the entire visible part of the beamline."""
    from matplotlib.patches import Rectangle
    figure.clear()
    visible = data[start:]
    reference = visible[0].delivered
    if len(visible) < 2 or reference <= 0:
        raise ValueError('Select a plane with positive flux before the target.')
    ax = figure.add_axes([.018, .02, .964, .96])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(len(visible)+.66, -2.05)
    ink, muted = paint.INK, paint.MUTED
    def text(x, y, value, size=10, colour=ink, bold=False, align='left'):
        ax.text(x, y, value, fontsize=size, weight='bold' if bold else 'normal',
                va='center', ha=align, color=colour, parse_math=False)
    text(.008, -1.72, caption, 12, bold=True)
    for k, (label, colour) in enumerate(COLOURS.items()):
        x = .008 + k*.163
        ax.add_patch(Rectangle((x, -1.25), .013, .21, color=colour, lw=0))
        text(x+.019, -1.14, label, 9.5)
    for x, label, ha in ((.008, 'Station', 'left'), (.23, 'Photon flow', 'left'),
                         (.715, 'Beam [ph/s]', 'right'), (.834, 'Of source', 'right'),
                         (.99, 'Loss [ph/s]', 'right')):
        text(x, -.48, label, 9.5, muted, True, ha)
    _stream(ax, visible, .23, .288/reference, COLOURS['Beam'], .056)
    for i, station in enumerate(visible):
        y = i+.19
        name = station.name
        text(.008, y, name if len(name)<=23 else name[:22]+'…', 9.5, bold=i in (0,len(visible)-1))
        text(.715, y, f'{station.delivered:.4g}', 10, ink, True, 'right')
        text(.834, y, f'{station.delivered/data[0].delivered:.3%}', 9.5, muted, False, 'right')
        total = sum(v for _, v in station.losses)
        text(.99, y, f'{total:.3g}' if i else '—', 9.5, paint.AMBER if total and i else muted, False, 'right')
    text(.008, len(visible)-.07, f'Width reference   {reference:.4g} ph/s    ·    Loss includes the preceding path.', 9, muted)
    text(.008, len(visible)+.34, _OTHER_NOTE+'    ·    Unresolved = no stored breakdown.', 9, muted)
    return ax


def draw_comparison(figure, pairs, captions, start=0):
    """Two absolute photon flows, with local efficiency changes separate from path losses."""
    from matplotlib.patches import Rectangle
    figure.clear()
    rows = pairs[start:]
    if start < 0 or len(rows) < 2:
        raise ValueError('Select a plane before the target.')
    reference = max(rows[0].a.delivered, rows[0].b.delivered)
    if reference <= 0:
        raise ValueError('Select a plane with positive flux before the target.')
    ax = figure.add_axes([.015, .015, .97, .97])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    n = len(rows)
    ax.set_ylim(n+1.07, -2.72)
    ink, muted, teal, blue = paint.INK, paint.MUTED, paint.CYAN, paint.BLUE

    def label(x, y, value, colour=ink, bold=False, align='left', size=9.5):
        ax.text(x, y, value, fontsize=size, weight='bold' if bold else 'normal',
                va='center', ha=align, color=colour, parse_math=False)

    for i, colour in enumerate((teal, blue)):
        label(.006, -2.39+i*.51, 'AB'[i]+'    '+captions[i], colour, True, size=10)
    for k, key in enumerate(list(COLOURS)[1:]):
        x = .006 + k*.118
        ax.add_patch(Rectangle((x, -1.42), .012, .22, color=COLOURS[key], lw=0))
        label(x+.017, -1.31, key, muted, size=9)
    label(.995, -1.31, f'Shared width scale   ·   {reference:.4g} ph/s', muted, align='right')
    label(.006, -.56, 'Station', muted, True)
    label(.207, -.56, 'A', teal, True)
    label(.366, -.56, 'B', blue, True)
    for x, name, colour in ((.605,'A [ph/s]',teal), (.706,'B [ph/s]',blue), (.8,'Δ flux [%]',ink),
                            (.897,'Δ path [pp]',ink), (.995,'Δ local [pp]',ink)):
        label(x, -.56, name, colour, True, 'right', 9)
    largest = max((abs(r.local_pp) for r in rows if r.local_pp is not None), default=0.)
    for i, row in enumerate(rows):
        y = i+.19
        highlight = row.local_pp is not None and abs(row.local_pp) == largest and largest >= .005
        bg = paint.SELECTED if highlight else (paint.FIELD if i%2 == 0 else paint.PANEL)
        ax.add_patch(Rectangle((0, y-.49), 1, .98, color=bg, lw=0, zorder=-1))
        name = row.a.name
        label(.006, y, name if len(name)<=21 else name[:20]+'…', ink, highlight or i in (0,n-1), size=9)
        label(.19, y, row.plane, muted, align='right', size=8.5)
        for x, stage, colour in ((.605,row.a,teal), (.706,row.b,blue)):
            label(x, y, f'{stage.delivered:.4g}', colour, True, 'right')
        for x, value in ((.8,row.flux_percent), (.897,row.path_pp), (.995,row.local_pp)):
            changed = value is not None and abs(value) >= .005
            colour = (paint.GREEN if value > 0 else paint.RED) if changed else muted
            value_text = (f'{value:+.2f}' if abs(value)<10000 else f'{value:+.2g}') if changed else (
                '—' if value is None else '0.00')
            label(x, y, value_text, colour, changed and x==.995, 'right')
    _stream(ax, [r.a for r in rows], .207, .115/reference, teal, .022)
    _stream(ax, [r.b for r in rows], .366, .115/reference, blue, .022)
    label(.006, n-.03, 'Δ flux relative to A    ·    Δ path to station and Δ local transmission = B − A in percentage points (pp)',
          muted, size=9)
    note = 'Gold marks the largest visible |Δ local|.' if largest >= .005 else 'No local change resolved at 0.01 pp.'
    if all(r.local_pp is None for r in rows):
        note = 'No common local transmission data.'
    label(.006, n+.38, note+'    ·    — unavailable or undefined', muted, size=9)
    label(.006, n+.79, _OTHER_NOTE+'    ·    Grey = unresolved loss between recorded planes.', muted, size=9)
    return ax
