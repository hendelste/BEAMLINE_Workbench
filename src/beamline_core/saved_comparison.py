"""Pair saved numerical results without loading RMLs, changing app state or running a solver."""
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .photon_balance import balance_rows
from .results import load_result, central_cone_profile


SCAN = {
    'beamline_flux': ('Photon flux at target', 'ph/s'),
    'spot_hor_um': ('Horizontal FWHM', 'µm'),
    'spot_ver_um': ('Vertical FWHM', 'µm'),
    'resolving_power': ('Resolving power', 'E/ΔE'),
    'transmission_percent': ('Transmission', '%'),
    'central_cone_flux': ('LW central-cone reference', 'ph/s per 0.1% BW'),
    'source_flux': ('Stored trace source flux', 'ph/s per 0.1% BW'),
    'axuv_current_A': ('AXUV', 'A'), 'gaasp_current_A': ('GaAsP', 'A'),
    'auplate_current_A': ('Gold plate', 'A'),
    'grating_efficiency_percent': ('Grating efficiency', '%'),
    'premirror_reflectivity_percent': ('Premirror reflectivity', '%'),
}
ELEMENT = {
    'recorded': ('Recorded footprint', 'ph/s'), 'incoming_ph_s': ('Incoming', 'ph/s'),
    'outgoing_ph_s': ('Outgoing', 'ph/s'), 'loss': ('Local loss', 'ph/s'),
    'blocked_ph_s': ('Blocked', 'ph/s'), 'absorbed_ph_s': ('Absorbed', 'ph/s'),
    'other_ph_s': ('Other loss', 'ph/s'), 'before_ph_s': ('Lost before', 'ph/s'),
    'local_percent': ('Local transmission', '%'), 'cumulative_percent': ('Of source', '%'),
    'fwhm_x_um': ('Local FWHM X', 'µm'), 'fwhm_vertical_um': ('Local FWHM Y/Z', 'µm'),
}
HEAT = {k+'_W': (k.capitalize(), 'W') for k in
        ('absorbed', 'incident', 'clipped', 'continued', 'reflected', 'diffracted', 'transmitted')}
FEM = {'peak_temperature_c': ('Peak temperature', '°C'), 'mean_temperature_c': ('Mean temperature', '°C'),
       'max_displacement_um': ('Max displacement', 'µm'), 'absorbed_W': ('Absorbed power', 'W')}


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Pair:
    label: str
    unit: str
    a: float | None
    b: float | None
    note: str = ''

    @property
    def delta(self):
        return self.b - self.a if self.a is not None and self.b is not None else None

    @property
    def relative(self):
        if not self.a or self.delta is None or self.unit == '°C':
            return None
        return 100 * self.delta / self.a


@dataclass
class Run:
    path: Path
    kind: str
    meta: dict
    grid: dict | None = None

    @property
    def point(self):
        return self.meta.get('experiment_point') or {}

    @property
    def single(self):
        return self.grid is not None and len(self.grid['energies']) == len(self.grid['c_values']) == 1

    def settings(self):
        m = self.meta
        cfg = m.get('config') or {}
        doc = m.get('beamline') or m.get('rml_document') or {}
        head = doc.get('summary') or {}
        controls = (m.get('effective_controls') or m.get('controls') or {}).get('effective') or {}
        opening = controls.get('front_aperture') or {}
        values = {
            'Beamline': head.get('filename') or m.get('rml_name') or m.get('source_name'),
            'RML SHA-256': doc.get('rml_sha256') or m.get('rml_sha256'),
            'Target': self.point.get('target') or head.get('target'),
            'Tracer': m.get('engine') or m.get('solver'), 'Optics': m.get('optics_mode'),
            'Gap': cfg.get('undulator_sync'), 'Source band': m.get('source_band'),
            'Source model': m.get('source_flux_model'), 'Harmonic selection': (m.get('source_profile') or {}).get('model'),
            'Ring current [mA]': head.get('ring_current_mA'),
            'AU1 width [mm]': opening.get('width_mm', cfg.get('front_width_mm')),
            'AU1 height [mm]': opening.get('height_mm', cfg.get('front_height_mm')),
            'Exit slit [mm]': controls.get('exit_slit_height_mm', cfg.get('exit_slit_height_mm')),
            'Grating [lines/mm]': controls.get('grating_line_density_l_mm', cfg.get('grating_line_density_l_mm')),
            'Rays': m.get('number_rays'), 'Sampling': m.get('sampling') or m.get('mode'),
            'Version': m.get('application'), 'Partial': bool(m.get('partial') or m.get('preview')),
        }
        if self.grid is None:
            values.update({'Energy [eV]': m.get('energy_ev', m.get('energy_eV')), 'Harmonic': m.get('harmonic'),
                           'c': m.get('c_factor'), 'Coolant [°C]': m.get('coolant_c'),
                           'Distance [m]': m.get('distance_m'), 'Half angle [mrad]': m.get('half_angle_mrad')})
        else:
            e = self.grid['energies']
            values.update({'Energy [eV]': f'{e[0]:g}' if len(e)==1 else f'{min(e):g} – {max(e):g} ({len(e)})',
                           'Harmonic': ', '.join(str(int(v)) for v in np.unique(self.grid['harmonic']) if v>0),
                           'c': ', '.join(f'{v:g}' for v in self.grid['c_values'] if math.isfinite(v))})
        for key, value in cfg.items():
            if key in ('output_dir','rml_path','ray_executable','diode_dir'):
                continue
            if key == 'undulator_offset_ev' and 'custom' not in str(values['Gap']).lower():
                continue
            values['Input · '+key] = value
        return {key:str(v) for key,v in values.items() if v is not None and str(v)}


def read_run(path):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != '.npz':
        raise ValueError('Choose a saved Workbench NPZ result.')
    try:
        with np.load(path, allow_pickle=False) as archive:
            if 'document_json' in archive:
                bundle = load_result(path)
                m = bundle['metadata']
                if m.get('thermal_comparison') or m.get('transient_scan'):
                    raise ValueError('Use Thermal comparison for paired reference and deformed optics.')
                if len((m.get('experiment_point') or {}).get('metrics', {})) > 1:
                    raise ValueError('This file already compares tracers. Choose a single-tracer result.')
                for key in ('energies', 'c_values'):
                    array = bundle[key]
                    if array.ndim != 1 or not len(array) or (key == 'energies' and not np.isfinite(array).all()):
                        raise ValueError('Invalid saved scan axes.')
                reference = central_cone_profile(bundle)
                if reference is not None:
                    bundle['fields']['central_cone_flux'] = np.broadcast_to(reference,bundle['allowed_mask'].shape)
                return Run(path, 'Scan', m, bundle)
            m = json.loads(archive['metadata'].item())
            if m.get('result_type') == 'cooling_fem' and m.get('optics'):
                return Run(path, 'Cooling', m)
            if isinstance(m.get('budgets'), list) and m.get('maps'):
                return Run(path, 'Heatload', m)
            if 'window_flux' in m and 'density' in archive:
                return Run(path, 'Source', m)
    except (BadZipFile, KeyError, TypeError, IndexError, AttributeError, EOFError) as exc:
        raise ValueError(f'Cannot read the saved result in {path.name}.') from exc
    raise ValueError('Choose a single-tracer scan, detailed source, Heatload or Cooling result.')


def differences(a, b):
    left, right = a.settings(), b.settings()
    keys = list(dict.fromkeys([*left, *right]))
    return [(k, left.get(k, ''), right.get(k, '')) for k in keys if left.get(k) != right.get(k)]


def metrics(a, b):
    if a.kind != b.kind:
        raise ValueError(f'{a.kind} and {b.kind} use different quantities. Choose two results of the same kind.')
    if a.kind == 'Scan':
        if any(a.meta.get(k) != b.meta.get(k) for k in ('monochromator_type', 'scan_axis')):
            raise ValueError('The monochromator or scan axes differ. Choose matching scan types.')
        if bool(a.meta.get('on_bragg')) != bool(b.meta.get('on_bragg')):
            raise ValueError('Choose two scans using the same Bragg tracking mode.')
        if a.meta.get('footprint_element') != b.meta.get('footprint_element'):
            raise ValueError('These scans terminate at different types of observation plane.')
        common = {k: spec for k,spec in SCAN.items() if all(
            k in r.grid['fields'] and np.isfinite(r.grid['fields'][k]).any() for r in (a,b))}
        if any(a.meta.get(k) != b.meta.get(k) for k in ('source_band','source_flux_model')):
            common.pop('source_flux', None)
            common.pop('transmission_percent', None)
        if not common:
            raise ValueError('No common finite scan metrics in these files.')
        return common
    if a.kind == 'Source':
        if a.meta.get('reference_bandwidth') != b.meta.get('reference_bandwidth'):
            raise ValueError('Source bandwidths differ.')
        units = {'window_flux': ('Window flux', 'ph/s per band'), 'total_power_W': ('Total power', 'W'),
                 'harmonic_power_W': ('Harmonic power', 'W'), 'window_spectral_power_W': ('Window power', 'W per band')}
        if a.meta.get('coordinate_unit') == b.meta.get('coordinate_unit'):
            for axis in ('x', 'y'):
                units['fwhm_'+axis] = ('FWHM '+axis.upper(), a.meta.get('coordinate_unit',''))
        return units
    return HEAT if a.kind == 'Heatload' else FEM


def summary(a, b, specs):
    def val(run, key):
        if run.grid is None:
            v = run.meta.get(key)
            return number(v.get('width') if isinstance(v, dict) else v)
        if run.grid['allowed_mask'][0,0]:
            return number(run.grid['fields'][key][0,0])
    return [Pair(label, unit, val(a,k), val(b,k)) for k,(label,unit) in specs.items()]


def _element_data(run, metric):
    if run.kind == 'Scan':
        elements = (run.meta.get('beamline') or {}).get('components') or []
        for row in balance_rows(run.point):
            kind = elements[row.index].get('type') if row.index < len(elements) else None
            stage = row.stage
            if stage == 'recorded':
                if row.outgoing_ph_s is not None:
                    stage = 'outgoing'
                elif row.incoming_ph_s is not None:
                    stage = 'incoming'
                else:
                    continue
            if metric == 'recorded':
                # New surfaces record both directions. Compare the same observation as the legacy map.
                value = row.outgoing_ph_s if stage == 'outgoing' else row.incoming_ph_s
            else:
                value = getattr(row, metric)
            if metric.startswith('fwhm_'):
                stage += ' · X' if metric == 'fwhm_x_um' else ' · '+row.vertical_axis
            elif metric != 'recorded':
                stage = ''
            yield (row.index, row.element, kind), (value, stage)
    elif run.kind == 'Heatload':
        for item in run.meta['budgets']:
            yield (int(item['index']), item['name'], item.get('kind')), (number(item.get(metric)), '')
    elif run.kind == 'Cooling':
        for index, item in run.meta['optics'].items():
            el = item['element']
            yield (int(index), el['name'], el.get('kind')), (number(item.get(metric)), '')


def elements(a, b, metric, unit):
    left, right = (dict(_element_data(r,metric)) for r in (a,b))
    rows = []
    for key in sorted(left.keys() | right.keys(), key=lambda k:(k[0], k[1], str(k[2]))):
        x, sx = left.get(key, (None, ''))
        y, sy = right.get(key, (None, ''))
        label = f'{key[0]+1}  {key[1]}'
        if x is None and y is None:
            continue
        if x is not None and y is not None and sx != sy:
            rows.extend([Pair(label, unit, x, None, sx), Pair(label, unit, None, y, sy)])
        else:
            rows.append(Pair(label, unit, x, y, sx or sy))
    return rows


def slice_data(run, metric, c_index):
    grid = run.grid
    values = np.asarray(grid['fields'][metric][c_index], dtype=float)
    valid = grid['allowed_mask'][c_index].astype(bool) & np.isfinite(values)
    exact = grid['exact_mask'][c_index].astype(bool)
    return grid['energies'], np.where(valid, values, np.nan), grid['harmonic'], exact


def curve(a, b, metric, unit, ca, cb):
    """Align only at stored energies, retaining one-sided samples and grid provenance."""
    def samples(run, index):
        x,y,h,exact = slice_data(run,metric,index)
        out = {}
        for e,v,n,direct in zip(x,y,h,exact):
            k = round(float(e), 9)
            if k in out:
                raise ValueError('Repeated energy coordinates cannot be paired unambiguously.')
            out[k] = (number(v), int(n) if number(n) is not None else 0, bool(direct))
        return out
    left, right = samples(a,ca), samples(b,cb)
    rows = []
    for e in sorted(left.keys() | right.keys()):
        x,h1,d1 = left.get(e,(None,0,False))
        y,h2,d2 = right.get(e,(None,0,False))
        if x is None and y is None:
            continue
        def tag(value, h, exact):
            if value is None:
                return '—'
            return ('H'+str(h) if h else 'n/a') + ('' if exact else '*')
        rows.append(Pair(f'{e:.12g}', unit, x, y, tag(x,h1,d1)+' / '+tag(y,h2,d2)))
    return rows


def export_csv(path, a, b, title, rows):
    path = Path(path).resolve()
    if path.suffix.lower() != '.csv' or path in (a.path, b.path):
        raise ValueError('Choose a new CSV file for the comparison.')
    with path.open('w', encoding='utf-8-sig', newline='') as fp:
        out = csv.writer(fp)
        out.writerow(['A', str(a.path)])
        out.writerow(['B', str(b.path)])
        out.writerow(['View',title])
        sa, sb = a.settings(), b.settings()
        for setting in ('Energy [eV]', 'Harmonic', 'c', 'Gap', 'AU1 width [mm]', 'AU1 height [mm]', 'Optics'):
            out.writerow([setting, sa.get(setting,''), sb.get(setting,'')])
        out.writerow(['Quantity / energy / station','Unit','A','B','B - A','Relative [%]','Detail'])
        for row in rows:
            out.writerow([row.label,row.unit,row.a,row.b,row.delta,row.relative,row.note])
        out.writerow([])
        out.writerow(['Saved settings','A','B'])
        for key in dict.fromkeys([*sa, *sb]):
            out.writerow([key, sa.get(key,''), sb.get(key,'')])


def sankey_pairs(a, b):
    """Compare only saved photon flows with compatible source units and stations."""
    from .photon_flow import compare_stations
    if not all(r.kind == 'Scan' and r.single and r.point.get('element_footprints') for r in (a, b)):
        raise ValueError('Choose two saved Trace point results with per-element footprints.')
    metrics(a, b)
    for key in ('source_band', 'source_flux_model'):
        if a.meta.get(key) != b.meta.get(key):
            raise ValueError('Different source bandwidths or flux definitions. Choose comparable traces.')
    left, right = balance_rows(a.point), balance_rows(b.point)
    pairs = compare_stations(left, right)
    components = [(r.meta.get('beamline') or {}).get('components') or [] for r in (a, b)]
    for i, (x, y) in enumerate(zip(*components)):
        if i >= len(pairs):
            break
        if x.get('type') and y.get('type') and x['type'] != y['type']:
            raise ValueError(f'Different element types at {left[i].element}. Check the beamline order.')
    return pairs
