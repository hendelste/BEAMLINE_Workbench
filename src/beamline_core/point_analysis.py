"""Analysis of exact Workbench traces. No interpolation or implicit re-tracing."""
from dataclasses import dataclass
import csv
from html import escape
import math
from pathlib import Path

METRICS = {
    'energy_eV': 'Energy [eV]', 'cff': 'c', 'harmonic': 'Undulator H',
    'source_flux': 'Source [ph/s]', 'transmission_percent': 'Transmission [%]',
    'beamline_flux': 'Experiment [ph/s]', 'resolving_power': 'E/ΔE',
    'spot_hor_um': 'FWHM X [µm]', 'spot_ver_um': 'FWHM Y [µm]',
    'resolution_window_pct': 'E/ΔE window [%]', 'resolution_extra_rays': 'Extra rays for E/ΔE',
    'actual_number_rays': 'Flux samples', 'effective_sample_size': 'Effective samples',
    'error_pct': 'Flux error estimate [%]', 'flux_error': 'Flux error [ph/s]',
    'adaptive_passes': 'Passes', 'x_se_um': 'X standard error [µm]',
    'y_se_um': 'Y standard error [µm]', 'rp_se': 'E/ΔE standard error',
    'other_harmonics_pct': 'Other source harmonics [%]',
}
GOALS = {'Maximum flux': 'beamline_flux', 'Maximum E/ΔE': 'resolving_power',
         'Minimum X': 'spot_hor_um', 'Minimum Y': 'spot_ver_um'}
FILTERS = {'Min E [eV]': 'energy_eV', 'Max E [eV]': 'energy_eV', 'Min E/ΔE': 'resolving_power',
           'Max X [µm]': 'spot_hor_um', 'Max Y [µm]': 'spot_ver_um', 'Max error [%]': 'error_pct'}


def finite(value):
    return value is not None and math.isfinite(value)


def fmt(value):
    if not finite(value):
        return '—'
    return f'{value:,.0f}' if abs(value) < 1e9 and value == int(value) else f'{value:.6g}'


def points(bundle):
    meta = bundle['metadata']
    for data in bundle.get('exact_values') or ():
        if not finite(data.get('energy_eV')):
            continue
        row = dict(data)
        if meta.get('scan_axis') == 'energy' or meta.get('monochromator_type') in ('DCM', 'Fixed optics'):
            row['cff'] = None
        if not row.get('harmonic') or row['harmonic'] < 0:
            row['harmonic'] = None
        rel, flux = row.get('flux_relative_error'), row.get('beamline_flux')
        if finite(rel) and rel >= 0 and finite(flux) and flux > 0:
            row.update(error_pct=100*rel, flux_error=flux*rel)
        yield row


def rank(rows, goal, limits):
    """Return original row indices in best-first order, with stable ties."""
    key = GOALS[goal]
    if any(not finite(v) or v < 0 for v in limits.values()):
        raise ValueError('Bounds must be finite and non-negative.')
    if limits.get('Min E [eV]', 0) > limits.get('Max E [eV]', math.inf):
        raise ValueError('Minimum energy exceeds maximum energy.')

    def eligible(row):
        for label, bound in limits.items():
            value = row.get(FILTERS[label])
            if not finite(value) or (value < bound if label.startswith('Min') else value > bound):
                return False
        return all(finite(row.get(k)) and row[k] > 0 for k in ('beamline_flux', key))

    return sorted((i for i, row in enumerate(rows) if eligible(row)),
                  key=lambda i: rows[i][key], reverse=goal.startswith('Maximum'))


def history(row):
    last = None
    for index, step in enumerate(row.get('adaptive_trace_history') or (), 1):
        flux = step.get('beamline_flux')
        error = step.get('flux_relative_error')
        delta = 100*(flux-last)/last if finite(last) and last > 0 and finite(flux) else None
        yield (step.get('pass_number', index), step.get('number_rays'), flux,
               step.get('spot_hor_um'), step.get('spot_ver_um'), step.get('resolving_power'),
               error*100 if finite(error) else None, delta)
        last = flux


def differences(a, b):
    for key, label in METRICS.items():
        x, y = a.get(key), b.get(key)
        change = y-x if finite(x) and finite(y) and key != 'harmonic' else None
        pct = 100*change/x if change is not None and x else None
        yield label, fmt(x), fmt(y), fmt(change), fmt(pct)


def identity(meta):
    doc = meta['beamline']
    return ' · '.join(str(v) for v in (Path(doc['summary']['path']).name,
        meta.get('monochromator_type'), meta.get('engine'), meta.get('optics_mode'),
        meta.get('mode'), meta.get('optical_data_label')) if v)


def context(meta):
    config = meta.get('config') or {}
    from .workbench_engine import _front_aperture
    effective = (meta.get('effective_controls') or {}).get('effective') or {}
    opening = effective.get('front_aperture') or _front_aperture(meta['beamline']) or {}
    parts = [str(meta.get(k) or '') for k in ('source_flux_model', 'source_band')]
    if opening:
        parts.append(f"AU1 {fmt(opening.get('width_mm'))} × {fmt(opening.get('height_mm'))} mm")
    for key, label in [('exit_slit_height_mm', 'Exit slit [mm]'),
                       ('grating_line_density_l_mm', 'Grating [lines/mm]')]:
        if effective.get(key) is not None:
            parts.append(f'{label} {fmt(effective[key])}')
    if config.get('undulator_sync') and meta.get('beamline', {}).get('source', {}).get('type') != 'Dipole':
        parts.append(str(config['undulator_sync']))
        if config.get('undulator_offset_ev'):
            parts.append(f"Offset {config['undulator_offset_ev']} eV")
    if config.get('adaptive_rays'):
        parts.append(f"Target {config.get('adaptive_target_error_pct')}% ({config.get('adaptive_quality_scope')})")
        if config.get('adaptive_quality_scope') == 'performance':
            parts.append(f"Metric tolerance {config.get('adaptive_metric_tolerance_pct')}%")
        parts.append(f"Budget {config.get('adaptive_min_rays')}–{config.get('adaptive_max_rays')} samples")
    else:
        parts.append('Fixed sampling')
    return ' · '.join(filter(None, parts))


def caution(left, right):
    if not right:
        return ''
    notes = []
    if left['beamline'].get('rml_sha256') != right['beamline'].get('rml_sha256'):
        notes.append('Different RMLs')
    if context(left) != context(right) or identity(left) != identity(right):
        notes.append('Settings differ')
    if any(left.get(k) != right.get(k) for k in ('source_flux_model', 'source_band')):
        notes.append('Check flux normalization')
    return ' · '.join(notes)


COLUMNS = ('Quantity', 'A', 'B', 'B − A', 'Δ [%]')
PASSES = ('Pass', 'Samples', 'Flux [ph/s]', 'X [µm]', 'Y [µm]', 'E/ΔE', 'Error [%]', 'Δ flux [%]')
NOTE = ('Flux errors are sampling estimates, not systematic uncertainties. '
        'Successive passes may share rays. A small change alone does not establish convergence. '
        'The flux target does not certify FWHM or E/ΔE. A dash means unavailable or not applicable.')


def stability(row):
    """Separate the independent batch check from the cumulative trend."""
    changes = row.get('metric_relative_change') or {}
    fields = [('spot_hor_um', 'X'), ('spot_ver_um', 'Y'), ('resolving_power', 'E/ΔE')]
    return ' · '.join(f'{label} {100*changes[key]:.2f}%' if finite(changes[key])
                      else f'{label} unavailable' for key, label in fields if key in changes)


def describe(row):
    return ' · '.join(filter(None, (row.get('statistics_basis'), row.get('statistics_status'),
        'Target met' if row.get('quality_target_met') else
        'Target not met' if row.get('quality_target_met') is not None else '')))


def export(path, a, b=None, selection='Manual selection'):
    """Self-contained print report or a numeric comparison table."""
    meta, row = a
    other, ref = b or ({}, {})
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('Quantity', 'A', 'B', 'B minus A', 'Relative change (%)'))
            for key, label in METRICS.items():
                x, y = row.get(key), ref.get(key)
                x, y = (v if finite(v) else None for v in (x, y))
                delta = y-x if x is not None and y is not None and key != 'harmonic' else None
                writer.writerow((label, x, y, delta, 100*delta/x if delta is not None and x else None))
        return
    from ._version import APP_VERSION

    def table(headers, data):
        return ('<table><thead><tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers)
                + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{escape(v)}</td>' for v in line)
                    + '</tr>' for line in data) + '</tbody></table>')

    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Beamline · Working point</title><style>
body{max-width:950px;margin:2em auto;padding:0 1em;color:#142c49;font:15px/1.45 system-ui}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #ccd9ed;padding:4px}
td:first-child,th:first-child{text-align:left}th,h2{color:#174ea8}
section,table{break-inside:avoid}small{overflow-wrap:anywhere}
@media print{body{font-size:10pt;margin:0}}</style><body>''',
             f'<h1>Beamline Workbench {escape(APP_VERSION)} · Working point</h1>',
             '<p>'+escape(selection)+'</p>', '<strong>'+escape(caution(meta,other))+'</strong>']
    for name, info, point in [('A',meta,row), ('B',other,ref)]:
        if not point:
            continue
        parts += ['<section><h2>'+escape(name+' · '+identity(info))+'</h2>',
                  '<small>RML SHA-256 '+escape(info['beamline'].get('rml_sha256') or 'unknown')+
                  '<br>'+escape(context(info))+'</small><p>'+escape(describe(point))+'</p>']
        if point.get('profiles'):
            parts.append('<h3>Projected profiles · shortest photon intervals [µm]</h3>')
            parts.append(table(['Axis','Shape estimate','50%','80%','90%','95%'], (
                [key.upper(),p['shape'],*[fmt(hi-lo) for lo,hi in
                    (p['intervals'][str(i)] for i in (50,80,90,95))]]
                for key,p in point['profiles'].items() if p)))
            parts.append('<p>Width and resolving power errors use four scramble groups. '
                         'These estimates exclude alignment, calibration and model errors.</p>')
        if point.get('stokes'):
            parts.append('<h3>Flux and normalized Stokes parameters · projected horizontal basis</h3>')
            parts.append(table(['Stage','Flux [ph/s]','Q/S0','U/S0','V/S0'], (
                [stage,*[fmt(s[k]) for k in ('S0','Q','U','V')]]
                for stage,s in sorted(point['stokes'].items(),key=lambda item:int(item[0].split()[0])))))
        steps = list(history(point))
        if steps:
            parts.append('<h3>Convergence · FWHM in µm · flux change from previous pass</h3>')
            parts.append(table(PASSES, ([fmt(x) for x in line] for line in steps)))
        if stability(point):
            parts.append('<p>Metric changes between batches, relative to the larger magnitude · '
                         +escape(stability(point))+'</p>')
        if len(steps)<2:
            parts.append('<p>Insufficient passes for a convergence trend.</p>')
        if point.get('quality_target_met') is not None and not point['quality_target_met']:
            parts.append('<p><strong>Sampling target missed. Review the budget before interpreting small differences.</strong></p>')
        parts.append('</section>')
    n = 5 if b else 2
    parts += [table(COLUMNS[:n], (r[:n] for r in differences(row,ref))),
              '<p>'+escape(NOTE)+'</p></body></html>']
    path.write_text(''.join(parts), encoding='utf-8')


def width_warning(bundle, point, element=None, stream=None):
    """Only attach experiment statistics to the matching output footprint."""
    if element is not None and str(element) != str(point.get('experiment_element')):
        return ''
    if stream and stream != 'Outgoing':
        return ''
    config = bundle['metadata'].get('config') or {}
    tolerance = config.get('adaptive_metric_tolerance_pct', 5.)
    for row in bundle.get('exact_values') or ():
        if not math.isclose(row['energy_eV'], point['energy'], rel_tol=1e-10):
            continue
        if point.get('cff') and not math.isclose(row.get('cff') or 0, point['cff'], rel_tol=1e-9):
            continue
        if point.get('harmonic') and point['harmonic'] != row.get('harmonic'):
            continue
        reasons = []
        changes = row.get('metric_relative_change') or {}
        for label, key in [('X', 'spot_hor_um'), ('Y', 'spot_ver_um')]:
            if not finite(row.get(key)) or row[key] <= 0:
                reasons.append(label+' unavailable')
            elif key in changes:
                diff = changes[key]
                if not finite(diff):
                    reasons.append(label+' unverified')
                elif 100*diff > tolerance:
                    reasons.append(f'{label} unstable ({diff:.1%})')
        if reasons:
            return 'FWHM · '+', '.join(reasons)
        if not changes:
            return 'FWHM · stability not checked'
        break
    return ''
