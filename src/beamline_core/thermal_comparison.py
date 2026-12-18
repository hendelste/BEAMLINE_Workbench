"""Operating-point input and plots for steady Heatload comparisons."""

from beamline_core import theme as paint
import math
import re
from collections import Counter

import numpy as np


MAX_COMPARISON_ENERGIES = 10
MIN_WIDTH_EFFECTIVE_SAMPLES = 80
COMPARISON_OVERVIEW = 'Energy comparison'
COMPARISON_METRICS = {
    'Photon flux at sample': ('beamline_flux', 'Photon flux [ph/s]'),
    'Transmission': ('transmission_percent', 'Transmission [%]'),
    'Resolving power': ('resolving_power', 'Resolving power E/ΔE'),
    'Energy offset': ('energy_centroid_eV', 'Energy offset [meV]'),
    'Spot center X': ('centroid_x_um', 'Spot center X [µm]'),
    'Spot center Y': ('centroid_y_um', 'Spot center Y [µm]'),
    'Spot width X': ('spot_hor_um', 'Spot width X [µm]'),
    'Spot width Y': ('spot_ver_um', 'Spot width Y [µm]'),
}
COMPARISON_VIEWS = (COMPARISON_OVERVIEW, *COMPARISON_METRICS)
_ENERGY_METRICS = {'energy_centroid_eV', 'resolving_power'}
_WIDTH_METRICS = {'resolving_power', 'spot_hor_um', 'spot_ver_um'}
_SAMPLE_METRICS = _ENERGY_METRICS | _WIDTH_METRICS | {'centroid_x_um', 'centroid_y_um'}


def comparison_energies(values):
    if isinstance(values, str):
        values = re.split(r'[,;]', values)
    try:
        energies = sorted({float(value) for value in values})
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Enter energies separated by commas or semicolons. Use a decimal point.') from error
    if not energies or any(not math.isfinite(energy) or energy <= 0 for energy in energies):
        raise ValueError('Each photon energy must be positive and finite.')
    if len(energies) > MAX_COMPARISON_ENERGIES:
        raise ValueError(f'Choose up to {MAX_COMPARISON_ENERGIES} distinct photon energies.')
    return energies


def annotate_comparison_samples(ax, key, trace_metrics):
    """Explain gaps from completed traces, including results saved without weighted counts."""
    if key not in _SAMPLE_METRICS:
        return
    missing = Counter()
    available = False
    spectral = key in _ENERGY_METRICS
    for metrics in trace_metrics:
        if key not in metrics:
            continue
        value = metrics[key]
        if value is not None and math.isfinite(value):
            available = True
            continue
        prefix = 'passband' if spectral else 'focus'
        hits = metrics.get(prefix + '_hits')
        effective = metrics.get(prefix + '_effective_samples')
        if metrics.get('focus_hits') == 0 or metrics.get('beamline_flux') == 0:
            missing['No rays reached the sample'] += 1
        elif spectral and hits == 0:
            missing['No samples in ±2% energy band'] += 1
        elif key in _WIDTH_METRICS:
            count = hits if effective is None else effective
            reason = (f'Too few effective samples (<{MIN_WIDTH_EFFECTIVE_SAMPLES})'
                      if count is not None and count < MIN_WIDTH_EFFECTIVE_SAMPLES else
                      'Peak width unresolved')
            missing[reason] += 1
    if not missing:
        return
    lines = [f'{count} missing · {reason}' if available or len(missing)>1 else reason
             for reason,count in missing.items()]
    lines.append('Try higher Sampling.')
    if any(reason.startswith('No ') for reason in missing):
        lines.append('Check transmission if it persists.')
    position = (.025,.97) if available else (.5,.5)
    ax.text(*position, '\n'.join(lines), transform=ax.transAxes,
            ha='left' if available else 'center', va='top' if available else 'center',
            color=paint.AMBER, fontsize=7.5, zorder=6,
            bbox=dict(boxstyle='round,pad=.32', facecolor=paint.SELECTED, edgecolor='#dfbd8d', alpha=.96))


def comparison_figure(points, view, *, figure, openings='', extent=None):
    figure.clear()
    figure.set_facecolor(paint.PANEL)
    figure.set_layout_engine('constrained')
    overview = view == COMPARISON_OVERVIEW
    if overview:
        axes = figure.subplots(2, 2, sharex=True).ravel()
        metrics = tuple(COMPARISON_METRICS.values())[:len(axes)]
    else:
        axes = (figure.add_subplot(111),)
        metrics = (COMPARISON_METRICS[view],)
    figure.suptitle('\n'.join(filter(None,(view,openings))), fontweight='bold', color=paint.INK)
    energies = np.asarray([point['energy'] for point in points])
    harmonics = [point.get('harmonic') or 0 for point in points]
    for ax, (key, label) in zip(axes, metrics):
        ax.set_ylabel(label)
        ax.grid(alpha=.22)
        ax.margins(x=.07)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel('Photon energy [eV]')
        for trace, color, marker, size, face in (
                ('Without Heatload', paint.MUTED, 'o', 8, 'none'),
                ('With Heatload', paint.CYAN, 'D', 4.5, paint.CYAN)):
            values = np.asarray([point['metrics'][trace].get(key, np.nan) for point in points], dtype=float)
            if key == 'energy_centroid_eV':
                values = 1000. * (values - energies)
            line, = ax.plot(energies, values, linestyle='none', marker=marker, markersize=size,
                            color=color, markerfacecolor=face, label=trace)
            line._workbench_csv_harmonic = harmonics
        annotate_comparison_samples(ax, key, (metrics for point in points for metrics in point['metrics'].values()))
    axes[0].legend(frameon=False, loc='best', fontsize='small')
    if extent is not None:
        padding = .03 * (extent[1] - extent[0])
        axes[0].set_xlim(extent[0] - padding,extent[1] + padding)
    return figure
