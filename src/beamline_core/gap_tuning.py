"""Operating points for synchronizing an ideal undulator to a monochromator."""

import math
from functools import lru_cache

import numpy as np

from .source_physics import (
    _SR_C, _SR_E, _SR_HBAR, _SR_HC, _SR_PREF, _sr_lw_direct, _sr_orbit, _sr_tune,
)


ON_AXIS = 'On-axis resonance'
SLIT_FLUX = 'Maximum exit flux'
BRILLIANCE = 'Maximum spectral brilliance'
PEAK = 'Harmonic peak'
BLUE_50 = 'Blue flank · 50%'
CUSTOM = 'Custom'
PRESETS = (PEAK, ON_AXIS, BLUE_50, CUSTOM)
LEGACY_PRESETS = (SLIT_FLUX, BRILLIANCE)
REMOVED_BLUE_80 = 'Blue flank · 80%'
OFFSET_LIMIT_EV = 20.


def custom_offset(value):
    if isinstance(value, str):
        value = value.strip().replace(',', '.')
    offset = float(value)
    if not math.isfinite(offset) or abs(offset) > OFFSET_LIMIT_EV:
        raise ValueError(f'Custom detuning must be between −{OFFSET_LIMIT_EV:g} and +{OFFSET_LIMIT_EV:g} eV.')
    return offset


@lru_cache(maxsize=24)
def _angular_normal_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.array([-7., -4., -2., -1., 0., 1., 2., 4., 7.])
    half = np.diff(edges) / 2.
    angular = ((edges[1:] + edges[:-1])[:, None] / 2. + half[:, None] * nodes).ravel()
    density = np.exp(-angular**2 / 2.) / math.sqrt(2. * math.pi)
    return angular, (half[:, None] * weights).ravel() * density


def _harmonic_spectrum(tuned, cancel):
    """Spectral angular intensity on the beam axis, for one harmonic at fixed K.

    The single-period field is evaluated at the angle-dependent resonance.
    Its finite-period interference line is averaged in intensity over the
    electron angular divergence and energy spread. Neighbouring harmonics
    make no contribution to this reference spectrum.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import fftconvolve

    harmonic = tuned['harmonic']
    periods = tuned['periods']
    resonance = tuned['energy_ev']
    period_time = tuned['period_m'] / _SR_C
    covariances = np.asarray(tuned['betatron_covariances'])
    spread = tuned['energy_spread']
    dispersion = np.asarray(tuned['dispersion'])[:, 1]
    angle_cov = np.diag(covariances[:, 1, 1]) + spread**2 * np.outer(dispersion, dispersion)
    variances, rotation = np.linalg.eigh(angle_cov)
    sigma = np.sqrt(np.maximum(variances, 0.))
    line_scale = harmonic * periods
    cone = math.sqrt((1. + tuned['k']**2 / 2.) / line_scale) / tuned['gamma']
    rules = [_angular_normal_rule(max(5, min(28, math.ceil(8. * value / cone))))
             if value else (np.zeros(1), np.ones(1)) for value in sigma]
    weights = (rules[0][1][:, None] * rules[1][1][None, :]).ravel()
    u, v = np.meshgrid(rules[0][0], rules[1][0], indexing='ij')
    x, y = rotation @ (sigma[:, None] * np.array([u.ravel(), v.ravel()]))
    orbit = _sr_orbit(tuned, order=max(48, 8 * (harmonic + 2)), periods=1)
    squared = x * x + y * y
    norm = np.sqrt(1. + squared)
    delay = orbit['period_slip'] + period_time * squared / (norm * (norm + 1.))
    angular_centres = harmonic * (2. * math.pi * _SR_HBAR / _SR_E) / delay
    intensity, _ = _sr_lw_direct(orbit, x, y, angular_centres, cancel=cancel)
    strengths = weights * intensity
    # Condition the electron energy on the emission direction. The remaining
    # energy spread is the same at every angle and broadens all lines in log E.
    projected = (rotation.T @ dispersion) * spread
    correlation = np.divide(projected, sigma, out=np.zeros_like(sigma), where=sigma > 0.)
    delta = spread * (correlation[0] * u.ravel() + correlation[1] * v.ravel())
    conditional_spread = spread * math.sqrt(max(0., 1. - float(correlation @ correlation)))
    lines = angular_centres * (1. + delta)**2
    if strengths.sum() <= 0.:
        # K = 0 is a reachable mechanical limit with vanishing radiation.
        # Use the limiting line position to decide whether K has saturated.
        lines, strengths = np.array([resonance]), np.ones(1)
    # In log energy an off-axis resonance is a translation of the same
    # line. Deposit the angular weights and convolve the common line exactly
    # on this grid, including its asymmetric finite-period wings.
    location = line_scale * np.log(lines / resonance)
    strongest = strengths >= strengths.max() * 1.e-12
    location, strengths = location[strongest], strengths[strongest]
    width = resonance / line_scale
    margin_ev = max(OFFSET_LIMIT_EV * 1.15, 5. * width, 8. * spread * resonance)
    padding = max(margin_ev / width, 8.)
    lower, upper = min(location.min(), 0.) - padding, max(location.max(), 0.) + padding
    count = min(160001, max(1025, math.ceil((upper - lower) / .025) + 1))
    grid = np.linspace(lower, upper, count)
    step = grid[1] - grid[0]
    index = (location - lower) / step
    left = index.astype(int)
    fraction = index - left
    angular_mass = (np.bincount(left, strengths * (1. - fraction), count)
                    + np.bincount(left + 1, strengths * fraction, count))
    radius = min(count - 1, math.ceil(-line_scale * math.log1p(-.5 / harmonic) / step))
    turns = harmonic * np.expm1(np.arange(-radius, radius + 1) * (step / line_scale))
    kernel = np.where(np.abs(turns) <= .5, (np.sinc(periods * turns) / np.sinc(turns))**2, 0.)
    profile = np.maximum(0., fftconvolve(angular_mass, kernel, mode='same'))
    if conditional_spread > 0.:
        profile = gaussian_filter1d(profile, 2. * conditional_spread * line_scale / step, mode='constant')
    energy = resonance * np.exp(grid / line_scale)
    return energy, profile


def harmonic_landmarks(energy, profile):
    """Find the peak and the first half-maximum crossing on its blue flank."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq

    curve = PchipInterpolator(energy, profile)
    i = int(np.argmax(profile))
    if i == 0 or i == len(energy) - 1 or profile[i] <= 0.:
        raise ValueError('The selected harmonic has no resolved spectral maximum.')
    # PCHIP is shape-preserving and puts the maximum exactly at the highest
    # grid point. A local quadratic refines the peak between grid points.
    x = energy[i-1:i+2] - energy[i]
    a, b, _ = np.polyfit(x, profile[i-1:i+2], 2)
    peak = float(energy[i] + np.clip(-b / (2. * a), x[0], x[-1])) if a < 0. else float(energy[i])
    peak_value = float(profile[i])
    half = .5 * peak_value
    below = np.flatnonzero(profile[i+1:] <= half)
    if not len(below):
        raise ValueError('The blue flank of the selected harmonic could not be resolved.')
    j = i + 1 + below[0]
    crossing = brentq(lambda value: curve(value) - half, energy[j-1], energy[j])
    return {PEAK: (peak, 1.), BLUE_50: (float(crossing), .5)}, peak_value


def harmonic_operating_point(source, mono_ev, harmonic, mode, offset, cancel, *, plot=False,
                             resonance_ev=None):
    """Tune K so the requested position on the harmonic lies at mono_ev."""
    from scipy.optimize import brentq

    zero_field = harmonic * source['zero_field_fundamental_ev']
    lowest = zero_field / (1. + source['kmax']**2 / 2.) if source['kmax'] is not None else mono_ev * .1
    offset = custom_offset(offset) if mode == CUSTOM else 0.
    evaluated = {}

    def evaluate(resonance):
        if resonance not in evaluated:
            tuned = _sr_tune(source, resonance, harmonic)
            energy, profile = _harmonic_spectrum(tuned, cancel)
            marks, peak_value = harmonic_landmarks(energy, profile)
            reference = marks[PEAK][0]
            marks[ON_AXIS] = (resonance, float(np.interp(resonance, energy, profile) / peak_value))
            custom_energy = reference + offset
            marks[CUSTOM] = (custom_energy, float(np.interp(custom_energy, energy, profile,
                                                           left=0., right=0.) / peak_value))
            selected = marks[mode][0] if mode in PRESETS else mono_ev
            evaluated[resonance] = (selected, tuned['k'], energy, profile / peak_value, marks)
        return evaluated[resonance]

    resonance = float(np.clip(mono_ev if resonance_ev is None else resonance_ev, lowest, zero_field))
    if mode in PRESETS and mode != ON_AXIS:
        for _ in range(6):
            residual = mono_ev - evaluate(resonance)[0]
            if abs(residual) < 1.e-4:
                break
            next_energy = float(np.clip(resonance + residual, lowest, zero_field))
            if next_energy == resonance:
                break
            resonance = next_energy
        if abs(mono_ev - evaluate(resonance)[0]) > 1.e-3:
            low_value, high_value = evaluate(lowest)[0], evaluate(zero_field)[0]
            if low_value <= mono_ev <= high_value:
                resonance = brentq(lambda value: evaluate(value)[0] - mono_ev, lowest, zero_field, xtol=1.e-5)
            else:
                resonance = lowest if abs(low_value - mono_ev) <= abs(high_value - mono_ev) else zero_field
    selected, k, energy, profile, marks = evaluate(resonance)
    result = dict(k=k, resonance_ev=resonance, peak_ev=marks[PEAK][0],
                  offset_ev=mono_ev - marks[PEAK][0], limited=abs(selected - mono_ev) > 1.e-3)
    if plot:
        if mode not in PRESETS:
            marks[mode] = (mono_ev, float(np.interp(mono_ev, energy, profile, left=0., right=0.)))
        visible = (energy >= min(mono_ev, marks[PEAK][0]) - OFFSET_LIMIT_EV * 1.1) & (
            energy <= max(mono_ev, marks[BLUE_50][0]) + OFFSET_LIMIT_EV * 1.1)
        stride = max(1, np.count_nonzero(visible) // 1800)
        result.update(mono_ev=mono_ev, harmonic=harmonic, selected=mode, markers=marks,
                      energy_ev=energy[visible][::stride].tolist(), relative_intensity=profile[visible][::stride].tolist())
    return result


def spectral_brilliance(tuned, mono_ev, cancel):
    """Peak central phase-space density with a Gaussian photon source size.

    The angular spectrum is the finite-period LW field, convolved in
    intensity with the electron angles and energy spread. The diffraction
    contribution to the source area uses the Gaussian waist approximation.
    """
    nodes, weights = np.polynomial.hermite.hermgauss(9)
    normal, weight = np.sqrt(2.) * nodes, weights / math.sqrt(math.pi)
    electron = np.asarray(tuned['betatron_covariances'])
    dispersion = np.asarray(tuned['dispersion'])
    position_var = electron[:, 0, 0]
    # Condition the angular distribution on position at the centre of the
    # source including a Gaussian single-electron photon source size.
    photon_var = 2. * _SR_HC / mono_ev * tuned['length_m'] / (4. * math.pi)**2
    variance = position_var + photon_var
    correlation = electron[:, 0, 1] / variance
    angle_rms = np.sqrt(np.maximum(0., electron[:, 1, 1] - correlation * electron[:, 0, 1]))
    x, y = np.meshgrid(normal * angle_rms[0], normal * angle_rms[1])
    angular_weights = weight[:, None] * weight
    energies = zip(normal * tuned['energy_spread'], weight) if tuned['energy_spread'] else [(0., 1.)]
    result = 0.
    for delta, probability in energies:
        angle_offset = delta * (dispersion[:, 1] - dispersion[:, 0] * correlation)
        tx, ty = x + angle_offset[0], y + angle_offset[1]
        orbit = _sr_orbit(tuned, gamma=tuned['gamma'] * (1. + delta),
                          order=max(40, 4 * tuned['harmonic'] + 12), periods=1)
        intensity, _ = _sr_lw_direct(orbit, tx, ty, mono_ev, cancel=cancel)
        radius_squared = tx**2 + ty**2
        norm = np.sqrt(1. + radius_squared)
        delay = orbit['period_slip'] + radius_squared * tuned['period_m'] / (norm * (norm + 1.) * _SR_C)
        turns = mono_ev * _SR_E / _SR_HBAR * delay / (2. * math.pi)
        remainder = turns - np.rint(turns)
        interference = (tuned['periods'] * np.sinc(tuned['periods'] * remainder) / np.sinc(remainder))**2
        spatial_factor = math.exp(-.5 * float(np.sum((delta * dispersion[:, 0])**2 / variance)))
        result += probability * spatial_factor * float(np.sum(angular_weights * intensity * interference))
    current = tuned['current_A'] if tuned['current_A'] is not None else 1.
    area = 2. * math.pi * math.sqrt(float(np.prod(variance)))
    return result * _SR_PREF * (current / _SR_E) * .001 / _SR_HBAR * 1.e-12 / area


def tune_operating_points(source, mono_ev, harmonic, objectives, *, intervals=12, cancel):
    """Bracket the principal harmonic and refine each requested objective."""
    nominal = _sr_tune(source, mono_ev, harmonic)
    zero_field = harmonic * source['zero_field_fundamental_ev']
    lowest = zero_field / (1. + source['kmax']**2 / 2.) if source['kmax'] is not None else 0.
    width = mono_ev / (harmonic * source['periods'])
    lo = max(lowest, mono_ev - 1.5 * width)
    hi = min(zero_field, mono_ev + 1.5 * width)
    rows = {}

    def evaluate(resonance):
        if resonance not in rows:
            cancel()
            tuned = _sr_tune(source, resonance, harmonic)
            rows[resonance] = {'resonance_ev': resonance, 'k': tuned['k'],
                               **{mode: float(score(tuned)) for mode, score in objectives.items()}}
        return rows[resonance]

    grid = sorted(set(np.linspace(lo, hi, intervals + 1)) | {mono_ev})
    for value in grid:
        evaluate(value)
    for mode in objectives:
        i = max(range(len(grid)), key=lambda j: (rows[grid[j]][mode], -abs(grid[j] - mono_ev)))
        if 0 < i < len(grid) - 1:
            middle = grid[i]
            x = np.asarray(grid[i-1:i+2]) - middle
            y = [rows[value][mode] for value in grid[i-1:i+2]]
            a, b, _ = np.polyfit(x, y, 2)
            if a < 0.:
                evaluate(middle + float(np.clip(-b / (2. * a), x[0], x[-1])))
    best = {mode: max(rows.values(), key=lambda row: (row[mode], -abs(row['resonance_ev'] - mono_ev)))
            for mode in objectives}
    best[ON_AXIS] = rows[mono_ev]
    return dict(mono_ev=mono_ev, harmonic=nominal['harmonic'], presets=best,
                samples=[rows[key] for key in sorted(rows)])
