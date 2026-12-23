"""Spectral-only extensions to a fixed 0.1% photon-flux trace."""
import math

import numpy as np

from .widths import MIN_WIDTH_EFFECTIVE_SAMPLES, _point_effective_samples, _point_width


def point_energies(u, energy, wing):
    """Return photon energies and inverse proposal density in eV.

    wing=0 samples the central band. Each successive pair of disjoint
    sidebands has as much combined bandwidth as the whole preceding window.
    """
    if not wing:
        return energy * (1. + .001 * (u - .5)), .001 * energy
    width = .001 * wing
    offset = np.where(u < .5, u - 1., u)
    return energy * (1. + width * offset), width * energy


def _resolution(parts, energy, fraction):
    spectrum = parts[0] if len(parts) == 1 else np.concatenate(parts)
    width = _point_width(spectrum[:, 0], spectrum[:, 1],
                         window=(energy * (1. - fraction/2), energy * (1. + fraction/2)))
    return energy / width if width > 0 else math.nan


def extend(hits, energy, batches, trace, bounds, cancel, *, expired=lambda: False):
    """Reconstruct only the spectrum. Keep each band's integral and each
    pass's independent sampling for the previous-vs-last stability check.
    """
    total = sum(size for size, _ in batches)
    parts = []
    start = 0
    for size, length in batches:
        # The central hits already include the relative weight size / total.
        parts.append([hits[start:start+length, 2:4]])
        start += length
    fraction = .001
    power = _resolution([p[0] for p in parts], energy, fraction)
    extra = 0
    change = math.inf
    if not math.isfinite(power) and _point_effective_samples(hits[:, 3]) >= MIN_WIDTH_EFFECTIVE_SAMPLES:
        for wing in (1, 2, 4):
            if expired() or energy*(1.-wing*.001) < bounds[0] or energy*(1.+wing*.001) > bounds[1]:
                break
            cancel()
            for index, (size, _) in enumerate(batches):
                count = min(size, 262144)
                block = trace(wing, index, count)
                extra += count
                spectrum = block[:, 2:4].copy()
                spectrum[:, 1] *= size / total
                parts[index].append(spectrum)
            fraction = .002 * wing
            power = _resolution([s for p in parts for s in p], energy, fraction)
            if math.isfinite(power):
                break
    if extra and len(parts) > 1 and math.isfinite(power):
        before = _resolution([s for p in parts[:-1] for s in p], energy, fraction)
        after = _resolution(parts[-1], energy, fraction)
        if math.isfinite(before) and math.isfinite(after):
            change = abs(before - after) / max(before, after)
    return power, fraction, extra, change
