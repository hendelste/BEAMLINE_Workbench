"""Shared photon-weighted, connected-peak histogram widths."""
import math
import numpy as np

from .thermal_comparison import MIN_WIDTH_EFFECTIVE_SAMPLES


_WINDOW = np.ones(9)


def _point_effective_samples(weights):
    squares = weights @ weights
    return float(weights.sum()**2 / squares) if squares > 0 else 0.


def _point_width(values, weights, *, pad_empty_edges=False, effective=None, window=None):
    """FWHM of the connected principal peak on a smoothed weighted histogram.

    Fine bins limit bin-phase noise. The kernel shrinks with the
    effective sample size. Only a complete spatial footprint may use empty
    exterior bins, never an energy window with potentially truncated tails.
    """
    if effective is None:
        effective = _point_effective_samples(weights)
    if not math.isfinite(effective) or effective < MIN_WIDTH_EFFECTIVE_SAMPLES:
        return math.nan
    lo, hi = float(values.min()), float(values.max())
    if not math.isfinite(hi - lo) or hi <= lo:
        return math.nan

    # Rebin when very distant rays would leave the peak poorly sampled.
    # Work in bin units, including for eV differences on a large carrier.
    bins = 512
    for _ in range(4):
        step = (hi - lo) / bins
        if step <= 0:
            return math.nan
        pos = (values - lo) / step
        index = pos.astype(np.intp)
        hist = np.bincount(index, weights, minlength=bins+1)
        hist[bins-1] += hist[bins]
        hist = hist[:bins]
        cumulative = hist.cumsum()
        mass = cumulative[-1]
        q1, q3 = np.searchsorted(cumulative, (mass*.25, mass*.75))
        spread = int(q3 - q1)
        if spread >= 10:
            break
        left = max(0, q1 - 4*max(1, spread))
        right = min(bins, q3 + 4*max(1, spread))
        keep = (pos >= left) & (pos <= right)
        values, weights = values[keep], weights[keep]
        if not len(values) or _point_effective_samples(weights) < MIN_WIDTH_EFFECTIVE_SAMPLES:
            return math.nan
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            return math.nan
    else:
        return math.nan

    # Robust normal-reference bandwidth. Limit it for separated peaks
    # using the mass in a narrow interval around the densest region.
    peak = np.convolve(hist, _WINDOW, mode='valid').max()
    scale = min(spread / 1.349, _WINDOW.size * mass / (math.sqrt(2*math.pi) * peak))
    sigma = max(1., 1.06 * scale * effective**(-.2))
    radius = min(bins//2, math.ceil(4 * sigma))
    kernel = np.exp(-.5 * (np.arange(-radius, radius+1) / sigma)**2)
    profile = np.convolve(hist, kernel, mode='full')
    if not pad_empty_edges:
        # Correct the kernel mass near the window limits. Otherwise zero
        # padding can manufacture a crossing on a truncated spectral peak.
        profile = profile[radius:-radius]
        norm = kernel.cumsum()
        count = radius
        profile[:count] *= norm[-1] / norm[radius:radius+count]
        profile[-count:] *= norm[-1] / norm[radius:radius+count][::-1]
    half = .5 * profile.max()
    center = int(profile.argmax())
    lower = np.flatnonzero(profile[:center] < half)
    upper = np.flatnonzero(profile[center:] < half)
    if not lower.size or not upper.size:
        return math.nan
    i, j = lower[-1], center + upper[0]
    # Subtract bin indices before interpolation so a common index offset
    # (empty exterior bins) cannot change an interior width by rounding.
    left = (half - profile[i]) / (profile[i+1] - profile[i])
    right = (half - profile[j]) / (profile[j-1] - profile[j])
    if window is not None:
        # Leave room for both flanks. A noisy local half-height crossing
        # right at a window edge is not evidence that the full peak fits.
        guard = max(sigma, .20*((j - i) - left - right))
        if (lo + (i + left + .5 - guard)*step <= window[0] or
                lo + (j - right + .5 + guard)*step >= window[1]):
            return math.nan
    return float(((j - i) - left - right) * step)
