"""Shared photon-weighted, connected-peak histogram widths."""
import math
import numpy as np
from .source_physics import _sr_profile_fwhm
from .thermal_comparison import MIN_WIDTH_EFFECTIVE_SAMPLES


def _point_effective_samples(weights):
    squares = weights @ weights
    return float(weights.sum()**2 / squares) if squares > 0 else 0.


def _point_width(values, weights, *, pad_empty_edges=False):
    # Connected peak FWHM on a weighted histogram.
    effective = _point_effective_samples(weights)
    if effective < MIN_WIDTH_EFFECTIVE_SAMPLES:
        return math.nan
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return math.nan
    bins = int(np.clip(effective**(1/3)*2, 12, 100))
    heights, edges = np.histogram(values, bins=bins, range=(lo, hi), weights=weights)
    centers = (edges[1:] + edges[:-1])/2
    if pad_empty_edges:
        # A complete focus footprint can end abruptly at an aperture image.
        # Include the adjacent empty bins so that half-height crossings at
        # the sampled spot edges can be estimated.
        step = edges[1]-edges[0]
        centers = np.r_[centers[0]-step,centers,centers[-1]+step]
        heights = np.r_[0.,heights,0.]
    profile = _sr_profile_fwhm(centers, heights)
    return profile['width'] if profile else math.nan
