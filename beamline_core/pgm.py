"""Fixed-exit plane-grating angle relation shared by design and tracing."""

import math

import numpy as np


def grating_grazing_angles(grating_term, c):
    """Return grazing incidence and exit angles in radians for m λ N and c.

    The rationalized form of 1 - sin(alpha_normal) avoids cancellation
    at shallow grazing incidence. Invalid orders/geometries return NaNs.
    """
    if np.ndim(grating_term) == np.ndim(c) == 0:
        q, c = float(grating_term), float(c)
        if not (math.isfinite(c) and c > 1. and 0. <= q <= math.sqrt(1.-(1./c)**2)):
            return math.nan, math.nan
        a = q / ((c - 1.) * (c + 1.))
        delta = a * (2. - q) / (1. + a + math.hypot(1., c * a))
        if not 0. <= delta <= 1.:
            return math.nan, math.nan
        alpha = 2. * math.asin(math.sqrt(delta / 2.))
        exit_sine = c * math.sin(alpha)
        if exit_sine > 1. + 2.e-15:
            return math.nan, math.nan
        return alpha, math.asin(min(exit_sine, 1.))
    q, c = np.broadcast_arrays(np.asarray(grating_term, dtype=float), np.asarray(c, dtype=float))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        a = q / ((c - 1.) * (c + 1.))
        delta = a * (2. - q) / (1. + a + np.hypot(1., c * a))
        alpha = 2. * np.arcsin(np.sqrt(delta / 2.))
        exit_sine = c * np.sin(alpha)
        beta = np.arcsin(np.clip(exit_sine, 0., 1.))
    with np.errstate(divide='ignore', invalid='ignore'):
        limit = np.sqrt(np.maximum(0.,1.-1./c**2))
    valid = (np.isfinite(c) & (c > 1.) & (q >= 0.) & (q <= limit)
             & (delta >= 0.) & (delta <= 1.) & (exit_sine <= 1. + 2.e-15))
    return np.where(valid, alpha, np.nan), np.where(valid, beta, np.nan)
