"""Projected RMS profiles for the first-order RML beam guide."""

import math

import numpy as np


def guide_profile(segment, transverse, distances):
    data = segment.get('beam_guide')
    if not data:
        return None
    covariance = np.asarray(data['covariance_start'])
    row = np.asarray(data['frame'])[transverse]
    a = float(row @ covariance[:2, :2] @ row)
    b = float(row @ covariance[:2, 2:] @ row)
    c = float(row @ covariance[2:, 2:] @ row)
    s = np.asarray(distances, dtype=float)
    variance = np.maximum(0., a + 2.*b*s + c*s*s)
    waist = -b/c if c > 1.e-25 else None
    length = float(data['length_mm'])
    start, end = math.sqrt(max(0., a)), math.sqrt(max(0., a + 2.*b*length + c*length*length))
    change = abs(end-start)/max(start, end, 1.e-15)
    minimum = math.sqrt(max(0., a-b*b/c)) if waist is not None else min(start, end)
    curvature_start = abs(a/b) if abs(b) > 1.e-25 else math.inf
    end_cross = b+c*length
    curvature_end = abs(end*end/end_cross) if abs(end_cross) > 1.e-25 else math.inf
    if waist is not None and 0. < waist < length and minimum < max(start, end)*.965:
        state = 'converging then diverging'
    elif change < .035 and min(curvature_start, curvature_end) > max(1.e6, 100*length):
        state = 'parallel'
    elif b+c*length*.5 < 0.:
        state = 'converging'
    else:
        state = 'diverging'
    return dict(sigma_mm=np.sqrt(variance), waist_mm=waist, state=state)


def clip_envelope_to_surface(vertices, station, slope, beam_side):
    """Clip an envelope polygon to the illuminated half-plane in its projection."""
    distances = beam_side * (vertices[:,1] - station[1] - slope * (vertices[:,0] - station[0]))
    result = []
    for i, current in enumerate(distances):
        previous = distances[i-1]
        if (previous < 0.) != (current < 0.):
            part = previous / (previous-current)
            result.append(vertices[i-1] + part * (vertices[i]-vertices[i-1]))
        if current >= 0.:
            result.append(vertices[i])
    return np.asarray(result).reshape(-1,2)
