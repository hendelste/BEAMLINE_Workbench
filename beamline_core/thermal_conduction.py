"""Steady heat conduction in a rectangular optic with isothermal width faces."""
import math

import numpy as np


def _power_interval(edges, watts):
    """Bounds of the central 90% of a projected power footprint."""
    cumulative = np.r_[0., np.cumsum(watts)]
    return np.interp([.05, .95], cumulative/cumulative[-1], edges)


def _focused_nodes(bounds, interval, count):
    """Keep the original node budget and concentrate it near the heated strip."""
    low, high = bounds
    span = interval[1]-interval[0]
    start = max(low, interval[0]-.25*span)
    stop = min(high, interval[1]+.25*span)
    if stop-start >= .5*(high-low):
        return np.linspace(low, high, count)
    # Mix uniform coverage with extra points in the heated interval.
    knots = np.array([low, start, stop, high])
    cdf = .5*(knots-low)/(high-low) + np.array([0., 0., .5, .5])
    return np.interp(np.linspace(0., 1., count), cdf, knots)


def _remap_power(old_edges, new_edges):
    """Weights for conservative remapping of piecewise uniform flux cells."""
    from scipy.sparse import csr_matrix

    old_count = len(old_edges) - 1
    start = np.searchsorted(old_edges, new_edges[:-1], side='right').clip(1, old_count + 1) - 1
    stop = np.searchsorted(old_edges, new_edges[1:], side='left').clip(0, old_count)
    count = stop - start
    offsets = np.r_[0, np.cumsum(count)]
    columns = np.arange(offsets[-1]) + np.repeat(start - offsets[:-1], count)
    left = np.maximum(np.repeat(new_edges[:-1], count), old_edges[columns])
    right = np.minimum(np.repeat(new_edges[1:], count), old_edges[columns + 1])
    weights = (right - left) / np.diff(old_edges)[columns]
    return csr_matrix((weights, columns, offsets), shape=(len(count), old_count))


def _cuboid_heat_potential(watts, x_edges, y_edges, x, y, z):
    """Sample ∫k(T)dT at the FEM nodes and find its peak on a finer surface grid.

    Expand the applied flux in sine modes across the cooled width and cosine
    modes along the insulated length. At the optical face each mode has
    potential q̂/(γ tanh(γ h)). An insulated back face gives the cosh profile
    through thickness h. This separates the temperature resolution from the
    size of the thermoelastic system.
    """
    from scipy.fft import dct, dst, idct, idst, next_fast_len

    if not np.any(watts):
        return np.zeros((len(z),len(y),len(x))), 0.
    width, length, height = np.ptp(x), np.ptp(y), np.ptp(z)

    def flux_edges(nodes, edges, projected_watts, limit):
        span = np.ptp(nodes)
        illuminated = np.ptp(_power_interval(edges, projected_watts))
        # Subdivide the flux cells to resolve the variation of surface
        # temperature within them, especially along a narrow beam strip.
        pitch = min(np.diff(edges).min()/3., illuminated/24.)
        count = next_fast_len(min(limit, max(48, math.ceil(span/pitch))))
        return np.linspace(nodes[0], nodes[-1], count+1)

    fine_x = flux_edges(x, x_edges, watts.sum(axis=0), 512)
    fine_y = flux_edges(y, y_edges, watts.sum(axis=1), 4096)
    fine_watts = _remap_power(y_edges, fine_y) @ (_remap_power(x_edges, fine_x) @ watts.T).T
    if not math.isclose(fine_watts.sum(), watts.sum(), rel_tol=1.e-9, abs_tol=1.e-14):
        raise RuntimeError('Remapping the optical heat flux did not conserve absorbed power.')
    ny,nx = fine_watts.shape
    flux = fine_watts*(nx*ny/(width*length))
    kx,ky = np.pi*np.arange(1,nx+1)/width, np.pi*np.arange(ny)/length
    wave_number = np.hypot(ky[:,None], kx[None,:])
    top_modes = dct(dst(flux, type=2, axis=1, norm='ortho'), type=2, axis=0, norm='ortho')
    top_modes /= wave_number*np.tanh(height*wave_number)
    surface = idst(idct(top_modes, type=2, axis=0, norm='ortho'), type=2, axis=1, norm='ortho')

    # These are the inverse FFT bases evaluated at the FEM node coordinates.
    basis_x = math.sqrt(2./nx)*np.sin((x-x[0])[:,None]*kx)
    basis_x[:,-1] /= math.sqrt(2.)
    basis_y = math.sqrt(2./ny)*np.cos((y-y[0])[:,None]*ky)
    basis_y[:,0] /= math.sqrt(2.)
    far_side = 1.+np.exp(-2.*height*wave_number)
    nodal = np.empty((len(z),len(y),len(x)))
    for level, distance in enumerate(z[-1]-z):
        attenuation = (np.exp(-distance*wave_number)
                       * (1.+np.exp(-2.*(height-distance)*wave_number))/far_side)
        nodal[level] = basis_y @ ((top_modes*attenuation) @ basis_x.T)
    nodal[..., [0,-1]] = 0.
    # Truncation of the Fourier series can produce small undershoots in dark
    # regions. Nonnegative applied power cannot cool the optic below coolant.
    np.maximum(nodal, 0., out=nodal)
    return nodal, max(float(surface.max()), float(nodal.max()))
