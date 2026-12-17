"""Optical sampling and refinement on the fixed-exit PGM design grid."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, map_coordinates, maximum_filter
from beamline_core.pgm import grating_grazing_angles


DESIGN_SUPPORT = {'Quick': (9, 9), 'Standard': (15, 13), 'Fine': (23, 17), 'Custom': (23, 17)}
DESIGN_REFINEMENT = {'Quick': 24, 'Standard': 48, 'Fine': 96}
REFINEMENT_GRID_FRACTIONS = {'Quick': .25, 'Standard': .5, 'Fine': 1.}


def precise_design_grid(energy, c):
    """Keep the shared grid bounds and sample at most every 10 eV and 0.01 c."""
    axes = (energy, c)
    segments = [np.maximum(1, np.ceil(np.diff(axis) / step - 1.e-10)).astype(int)
                for axis, step in zip(axes, (10., .01))]
    if (int(segments[0].sum()) + 1) * (int(segments[1].sum()) + 1) > 3_000_000:
        raise ValueError('The Precise grid exceeds three million points. Narrow the E/c range in Energy Maps.')
    return tuple(np.concatenate([*(np.linspace(a, b, n, endpoint=False)
                                    for a, b, n in zip(axis[:-1], axis[1:], counts)), axis[-1:]])
                 for axis, counts in zip(axes, segments))


def design_check_points(energy, c, maps, *, window=None):
    """Choose off-raster energy cuts through the grating peak and both flanks."""
    if window is not None:
        e_min, e_max, c_min, c_max = window
        energy_edges = np.r_[e_min, energy[(energy > e_min) & (energy < e_max)], e_max]
        nearby = np.linspace(0, len(energy_edges) - 2, min(10, len(energy_edges) - 1)).round().astype(int)
        checks = .5 * (energy_edges[nearby] + energy_edges[nearby + 1])
        focus = np.linspace(c_min, c_max, 6)
        valid = np.isfinite(interpolate_components(energy, c, maps, checks, focus)).all(axis=0)
        return [(float(checks[j]), float(focus[i])) for i, j in np.argwhere(valid)]
    nearby = np.linspace(0, len(energy) - 2, min(10, len(energy) - 1)).round().astype(int)
    checks = energy[nearby] + np.diff(energy)[nearby] / 2.
    predictions = interpolate_components(energy, c, maps, checks, c)
    points = []
    for column, photon_energy in enumerate(checks):
        finite = np.flatnonzero(np.isfinite(predictions[:, :, column]).all(axis=0))
        if not len(finite):
            continue
        efficiency = predictions[1, finite, column]
        peak = int(np.argmax(efficiency))
        samples = {peak, int(np.argmax(predictions[0, finite, column]))}
        for fraction in (.5, .15):
            cutoff = fraction * efficiency[peak]
            left = np.flatnonzero(efficiency[:peak] < cutoff)
            right = np.flatnonzero(efficiency[peak + 1:] < cutoff)
            samples.add(int(left[-1]) if len(left) else 0)
            samples.add(int(peak + 1 + right[0]) if len(right) else len(finite) - 1)
        points.extend((float(photon_energy), float(c[row])) for row in finite[sorted(samples)])
    return points


def checked_refinement_patches(energy, c, flagged, budget, level):
    """Spend the optical budget on bounded E/c meshes surrounding the largest errors."""
    domain = np.array([[energy[0], energy[-1]], [c[0], c[-1]]])
    span = np.diff(domain, axis=1)[:, 0]
    spacing = span / (np.asarray(DESIGN_SUPPORT[level]) - 1)
    radius = np.maximum(.60 * spacing, 3. * np.array([np.median(np.diff(energy)), np.median(np.diff(c))]))
    radius = np.minimum(radius, .5 * span)
    regions = []
    remaining = np.array([(p['energy_eV'], p['c']) for p in
                          sorted(flagged, key=lambda point: -point['error_pp'])], dtype=float)
    while len(remaining) and len(regions) < max(1, budget // 20):
        centre = remaining[0]
        close = (np.abs(remaining - centre) <= 1.15 * radius).all(axis=1)
        neighbours = remaining[close]
        low = np.maximum(domain[:, 0], np.minimum(centre - radius, neighbours.min(axis=0) - .2 * radius))
        high = np.minimum(domain[:, 1], np.maximum(centre + radius, neighbours.max(axis=0) + .2 * radius))
        regions.append((low, high))
        remaining = remaining[~close]
    if not regions:
        return []
    return [window_refinement_patch((low[0], high[0], low[1], high[1]), budget // len(regions))
            for low, high in regions]


def window_refinement_patch(window, budget):
    """Lay out direct optical samples across the requested region."""
    e_min, e_max, c_min, c_max = window
    n_energy = min(9, int(np.sqrt(budget)))
    n_c = budget // n_energy
    return dict(energy_eV=np.linspace(e_min, e_max, n_energy).tolist(),
                c=np.linspace(c_min, c_max, n_c).tolist())


def extend_refinement_patches(patches, budget):
    """Bisect gaps in the saved local meshes while bounding additional optical solves."""
    meshes = [{key: list(patch[key]) for key in ('energy_eV', 'c')} for patch in patches]
    remaining = budget
    while True:
        choices = []
        for mesh in meshes:
            for axis, other in (('energy_eV', 'c'), ('c', 'energy_eV')):
                cost = len(mesh[other])
                if cost > remaining:
                    continue
                knots = np.asarray(mesh[axis])
                gaps = np.diff(knots)
                midpoints = knots[:-1] + .5 * gaps
                valid = (midpoints > knots[:-1]) & (midpoints < knots[1:])
                if valid.any():
                    # Spread refinement over both axes. Prefer the largest
                    # gaps and start in the middle when their widths tie.
                    largest = np.max(gaps[valid])
                    ties = np.flatnonzero(valid & np.isclose(gaps, largest, rtol=1.e-10, atol=0.))
                    centre = .5 * (knots[0] + knots[-1])
                    index = ties[np.argmin(abs(midpoints[ties] - centre))]
                    score = largest / ((knots[-1] - knots[0]) * len(knots))
                    choices.append((score, mesh[axis], int(index), float(midpoints[index]), cost))
        if not choices:
            break
        _, knots, index, value, cost = max(choices, key=lambda entry: entry[0])
        knots.insert(index + 1, value)
        remaining -= cost
    return meshes if remaining < budget else []


def patch_grid(energy, c, patches):
    return tuple(np.unique(np.concatenate([axis, *(patch[key] for patch in patches)]))
                 for axis, key in ((energy, 'energy_eV'), (c, 'c')))


def refinement_patch_nodes(energy, c, patches):
    return [(np.searchsorted(c, patch['c']), np.searchsorted(energy, patch['energy_eV'])) for patch in patches]


def apply_checked_refinement(energy, c, optics, exact, patches, positions, calculated):
    """Interpolate corrections inside each local mesh and taper them at its edges."""
    solved = optics.copy()
    support = exact.copy()
    for (row, column), values in zip(positions, calculated):
        if np.all(np.isfinite(values)):
            solved[:, row, column] = values
            support[row, column] = True
    correction = np.zeros_like(optics)
    weights = np.zeros(exact.shape)
    for rows, cols in refinement_patch_nodes(energy, c, patches):
        ee, cc = energy[cols], c[rows]
        e_margin, c_margin = min(ee[1] - ee[0], ee[-1] - ee[-2]), min(cc[1] - cc[0], cc[-1] - cc[-2])
        local_rows = np.flatnonzero((c >= cc[0] - c_margin) & (c <= cc[-1] + c_margin))
        local_cols = np.flatnonzero((energy >= ee[0] - e_margin) & (energy <= ee[-1] + e_margin))
        local_c, local_e = c[local_rows], energy[local_cols]
        query_c, query_e = np.clip(local_c, cc[0], cc[-1]), np.clip(local_e, ee[0], ee[-1])
        weight_c = 1. - np.abs(local_c - query_c) / c_margin
        weight_e = 1. - np.abs(local_e - query_e) / e_margin
        weight = np.maximum(0., weight_c[:, None] * weight_e[None, :])
        mesh_c, mesh_e = np.meshgrid(query_c, query_e, indexing='ij')
        delta = np.nan_to_num(solved[:, rows[:, None], cols] - optics[:, rows[:, None], cols], nan=0.)
        local_delta = RegularGridInterpolator((cc, ee), np.moveaxis(delta, 0, -1))((mesh_c, mesh_e))
        correction[:, local_rows[:, None], local_cols] += np.moveaxis(local_delta, -1, 0) * weight
        weights[local_rows[:, None], local_cols] += weight
    updated = np.clip(optics + correction / np.maximum(weights, 1.), 0., 1.)
    updated[:, support] = solved[:, support]
    return updated, support


def interpolate_components(energy, c, maps, target_e, target_c):
    """Keep the saved domain and evaluate its two component fields together."""
    target_e, target_c = np.ravel(target_e), np.ravel(target_c)
    coordinates = np.empty((2, len(target_c), len(target_e)), dtype=float)
    # Interpolate the index on each axis first so that irregular optical grids
    # still use the correct distances. Points outside either axis stay missing.
    coordinates[0] = np.interp(target_c, c, np.arange(len(c)), left=-1., right=-1.)[:, None]
    coordinates[1] = np.interp(target_e, energy, np.arange(len(energy)), left=-1., right=-1.)
    result = np.empty((len(maps), len(target_c), len(target_e)))
    for data, values in zip(maps, result):
        finite = np.isfinite(data)
        if finite.all():
            map_coordinates(data, coordinates, output=values, order=1, cval=np.nan, prefilter=False)
        else:
            weights = map_coordinates(finite, coordinates, output=float, order=1, prefilter=False)
            map_coordinates(np.where(finite, data, 0.), coordinates, output=values, order=1, prefilter=False)
            np.divide(values, weights, out=values, where=weights > 1.e-12)
            values[weights <= 1.e-12] = np.nan
    return result


def interpolate_bragg_components(energy, c, maps, target_e, target_c, grating_scale):
    """Interpolate optical columns at equal normal momentum, following the Bragg band."""
    def momentum(e, focus):
        incidence, exit_angle = grating_grazing_angles(grating_scale/e,focus)
        mirror = np.sin((incidence+exit_angle)/2.)
        grating = (np.sin(incidence)+np.sin(exit_angle))/2.
        return e*np.asarray((mirror,grating))

    maps = np.asarray(maps)
    answer = interpolate_components(energy,c,maps,target_e,target_c)
    source = momentum(energy[None,:],c[:,None])
    target = momentum(target_e[None,:],target_c[:,None])
    upper = np.searchsorted(energy,target_e,side='right').clip(1,len(energy)-1)
    for pair in np.unique(upper):
        columns = np.flatnonzero((upper==pair) & (target_e>=energy[0]) & (target_e<=energy[-1]))
        low,high = pair-1,pair
        weight = (target_e[columns]-energy[low])/(energy[high]-energy[low])
        for field in range(len(maps)):
            momentum_at_target = target[field][:,columns]
            edges = []
            for index in (low,high):
                knots = source[field,:,index]
                values = maps[field,:,index]
                finite = np.isfinite(knots) & np.isfinite(values)
                order = np.argsort(knots[finite])
                edges.append(np.interp(momentum_at_target,knots[finite][order],values[finite][order],
                                       left=np.nan,right=np.nan) if len(order)>1 else np.nan)
            aligned = (1.-weight)*edges[0]+weight*edges[1]
            covered = (target_c[:,None]>=c[0]) & (target_c[:,None]<=c[-1])
            answer[field][:,columns] = np.where(covered & np.isfinite(aligned),aligned,answer[field][:,columns])
    return answer


def design_support_grid(energy, c, level):
    """Bound the optical solves independently of the visible map resolution."""
    n_energy,n_c = DESIGN_SUPPORT[level]
    return tuple(np.unique(np.linspace(0,len(axis)-1,count).round().astype(int))
                 for axis,count in ((energy,n_energy),(c,n_c)))


def refinement_priorities(values):
    """Score energy and c intervals by the strongest finite gradient in either direction."""
    dx = np.abs(np.diff(values,axis=1))
    dy = np.abs(np.diff(values,axis=0))
    return tuple(np.max(np.nan_to_num(d),axis=i) for d,i in ((dx,0),(dy,1)))


def refine_design_grid(energy, c, limit=1_000_000, *, level='Fine', priorities=None, energy_intervals=None):
    """Split important intervals while retaining the original coordinates."""
    growth = max(1.,np.sqrt(limit/(len(energy)*len(c))))
    fraction = REFINEMENT_GRID_FRACTIONS[level]
    axes = []
    for dim,axis in enumerate((energy,c)):
        middle = axis[:-1]+np.diff(axis)/2
        candidates = np.flatnonzero(energy_intervals) if dim==0 and energy_intervals is not None else np.arange(len(middle))
        count = min(len(candidates),int((growth-1.)*len(axis)),int(np.ceil(len(candidates)*fraction)))
        scores = None if priorities is None else priorities[dim][candidates]
        if count and scores is not None and np.ptp(scores)>0.:
            indices = candidates[np.argsort(-scores,kind='stable')[:count]]
        else:
            indices = candidates[np.linspace(0,len(candidates)-1,count).round().astype(int)]
        axes.append(np.sort(np.r_[axis,middle[indices]]))
    return tuple(axes)


def select_design_refinement(geometry, optics, exact, budget, *, new_nodes=None):
    """Find new optical supports near steep component slopes and clearance edges."""
    score = np.zeros(exact.shape)
    for metric in (*optics, geometry['throughput_fraction'], geometry['distance_critical']):
        values = np.asarray(metric,dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            continue
        scale = np.max(abs(values[finite]))
        if scale>0:
            values = np.where(finite,values/scale,0.)
            dc,de = abs(np.diff(values,axis=0)),abs(np.diff(values,axis=1))
            score[1:] += dc
            score[:-1] += dc
            score[:,1:] += de
            score[:,:-1] += de
    valid = geometry['optical'] & np.isfinite(optics).all(axis=0) & ~exact
    score = maximum_filter(score,size=3)
    if new_nodes is not None:
        score *= np.where(new_nodes,1.4,1.)
    score[~valid] = -np.inf
    chosen = []
    for flat in np.argsort(-score.ravel(),kind='stable'):
        i,j = np.unravel_index(flat,score.shape)
        if valid[i,j]:
            chosen.append((i,j))
            valid[max(0,i-1):i+2,max(0,j-1):j+2] = False
            if len(chosen)==budget:
                break
    return chosen


def apply_design_refinement(optics, exact, positions, calculated):
    """Use compact local corrections with the existing sampled nodes pinned."""
    updated = optics.copy()
    weight = np.zeros(exact.shape)
    correction = np.zeros_like(updated)
    for (i,j),values in zip(positions,calculated):
        if not np.all(np.isfinite(values)):
            continue
        rows = np.arange(max(0,i-2),min(exact.shape[0],i+3))
        cols = np.arange(max(0,j-2),min(exact.shape[1],j+3))
        taper = np.maximum(0.,1.-np.hypot(rows[:,None]-i,cols[None,:]-j)/2.5)**2
        region = np.ix_(rows,cols)
        previous = optics[:,i,j]
        delta = np.where(np.isfinite(previous),values-previous,0.)
        correction[:,region[0],region[1]] += delta[:,None,None]*taper
        weight[region] += taper
    updated += correction/np.maximum(weight,1.)
    updated[:,exact] = optics[:,exact]
    support = exact.copy()
    for (i,j),values in zip(positions,calculated):
        if np.all(np.isfinite(values)):
            updated[:,i,j] = values
            support[i,j] = True
    return np.clip(updated,0.,1.),support


def fill_optical_support(anchors):
    """Provide finite interpolation support up to a physical boundary."""
    for field in anchors:
        missing = ~np.isfinite(field)
        if missing.any() and not missing.all():
            indices = distance_transform_edt(missing,return_distances=False,return_indices=True)
            field[missing] = field[tuple(indices[:,missing])]
    return anchors
