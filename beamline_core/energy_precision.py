"""Statistical precision of paired, photon-weighted energy centroids."""
from functools import lru_cache

import numpy as np
from scipy.stats import t


TARGET_MEV = 2.
LOOKS = (1, 2, 4, 8, 16)


def centroid_sums(hits, replicate, energy, groups):
    """Keep the two weighted sums per independent Sobol randomization."""
    offset = hits[:,2] - energy
    in_band = in_energy_band(hits[:,2],energy)
    group = replicate[in_band].astype(int)
    weights = hits[in_band,3]
    return np.column_stack((
        np.bincount(group,weights=weights,minlength=groups),
        np.bincount(group,weights=weights*offset[in_band]*1000.,minlength=groups),
    ))


def in_energy_band(energies, nominal):
    return np.abs(energies/nominal-1.) <= .02


def _centroid(sums):
    weights,offsets = sums.T
    total = weights.sum()
    if total <= 0.:
        return None,None
    value = float(offsets.sum()/total)
    without = total - weights
    if len(weights)<2 or np.any(without<=0.):
        return value,None
    return value,(offsets.sum()-offsets)/without


@lru_cache(maxsize=None)
def _critical_value(groups, checks):
    # Allow for repeated checks at the predetermined batch counts. Intervals
    # are pointwise, with approximate coverage from the jackknife and t model.
    return float(t.isf(.05/(2*checks),groups-1))


def halfwidth(leave_one_out, checks):
    if leave_one_out is None:
        return None
    n = len(leave_one_out)
    spread = np.linalg.norm(leave_one_out - leave_one_out.mean())
    return float(_critical_value(n,checks)*np.sqrt((n-1)/n)*spread)


def centroid_precision(sums, cold=None, *, checks=len(LOOKS)):
    """Pool equal-size scrambled groups and leave out the same group in each pair."""
    value, replicates = _centroid(sums)
    result = dict(offset_meV=value,offset_ci_meV=halfwidth(replicates,checks))
    if cold is not None:
        base,base_replicates = _centroid(cold)
        paired = (replicates-base_replicates
                  if replicates is not None and base_replicates is not None else None)
        result.update(delta_meV=value-base if value is not None and base is not None else None,
                      delta_ci_meV=halfwidth(paired,checks))
    return result


def resolved(precision, target):
    return all(value is not None and value <= target for key,value in precision.items() if key.endswith('_ci_meV'))
