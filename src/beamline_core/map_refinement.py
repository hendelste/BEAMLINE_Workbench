"""Choose and apply limited, harmonic-local additions to a saved E/c map."""

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial.distance import cdist
from beamline_core.mono_design_grid import refine_design_grid, refinement_priorities
from beamline_core.results import DERIVED_MAP_FIELDS


REFINEMENT_LEVELS = {'Quick': 40, 'Standard': 120, 'Fine': 300}


def refinement_grid(bundle, field, target_c=None):
    base_c = np.asarray(bundle['c_values'],dtype=float)
    fields = bundle.get('refined_c_fields',{})
    if field in fields:
        old_c,values = bundle['refined_c'],fields[field]
        if target_c is None:
            return old_c,values.copy()
        return target_c,np.column_stack([np.interp(target_c,old_c,column) for column in values.T])
    if target_c is not None:
        c_grid = target_c
    elif fields:
        c_grid = bundle['refined_c']
    else:
        c_grid = (np.sort(np.r_[base_c,(base_c[:-1]+base_c[1:])/2.])
                  if (2*len(base_c)-1)*len(bundle['energies']) <= 2_000_000 else base_c)
    values = np.asarray(bundle['fields'][field],dtype=float).copy()
    values[~bundle['allowed_mask']] = np.nan
    output = np.column_stack([np.interp(c_grid,base_c,column) for column in values.T])
    return c_grid,output


def _bragg_centres(bundle, energies):
    track = bundle['metadata'].get('ml_rcwa_guide_track') or {}
    guides = [(energy,c) for energy,c in zip(track.get('energy_eV',()),track.get('c',()))
              if c is not None and np.isfinite(c)]
    if not guides:
        return np.zeros(len(energies))
    energy,centres = np.asarray(guides).T
    return np.interp(energies,energy,centres)


def _branch_offsets(bundle,c_grid):
    return c_grid[:,None]-_bragg_centres(bundle,bundle['energies'])[None,:]


def _log_values(values):
    finite = values[np.isfinite(values) & (values>0.)]
    if not finite.size:
        return np.full(values.shape,np.nan)
    floor = finite.max()*1.e-10
    return np.log(np.maximum(floor,values))


def refine_map_axes(bundle, field, level):
    c = np.union1d(bundle['c_values'],bundle.get('refined_c',()))
    c,values = refinement_grid(bundle,field,target_c=c)
    harmonics = bundle['harmonic']
    within_branch = (harmonics[:-1]==harmonics[1:]) & (harmonics[:-1]!=0)
    priorities = refinement_priorities(_log_values(values))
    return refine_design_grid(bundle['energies'],c,level=level,priorities=priorities,energy_intervals=within_branch)


def expand_map_energies(bundle, energy, source_flux, *, reference_flux=None):
    """Insert same-harmonic columns while preserving the original values and point flags."""
    old_e = bundle['energies']
    if np.array_equal(old_e,energy):
        return
    original = np.searchsorted(energy,old_e)
    inserted = np.flatnonzero(~np.isin(energy,old_e))
    right = np.searchsorted(old_e,energy[inserted])
    weight = (energy[inserted]-old_e[right-1])/(old_e[right]-old_e[right-1])
    harmonics = np.empty(len(energy),dtype=bundle['harmonic'].dtype)
    harmonics[original] = bundle['harmonic']
    harmonics[inserted] = bundle['harmonic'][right-1]
    centres = _bragg_centres(bundle,energy)

    def expand(values, *, logarithmic=False, focus_axis=None):
        left,high = values[:,right-1],values[:,right]
        if focus_axis is not None and np.ptp(centres)>0.:
            for k,(column,r) in enumerate(zip(inserted,right)):
                for side,source in ((left,r-1),(high,r)):
                    shifted = focus_axis + centres[original[source]]-centres[column]
                    aligned = np.interp(shifted,focus_axis,values[:,source],left=np.nan,right=np.nan)
                    side[:,k] = np.where(np.isfinite(aligned),aligned,side[:,k])
        estimates = (1.-weight)*left+weight*high
        if logarithmic:
            with np.errstate(divide='ignore',invalid='ignore'):
                positive = (left>0.) & (high>0.)
                geometric = np.exp((1.-weight)*np.log(left)+weight*np.log(high))
            estimates = np.where(positive,geometric,estimates)
        result = np.empty((values.shape[0],len(energy)),dtype=float)
        result[:,original],result[:,inserted] = values,estimates
        return result

    for key in ('exact_mask','validation_mask','allowed_mask'):
        mask = bundle[key]
        out = np.zeros((mask.shape[0],len(energy)),dtype=bool)
        out[:,original] = mask
        if key=='allowed_mask':
            out[:,inserted] = mask[:,right-1] & mask[:,right]
        bundle[key] = out
    bundle['uncertainty'] = expand(bundle['uncertainty'])
    logarithmic = ('source_flux','beamline_flux','transmission_percent')
    for field,values in bundle['fields'].items():
        bundle['fields'][field] = expand(values,logarithmic=field in logarithmic)
    for field,values in bundle.get('refined_c_fields',{}).items():
        focus_axis = bundle['refined_c'] if field in DERIVED_MAP_FIELDS else None
        bundle['refined_c_fields'][field] = expand(values,logarithmic=field in logarithmic,
                                                   focus_axis=focus_axis)
    profile = bundle['metadata'].get('source_profile',{})
    if len(profile.get('selected_flux',()))==len(old_e):
        values = np.asarray(profile['selected_flux'],dtype=float)[None,:]
        profile['selected_flux'] = expand(values,logarithmic=True)[0].tolist()
    for index in inserted:
        flux = source_flux.get(float(energy[index]))
        if flux is not None:
            bundle['fields']['source_flux'][bundle['allowed_mask'][:,index],index] = flux
            if len(profile.get('selected_flux',()))==len(energy):
                reference = source_flux if reference_flux is None else reference_flux
                profile['selected_flux'][index] = reference.get(float(energy[index]))
    bundle.update(energies=energy,harmonic=harmonics)


def pick_refinement_points(bundle, c_grid, values, field, budget, *, new_e=(), new_c=()):
    """Prioritize poorly supported gradients and model disagreement, across source branches."""
    energies, harmonics = bundle['energies'], bundle['harmonic']
    signal = _log_values(values)
    if not np.any(np.isfinite(signal)):
        return []
    rel = np.clip((signal-np.nanmax(signal)+8*np.log(10.))/(8*np.log(10.)),0.,1.)
    score = np.where(np.isfinite(signal),.03+.25*rel,0.)
    for axis in (0,1):
        delta = np.diff(signal,axis=axis)
        if axis==1:
            delta[:,np.diff(harmonics)!=0] = 0.
        gradient = np.clip(abs(np.nan_to_num(delta)),0.,3.)
        if axis==0:
            score[1:] += gradient
            score[:-1] += gradient
        else:
            score[:,1:] += .4*gradient
            score[:,:-1] += .4*gradient
    score *= .1+.9*np.nan_to_num(rel)
    base_c = bundle['c_values']
    available = np.column_stack([np.interp(c_grid,base_c,column.astype(float))>=1.
                                 for column in bundle['allowed_mask'].T])
    # Give gaps on the border of an existing map some coverage without
    # treating the unreachable part of the E/c rectangle as missing data.
    gaps = available & ~np.isfinite(values)
    strongest_neighbor = maximum_filter(score,size=(3,3))
    score[gaps] = .05+.5*strongest_neighbor[gaps]
    known = np.zeros(values.shape,bool)
    for i,j in zip(*np.where(bundle['exact_mask'])):
        known[np.searchsorted(c_grid,bundle['c_values'][i]),j] = True
    columns = {round(float(e),8):j for j,e in enumerate(energies)}
    for row in bundle.get('exact_values',()):
        j = columns.get(round(float(row['energy_eV']),8))
        source_branch = row.get('harmonic')
        if j is None or (-1 if source_branch is None else source_branch)!=int(harmonics[j]):
            continue
        c = float(row['cff'])
        k = int(np.argmin(abs(c_grid-c)))
        if abs(c_grid[k]-c)<1.e-8:
            known[k,j] = True
        actual = row.get(field)
        expected = np.interp(c,c_grid,values[:,j])
        if actual is not None and actual>0. and np.isfinite(expected) and expected>0.:
            weight = min(abs(np.log(actual/expected)),3.)
            score[max(0,k-2):k+3,j] += weight
    score /= 1.+2.*maximum_filter(known.astype(float),size=(3,3))
    score *= np.where(np.isin(energies,new_e)[None,:],1.6,1.)
    score *= np.where(np.isin(c_grid,new_c)[:,None],1.3,1.)
    candidate = available & ~known & (harmonics!=0)[None,:]
    if not candidate.any():
        return []
    score[~candidate] = 0.
    ranking = np.argsort(score.ravel(),kind='stable')[::-1]
    # One evaluation role per position. Keep a separate shoulder point for
    # checks before spending the rest of the budget on support.
    chosen = []
    allowed = candidate.copy()
    positions = np.arange(len(c_grid))
    for flat in ranking:
        i,j = np.unravel_index(flat,score.shape)
        if not allowed[i,j]:
            continue
        chosen.append((float(energies[j]),float(c_grid[i]),int(harmonics[j]),'support'))
        allowed[max(0,i-1):i+2,max(0,j-1):j+2] = False
        near = candidate[:,j] & np.isfinite(values[:,j]) & (positions!=i)
        neighbors = np.flatnonzero(near & (abs(positions-i)<=2))
        if len(chosen)<budget and len(chosen)%5==4 and len(neighbors):
            k = neighbors[np.argmax(score[neighbors,j])]
            chosen.append((float(energies[j]),float(c_grid[k]),int(harmonics[j]),'validation'))
            allowed[k,j] = False
            candidate[k,j] = False
        candidate[i,j] = False
        if len(chosen)>=budget:
            break
    return chosen


def refine_map_values(bundle,c_grid,baseline,rows,field):
    energy, harmonic = bundle['energies'],bundle['harmonic']
    offset = _branch_offsets(bundle,c_grid)
    lookup = {float(e):j for j,e in enumerate(energy)}
    result = baseline.copy()
    energy_range = 2.5*np.median(np.diff(energy))
    c_range = 1.5*np.median(np.diff(bundle['c_values']))
    stats = []

    def kernel(distances):
        return np.maximum(1.-distances,0.)**4*(1.+4.*distances)

    for branch in np.unique(harmonic):
        train = []
        for row in rows:
            value = row.get(field)
            if row['role']!='support' or row['harmonic']!=branch or value is None or not np.isfinite(value) or value<0.:
                continue
            j = lookup[row['energy_eV']]
            i = np.searchsorted(c_grid,row['cff'])
            expected = baseline[i,j]
            if np.isfinite(expected) and expected>0. and value>0.:
                train.append((row['energy_eV']/energy_range,offset[i,j]/c_range,np.clip(np.log(value/expected),-9.,9.)))
        if not train:
            continue
        coords = np.asarray(train)
        points, deviation = coords[:,:2],coords[:,2]
        gram = kernel(cdist(points,points))
        gram.flat[::len(points)+1] += .06
        weights = np.linalg.solve(gram,deviation)
        for j in np.flatnonzero(harmonic==branch):
            location = energy[j]/energy_range
            active = abs(points[:,0]-location)<1.
            if active.any():
                query = np.column_stack((np.full(c_grid.shape,location),offset[:,j]/c_range))
                adjustment = kernel(cdist(query,points[active])) @ weights[active]
                result[:,j] *= np.exp(np.clip(adjustment,-9.,9.))

    for row in bundle.get('exact_values',()):
        j = lookup.get(float(row['energy_eV']))
        if j is None or row.get('role') in ('validation','holdout'):
            continue
        branch = -1 if row['harmonic'] is None else row['harmonic']
        i = np.searchsorted(c_grid,row['cff'])
        measured = row.get(field)
        if (branch==harmonic[j] and i<len(c_grid) and c_grid[i]==row['cff']
                and measured is not None and np.isfinite(measured) and measured>=0.):
            result[i,j] = measured
    for i,j in zip(*np.where(bundle['exact_mask'])):
        row_index = np.searchsorted(c_grid,bundle['c_values'][i])
        result[row_index,j] = baseline[row_index,j]
    for row in rows:
        measured = row.get(field)
        if measured is None or not np.isfinite(measured) or measured<0.:
            continue
        j = lookup[row['energy_eV']]
        i = np.searchsorted(c_grid,row['cff'])
        if row['role']=='support':
            result[i,j] = measured
        elif measured>0. and np.isfinite(baseline[i,j]) and np.isfinite(result[i,j]):
            stats.append((abs(baseline[i,j]/measured-1.),abs(result[i,j]/measured-1.)))
    quality = {'count':len(stats)}
    if stats:
        med,p90 = np.quantile(stats,[.5,.9],axis=0)
        quality.update(median_before=float(med[0]),median_after=float(med[1]),
                       p90_before=float(p90[0]),p90_after=float(p90[1]))
    return result,quality
