"""Bounded local refinement using paired, direct spectral point calculations."""
import math
import tempfile

from . import point_analysis as analysis


def neighborhood(rows, goal, limits, *, bragg=False, verified=False):
    """Sample halfway to neighbouring coordinates, restricted to the scanned domain."""
    indices = analysis.rank(rows, goal, limits)
    if verified:
        indices = [i for i in indices if rows[i].get('quality_target_met')]
    if not indices:
        raise ValueError('No eligible seed. Review constraints and sampling requirements.')
    candidates = {}
    energies = sorted({r['energy_eV'] for r in rows})
    settings = sorted({r['cff'] for r in rows if r.get('cff') is not None})
    for i in indices[:2]:
        seed = rows[i]
        energy, c, h = seed['energy_eV'], seed.get('cff'), seed.get('harmonic')
        candidates[energy, c, h] = None
        for axis, values, center in [('energy', energies, energy), ('c', settings, c)]:
            if center is None or (bragg and axis == 'c'):
                continue
            j = values.index(center)
            for k in (j-1,j+1):
                if not 0 <= k < len(values):
                    continue
                mid = (center+values[k])/2.
                if axis == 'energy':
                    if limits.get('Min E [eV]', 0) <= mid <= limits.get('Max E [eV]', math.inf):
                        candidates[mid, None if bragg else c, h] = None
                else:
                    candidates[energy, mid, h] = None
    if len(candidates) < 2:
        raise ValueError('Local refinement needs at least two distinct settings. Run a scan first.')
    return list(candidates)


def refine(meta, rows, goal, limits, target, maximum, cancel, progress, *, verified=False):
    from . import workbench_engine as core
    from .configuration import validate_config

    if meta.get('engine') != core._SCAN_INTERNAL or meta.get('partial'):
        raise ValueError('Use a completed Internal (spectral) scan.')
    if not 0 < target <= 100:
        raise ValueError('Choose a target between 0 and 100 %.')
    doc = meta['beamline']
    candidates = neighborhood(rows, goal, limits, bragg=meta.get('scan_axis')=='bragg_energy',
                              verified=verified)
    experiment, _ = core._experiment_point(doc)
    pilot = max(262144 if meta.get('monochromator_type')=='DCM' else 32768,
                2*int(meta['config']['rays_per_point']))
    if pilot > maximum:
        raise ValueError(f'Increase the refinement budget to at least {pilot:,} samples per point.')
    result = []
    with tempfile.TemporaryDirectory(prefix='beamline-local-') as tmp:
        cfg = validate_config(dict(meta['config'], output_dir=tmp, rays_per_point=pilot,
                                   adaptive_rays=True, adaptive_quality_scope='performance',
                                   adaptive_min_rays=pilot, adaptive_max_rays=maximum,
                                   adaptive_target_error_pct=target, mode='PRECISION'), require_files=False)
        for index, (energy,c,h) in enumerate(candidates, 1):
            cancel()
            progress(index, len(candidates), energy)
            if meta.get('scan_axis')=='bragg_energy':
                setting = core._thermal_bragg_setting(doc,cfg,energy,cancel,lambda *_:None)
                c = setting['c_factor']
            _, metrics, stats = core._internal_sample_passes(doc,cfg,energy,c,h,experiment,cancel)
            result.append(dict(metrics, **stats, energy_eV=energy, cff=c, harmonic=h))
    # Do not advertise a new regular grid, old experiment footprint or old counts.
    data = {k:meta[k] for k in ('beamline','engine','optics_mode','monochromator_type',
            'scan_axis','source_band','source_flux_model','optical_data_label','effective_controls') if k in meta}
    data.update(config=dict(cfg,output_dir=meta['config'].get('output_dir','')), mode='PRECISION',
                local_refinement=True, completed_points=len(result))
    return dict(metadata=data, exact_values=result)
