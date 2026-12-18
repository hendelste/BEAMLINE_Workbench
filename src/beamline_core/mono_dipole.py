"""Energy-resolved illumination of a fixed-exit PGM by a bending magnet.

Trace one stratified continuum up to (but excluding) M2. Keep the ray bank
in the disposable cache and the much smaller conditional CDFs in each result.
"""
import math
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np


MODEL = 'dipole-band-v1'
MIN_EFFECTIVE = 16384
MAX_CDF_SE = .0025
MAX_SAMPLES = 1048576


def band_edges(low, high):
    """Cover the requested interval without holes, including the 30 eV boundary."""
    from .workbench_engine import _HEAT_MIN_EV, _HEAT_MAX_EV
    if not _HEAT_MIN_EV <= low < high <= _HEAT_MAX_EV:
        raise ValueError(f'Dipole profiles require {_HEAT_MIN_EV:g} to {_HEAT_MAX_EV:g} eV.')
    n = max(4, math.ceil(32*math.log(high/low)))
    return np.geomspace(low, high, n+1)


def _ray_table(packets, origin, basis, charge):
    """Local position on the entrance plane, local direction and polarization."""
    direction = packets.direction @ basis
    keep = (direction[:, 2] > 1.e-8) & (packets.watts > 0) & np.isfinite(packets.watts)
    direction = direction[keep]
    xyz = (packets.position[keep]-origin) @ basis
    xy = xyz[:, :2] - xyz[:, 2:] * direction[:, :2] / direction[:, 2:]
    energy = packets.energy[keep]
    flux = packets.watts[keep] / (energy*charge)
    return np.column_stack((energy, flux, xy, direction, packets.s_axis[keep] @ basis,
                            packets.stokes[keep], packets.replicate[keep]))


def _quality(table, replicates):
    if len(table) < MIN_EFFECTIVE:
        return 0., math.inf
    w = table[:, 1]
    effective = w.sum()**2 / np.dot(w, w)
    # Independent randomized Sobol replicates measure the uncertainty in the
    # quantity used by the geometry model, not just the number of survivors.
    y = table[:, 3]
    edges = np.linspace(y.min(), y.max(), 161)
    if edges[0] == edges[-1]:
        raise ValueError('The beam before M2 has no resolved vertical extent.')
    cdfs = []
    for i in range(replicates):
        mask = table[:, -1] == i
        counts = np.histogram(y[mask], edges, weights=w[mask])[0]
        if counts.sum() <= 0:
            return effective, math.inf
        cdfs.append(np.cumsum(counts)/counts.sum())
    return float(effective), float(np.std(cdfs, axis=0, ddof=1).max()/math.sqrt(replicates))


def _sample_band(engine, document, geometry, options, target, basis, bounds, count, index,
                 cache_dir, cancel):
    lo, hi = bounds
    def capture(element, packets):
        return _ray_table(packets, element['origin'], basis, engine._SR_E)

    def quiet(*_):
        cancel()

    parts = []
    total = 0
    while True:
        cancel()
        # Independent streams for each stratum and each additional batch.
        run = dict(options, point_samples=count, point_scramble=1+index*64+len(parts),
                   dipole_interval=(lo, hi))
        packets, _, _ = engine._heat_source(document, geometry, run, cancel, quiet)
        tab = engine._internal_transport(geometry, run, packets, target['index'], cache_dir,
                                         cancel, quiet, before_target=capture)
        del packets
        if not isinstance(tab, np.ndarray):
            tab = np.empty((0, 14))
        tab[:, 1] *= count
        parts.append(tab)
        total += count
        rays = np.concatenate(parts) if len(parts) > 1 else tab
        effective, se = _quality(rays, engine._HEAT_REPLICATES)
        if effective >= MIN_EFFECTIVE and se <= MAX_CDF_SE:
            rays[:, 1] /= total
            return rays, dict(samples=total, hits=len(rays), effective_rays=effective,
                              cdf_se=se, flux_ph_s=float(rays[:, 1].sum()),
                              energy_eV=float(np.average(rays[:, 0], weights=rays[:, 1])))
        if total >= MAX_SAMPLES:
            raise ValueError(f'Insufficient illumination before {target["name"]} at {lo:g}–{hi:g} eV '
                             f'after {total:,} rays ({len(rays):,} hits). Check the aperture and energy range.')
        count = min(total, MAX_SAMPLES-total)


def _summarize(path, rows, cancel):
    """Bound peak memory independently of the energy range."""
    total = sum(row['flux_ph_s'] for row in rows)
    first, second = np.zeros(2), np.zeros(2)
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    with np.load(path, allow_pickle=False) as archive:
        for i, row in enumerate(rows):
            cancel()
            rays = archive[f'band_{i}']
            xy, w = rays[:, 2:4], rays[:, 1]
            lower = np.minimum(lower, xy.min(axis=0))
            upper = np.maximum(upper, xy.max(axis=0))
            first += w @ xy
            second += w @ np.square(xy)
        centre = first/total
        rms = np.sqrt(np.maximum(0., second/total-centre**2))
        x, y = [np.linspace(a, b, 97) for a,b in zip(lower-centre, upper-centre)]
        edges = np.linspace(y[0], y[-1], 161)
        spatial = np.zeros((96,96))
        for i, row in enumerate(rows):
            cancel()
            rays = archive[f'band_{i}']
            xx, yy = (rays[:, 2:4]-centre).T
            w = rays[:, 1]
            spatial += np.histogram2d(yy, xx, (y,x), weights=w)[0]
            counts = np.histogram(yy, edges, weights=w)[0]
            row['cdf'] = np.r_[0., np.cumsum(counts)/counts.sum()].clip(0,1).tolist()
            row['cdf'][-1] = 1.
            row['rms_y_mm'] = float(np.sqrt(np.average((yy-np.average(yy,weights=w))**2, weights=w)))
    average = np.average([r['cdf'] for r in rows], axis=0, weights=[r['flux_ph_s'] for r in rows])
    return dict(y_mm=edges.tolist(), cdf=average.tolist(), centroid_mm=centre.tolist(),
                rms_x_mm=float(rms[0]), rms_y_mm=float(rms[1]), flux_ph_s=total,
                number_of_rays=sum(row['hits'] for row in rows),
                spatial=dict(x_edges_mm=x.tolist(), y_edges_mm=y.tolist(),
                             photon_fraction=(spatial/total).tolist()))


def trace(request, document, low, high, path, cancel, notify):
    from . import workbench_engine as engine
    edges = band_edges(low, high)
    cfg = request['config']
    # Use the fixed RML entrance plane. Neither the scanned c nor M2 / grating
    # tuning should affect upstream transport.
    defaults = engine.heatload_operating_defaults(document)
    opts = engine._heat_configuration(document, dict(cfg, energy_eV=defaults['energy_eV'],
        c_factor=defaults['c_factor'], sampling='Standard', harmonic=None), scan_ml=True)
    opts['point_optics'] = 'accurate'
    geometry, layout = engine._heat_geometry(document, opts['controls'], opts['energy_eV'],
        opts['c_factor'], False, [], cancel, notify, scan_ml=True, fixed_pgm=True)
    target = next((el for el in geometry if el['name']==request['premirror']), None)
    if target is None or target['index'] < 1:
        raise ValueError('Cannot locate the premirror entrance in the RML.')
    normal = np.asarray(layout['components'][target['index']]['incident_direction'], dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or abs(normal[1]) >= .999999:
        raise ValueError('No usable incident direction before the PGM.')
    horizontal = np.cross([0.,1.,0.], normal)
    horizontal /= np.linalg.norm(horizontal)
    basis = np.column_stack((horizontal, np.cross(normal, horizontal), normal))
    n = len(edges)-1
    count = min(MAX_SAMPLES, 2**math.ceil(math.log2(max(32768, cfg['rays_per_point']/n))))
    rows = []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.npz') as temp:
        tmp = Path(temp.name)
    try:
        with ZipFile(tmp, 'w', allowZip64=True) as archive:
            for i, bounds in enumerate(zip(edges[:-1], edges[1:])):
                notify(f'Dipole broadband · band {i+1}/{n} · {bounds[0]:.4g}–{bounds[1]:.4g} eV', i/n)
                table, row = _sample_band(engine, document, geometry, opts, target, basis, bounds,
                                          count, i, path.parent, cancel)
                with archive.open(f'band_{i}.npy', 'w') as stream:
                    np.lib.format.write_array(stream, table, allow_pickle=False)
                rows.append(row)
                del table
        profile = _summarize(tmp, rows, cancel)
        cancel()
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return dict(profile, model=MODEL, bands=rows, edges_eV=edges.tolist(),
                plane_origin_mm=target['origin'].tolist(), plane_basis=basis.tolist(),
                packet_file=path.name, packet_columns='energy_eV ph_s x_mm y_mm dx dy dz sx sy sz Q U V replicate',
                rml=document['summary']['filename'], rml_sha256=document['rml_sha256'],
                premirror=target['name'], aperture=opts['controls']['effective'].get('front_aperture'))


def transmission(profile, energies, low, high):
    """Interpolate normalized cumulative fractions, never absolute flux."""
    rows = profile['bands']
    knots = np.array([row['energy_eV'] for row in rows])
    edges = profile['y_mm']
    out = np.empty_like(low, dtype=float)
    for j, energy in enumerate(energies):
        k = np.searchsorted(knots, energy)
        def accepted(row):
            return np.interp(high[:, j], edges, row['cdf']) - np.interp(low[:, j], edges, row['cdf'])
        if k == 0 or k == len(rows):
            out[:, j] = accepted(rows[0 if k == 0 else -1])
        else:
            t = (energy-knots[k-1])/(knots[k]-knots[k-1])
            out[:, j] = (1-t)*accepted(rows[k-1])+t*accepted(rows[k])
    return np.clip(out,0.,1.)
