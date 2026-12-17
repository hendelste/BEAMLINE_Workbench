"""Supported backend API. No desktop imports or implicit calculation startup.

``run_scan`` defaults to the existing RAY-UI workflow. The internal tracer
needs no external executable; the optional RayPyNG adapter also requires RAY-UI.
Use separate processes for concurrent scans. Result bundles and configuration
schemas are the same as those used by the desktop application.
"""
from copy import deepcopy

from beamline_core.configuration import load_config, save_config, validate_config
from beamline_core.results import load_result, save_result
from beamline_core.rml import inspect_rml

__all__ = ['default_config', 'load_config', 'save_config', 'validate_config',
           'inspect_rml', 'load_result', 'save_result', 'plan_scan', 'run_scan', 'trace_point']


def default_config():
    from beamline_core.configuration import DEFAULT_CONFIG
    return deepcopy(DEFAULT_CONFIG)


def _engine_label(engine):
    from beamline_core.workbench_engine import _SCAN_INTERNAL, _SCAN_RAY
    if engine not in ('rayui', 'internal', 'raypyng'):
        raise ValueError("engine must be 'rayui', 'internal', or 'raypyng'")
    if engine == 'raypyng':
        from beamline_core.tracing import require_raypyng
        require_raypyng()
    return _SCAN_INTERNAL if engine == 'internal' else _SCAN_RAY


def plan_scan(config, *, engine='rayui'):
    from beamline_core.workbench_engine import scan_preflight
    label = _engine_label(engine)
    plan = scan_preflight(config, label, backend=engine)
    from beamline_core.tracing import backend_identity
    plan['backend'] = backend_identity(engine)
    return plan


def run_scan(config, event_callback=None, cancel_file=None, preview_callback=None, *, engine='rayui'):
    """Run a scan with an explicit optional backend; default behavior is unchanged.

    RayPyNG requires the pinned optional extra, Python 3.12+, and external RAY-UI.
    Use separate processes for concurrent calls. Callbacks retain desktop semantics.
    """
    import time
    from beamline_core import workbench_engine as core
    from beamline_core.tracing import backend_identity
    label = _engine_label(engine)
    for name, callback in (('event_callback',event_callback),('preview_callback',preview_callback)):
        if callback is not None and not callable(callback):
            raise TypeError(name+' must be callable or None.')
    started = time.perf_counter()
    if engine == 'internal':
        cfg = validate_config(config, require_files=False)
        if not core._RUN_LOCK.acquire(blocking=False):
            raise RuntimeError('Another scan is running in this interpreter. Use separate worker processes.')
        previous = core._EVENT_CALLBACK, core._CANCEL_FILE
        try:
            request = dict(engine=label, cancel_file=str(cancel_file) if cancel_file else None)
            bundle = core._engine_scan(request,cfg,event_callback or (lambda event: None),
                                       preview_callback or (lambda bundle: None))
        finally:
            core._EVENT_CALLBACK, core._CANCEL_FILE = previous
            core._RUN_LOCK.release()
    else:
        bundle = core.run_scan(config,event_callback=event_callback,cancel_file=cancel_file,
                               preview_callback=preview_callback,engine=engine)
    metadata = bundle['metadata']
    metadata['backend'] = backend_identity(engine)
    metadata['backend']['total_seconds'] = time.perf_counter()-started
    metadata['backend']['rayui'] = None if engine == 'internal' else core._file_fingerprint(metadata.get('config',config).get('ray_executable',default_config()['ray_executable']))
    metadata['backend']['units'] = dict(length='mm',energy='eV',flux=metadata.get('flux_units'),
                                       frame='RML element local frames')
    return bundle


def trace_point(request, config=None, *, engine='rayui', cancel_file=None):
    """Return normalized transverse ray tables at requested RML planes.

    The common comparison band is 0.1% full width. Directions are unavailable
    in this footprint interface and are returned as None. No random-seed setter
    is supported by all three backends; explicit seeds are rejected.
    """
    import time
    import numpy as np
    from pathlib import Path
    from beamline_core import workbench_engine as core
    from beamline_core.tracing import TraceRequest, TraceResult, backend_identity, validate_harmonic
    if not isinstance(request,TraceRequest):
        raise TypeError('request must be a TraceRequest.')
    _engine_label(engine)
    if request.seed is not None:
        raise ValueError('Explicit seeds are unsupported by the common tracing interface.')
    if request.bandwidth_ev is not None and not np.isclose(request.bandwidth_ev,.001*request.energy_ev):
        raise ValueError('The comparison interface supports a 0.1% full source band.')
    if set(request.parameters)-{'c_factor'} or set(request.optics)-{'optics_mode'}:
        raise ValueError('Supported overrides are c_factor and optics_mode.')
    cfg = default_config() if config is None else deepcopy(config)
    cfg.update(rml_path=str(request.rml_path),rays_per_point=request.ray_count,adaptive_rays=False)
    cfg.update(request.optics)
    document = inspect_rml(request.rml_path)
    validate_harmonic(document['source']['type'],request.harmonic)
    cfg = validate_config(cfg,require_files=engine!='internal')
    cfg['_trace_replicate'] = request.replicate
    names = [item['name'] for item in document['components']]
    for name in request.observation_planes:
        if name not in names:
            raise ValueError('Unknown observation plane: '+name)
    if not core._RUN_LOCK.acquire(blocking=False):
        raise RuntimeError('Another scan is running in this interpreter. Use separate worker processes.')
    previous = core._TRACE_BACKEND,core._CANCEL_FILE,core._EVENT_CALLBACK
    try:
        core._TRACE_BACKEND = engine
        core._CANCEL_FILE = Path(cancel_file) if cancel_file else None
        core._EVENT_CALLBACK = None
        core._apply_config(cfg)
        Path(cfg['output_dir']).mkdir(parents=True,exist_ok=True)
        results = {}
        for name in request.observation_planes:
            core._check_cancelled()
            started = time.perf_counter()
            timings = {}
            cff = request.parameters.get('c_factor',cfg['c_values'][0])
            if engine == 'internal':
                hits, metrics, statistics = core._internal_sample_passes(document,cfg,request.energy_ev,
                    cff,request.harmonic,names.index(name),core._check_cancelled)
                flux = metrics['source_flux']
                emitted = statistics['actual_number_rays']
                timings['transport_and_analysis'] = time.perf_counter()-started
            else:
                hits, flux = core._native_point(document,cfg,request.energy_ev,cff,request.harmonic,name,timings=timings)
                metrics = core._point_metrics(hits,flux,request.energy_ev,core._RUN_DIODE_DATA)
                emitted = request.ray_count
            weights = hits[:,3]*emitted/flux if flux > 0 else np.zeros(len(hits))
            timings['total'] = time.perf_counter()-started
            results[name] = TraceResult(hits[:,:2],None,hits[:,2],weights,emitted,
                'RML element local transverse XY: '+name,backend_identity(engine),timings=timings,metrics=metrics,
                photon_weights_per_s=hits[:,3],source_flux_per_s=flux)
        return results
    finally:
        core._TRACE_BACKEND,core._CANCEL_FILE,core._EVENT_CALLBACK = previous
        core._RUN_LOCK.release()
