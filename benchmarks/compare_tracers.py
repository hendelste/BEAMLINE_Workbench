"""Reproducible point comparisons. Run --help for controlled cold/warm trials."""
import argparse
import copy
import hashlib
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np


def json_safe(value):
    if isinstance(value,dict):
        return {key:json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def prepare(case, directory):
    original = Path(case['input']) if case.get('scan_config') else files('beamline_workbench').joinpath('resources','files',case['input'])
    raw = original.read_bytes()
    root = ET.fromstring(raw)
    if 'elements' in case:
        from beamline_core.workbench_engine import build_beamline_layout
        from beamline_workbench.api import inspect_rml
        layout = build_beamline_layout(inspect_rml(original))
        last = next(item for item in layout['components'] if item['name']==case['elements'][-1])
        direction = np.asarray(last['exit_direction'],dtype=float)
        position = np.asarray(last['hit_mm'],dtype=float)+1000*direction
        x = np.cross([0.,1.,0.],direction); x /= np.linalg.norm(x)
        y = np.cross(direction,x)
        beamline = root.find('beamline')
        detector = copy.deepcopy(beamline.findall('object')[-1])
        detector.set('name','DetectorAtFocus')
        detector.find("param[@id='distanceImagePlane']").text = '1000'
        for item in list(beamline):
            if item.get('name') not in case['elements']:
                beamline.remove(item)
        for key,vector in [('worldPosition',position),('worldXdirection',x),('worldYdirection',y),('worldZdirection',direction)]:
            parameter=detector.find(f"param[@id='{key}']")
            for axis,value in zip('xyz',vector):
                parameter.find(axis).text=format(float(value),'.17g')
        if case['id']=='plane_mirror':
            mirror=beamline.find("object[@name='Premirror M2']")
            mirror.find("param[@id='systemMount']").text='0'
        beamline.append(detector)
    path = directory/(case['id']+'.rml')
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
    return path, hashlib.sha256(raw).hexdigest()


def trial(spec):
    from beamline_core.tracing import TraceRequest
    from beamline_workbench.api import default_config, inspect_rml, trace_point
    from beamline_core import workbench_engine as core
    core.STARTUP_TIMEOUT_S = 20
    core.COMMAND_TIMEOUT_S = 30
    core.TRACE_TIMEOUT_S = 120
    core.EXPORT_TIMEOUT_S = 60
    config = dict(spec['scan_config']) if spec.get('scan_config') else default_config()
    config.update(output_dir=spec['cache'], ray_executable=spec['ray'], max_ray_processes=1, ray_threads_per_worker=1)
    document = inspect_rml(spec['rml'])
    target = document['components'][-1]['name']
    q = TraceRequest(Path(spec['rml']),spec['energy_ev'],spec['rays'],(target,),
        harmonic=spec.get('harmonic'),replicate=spec['replicate'],
        parameters={'c_factor':spec['cff']},optics={'optics_mode':spec['optics_mode']})
    stop = threading.Event()
    memory = {'peak_rss_bytes':None,'memory_errors':[]}
    def monitor():
        import psutil
        while not stop.is_set():
            try:
                parent = psutil.Process()
                processes = [parent,*parent.children(recursive=True)]
                total = sum(p.memory_info().rss for p in processes if p.is_running())
                memory['peak_rss_bytes'] = max(total,memory['peak_rss_bytes'] or 0)
            except psutil.NoSuchProcess:
                pass
            except (psutil.Error,OSError) as error:
                if not memory['memory_errors']:
                    memory['memory_errors'].append(str(error))
            stop.wait(.02)
    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    try:
        if spec.get('scan_config'):
            from beamline_workbench.api import run_scan,save_result
            config.update(rml_path=spec['rml'],rays_per_point=spec['rays'])
            bundle=run_scan(config,engine=spec['engine'])
            saved=save_result(bundle,Path(spec['arrays']).with_suffix(''))
            return dict(status='ok',kind='scan',result_bundle=str(saved),
                metrics={},timings={'total':bundle['metadata']['backend']['total_seconds']},
                backend=bundle['metadata']['backend'],**memory)
        result = trace_point(q,config,engine=spec['engine'])[target]
        np.savez_compressed(spec['arrays'],xy_mm=result.positions_mm,energy_ev=result.energies_ev,
                            statistical_weight=result.statistical_weights,photon_weight=result.photon_weights_per_s)
        return dict(status='ok',metrics=result.metrics,timings=result.timings,backend=result.backend,
                    emitted_count=result.emitted_count,surviving_count=result.surviving_count,
                    frame=result.frame,**memory)
    finally:
        stop.set(); thread.join()


def evaluate(rows, policy):
    from scipy.stats import t
    groups = {}
    for row in rows:
        if row['status']=='ok' and row.get('kind')!='scan':
            groups.setdefault((row['case'],row['cache_condition'],row['rays']),{}).setdefault(row['engine'],[]).append(row)
    comparisons = []
    for (case,condition,rays),engines in groups.items():
        for a,b in (('rayui','raypyng'),('internal','rayui'),('internal','raypyng')):
            if a not in engines or b not in engines:
                continue
            for metric in ('source_flux','beamline_flux','transmission_percent','centroid_x_um','centroid_y_um',
                           'rms_x_um','rms_y_um','spot_hor_um','spot_ver_um','resolving_power'):
                samples = [[r['metrics'].get(metric) for r in engines[k]] for k in (a,b)]
                samples = [[v for v in sample if v is not None and math.isfinite(v)] for sample in samples]
                n,m = map(len,samples)
                if min(n,m)<2:
                    comparisons.append(dict(case=case,condition=condition,rays=rays,a=a,b=b,metric=metric,status='insufficient samples'))
                    continue
                means = [statistics.mean(s) for s in samples]
                variance = [statistics.variance(s)/len(s) for s in samples]
                se = math.sqrt(sum(variance))
                df = sum(variance)**2/sum(v*v/(count-1) for v,count in zip(variance,(n,m))) if se else min(n,m)-1
                margin = float(t.ppf((1+policy['confidence'])/2,df))*se
                tolerances=engines[a][0].get('tolerances',{})
                tolerance = tolerances.get('centroid_um',policy['centroid_tolerance_um']) if metric.startswith('centroid') else tolerances.get('relative',policy['relative_tolerance'])*max(map(abs,means))
                delta = means[1]-means[0]
                comparisons.append(dict(case=case,condition=condition,rays=rays,a=a,b=b,metric=metric,
                    mean_a=means[0],mean_b=means[1],delta=delta,confidence_margin=margin,tolerance=tolerance,
                    status=('within criterion' if abs(delta)+margin<=tolerance else
                            'investigate' if abs(delta)-margin>tolerance else 'inconclusive')))
    return comparisons


def bounded_trial(command, env, timeout=240):
    """Keep ancestry identities while the trial and external children are alive."""
    from beamline_core.workbench_engine import _RayBackgroundProtocolClient
    owner = _RayBackgroundProtocolClient(Path(command[0]))
    process = subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    owner.process = process
    deadline = time.monotonic()+timeout
    try:
        while True:
            owner._remember_owned_processes()
            try:
                stdout,stderr = process.communicate(timeout=min(.2,max(.001,deadline-time.monotonic())))
                return stdout,stderr
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise
    finally:
        # Also clean up descendants if a trial crashed before its adapter closed.
        owner._finish_owned_processes()
        process.wait(timeout=10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('build/tracer-comparison'))
    p.add_argument('--ray',default='rayui-background')
    p.add_argument('--engines',nargs='+',choices=['internal','rayui','raypyng'],default=['internal','rayui','raypyng'])
    p.add_argument('--cases',nargs='+')
    p.add_argument('--scan-config',type=Path,help='Benchmark complete scans from this config instead of point fixtures')
    p.add_argument('--rays',type=int,nargs='+',default=[16384,65536])
    p.add_argument('--repetitions',type=int,default=5)
    p.add_argument('--report-only',action='store_true',help='Re-evaluate saved measurements without tracing')
    p.add_argument('--trial',type=Path,help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.trial:
        try:
            result = trial(json.loads(args.trial.read_text()))
        except Exception as error:
            result = dict(status='error',error=f'{type(error).__name__}: {error}')
        print('COMPARISON_RESULT '+json.dumps(json_safe(result),allow_nan=False))
        return 0
    if args.repetitions<2 or min(args.rays)<8:
        p.error('Use at least two repetitions and eight rays.')
    args.output = args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    manifest_path = Path(__file__).with_name('tracing_cases.json')
    manifest = json.loads(manifest_path.read_text())
    selected = [c for c in manifest['cases'] if not args.cases or c['id'] in args.cases]
    if args.cases and set(args.cases)-{c['id'] for c in selected}:
        p.error('Unknown case identifier.')
    if args.scan_config:
        from beamline_workbench.api import load_config
        scan_config=load_config(args.scan_config)
        selected=[dict(id='scan',input=str(Path(scan_config['rml_path']).expanduser().resolve()),
            scan_config=scan_config,energy_ev=scan_config['energy_min_ev'],cff=scan_config['c_values'][0],group='scan')]
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows = json.loads((args.output/'measurements.json').read_text()) if args.report_only else []
    for case in ([] if args.report_only else selected):
        rml,original_sha = prepare(case,args.output)
        for backend in args.engines:
            for rays in args.rays:
                for condition in ('cold','warm'):
                    for repeat in range(args.repetitions):
                        cache = args.output/'cache'/case['id']/backend/str(rays)
                        cache = cache/(str(repeat) if condition=='cold' else '0')
                        cache.mkdir(parents=True,exist_ok=True)
                        name = f"{case['id']}-{backend}-{rays}-{condition}-{repeat}"
                        spec = dict(case,rml=str(rml),engine=backend,rays=rays,replicate=repeat,
                            ray=args.ray,cache=str(cache),optics_mode='accurate' if case['group']=='efficiency' else 'fast',
                            arrays=str(args.output/(name+'.npz')))
                        request = args.output/(name+'.json'); request.write_text(json.dumps(spec,indent=2))
                        started = time.perf_counter()
                        try:
                            stdout,stderr = bounded_trial([sys.executable,str(Path(__file__).resolve()),'--trial',str(request)],env)
                            (args.output/(name+'.log')).write_text(stdout+'\n'+stderr)
                            payload = next((line[len('COMPARISON_RESULT '):] for line in stdout.splitlines()
                                            if line.startswith('COMPARISON_RESULT ')),None)
                            result = json.loads(payload) if payload else dict(status='error',error='Trial process produced no result; see log.')
                        except subprocess.TimeoutExpired:
                            # Trial supervisor remains bounded; normal command timeouts are shorter.
                            result = dict(status='error',error='Trial exceeded outer deadline; investigate process cleanup.')
                        row = dict(case=case['id'],engine=backend,rays=rays,cache_condition=condition,
                            replicate=repeat,tolerances=case.get('tolerances',{}),input_sha256=hashlib.sha256(rml.read_bytes()).hexdigest(),
                            original_sha256=original_sha,wall_seconds=time.perf_counter()-started,**result)
                        rows.append(row)
                        (args.output/'measurements.json').write_text(json.dumps(json_safe(rows),indent=2,allow_nan=False))
                        print(name+': '+result['status'],flush=True)
    comparisons = evaluate(rows,manifest['policy'])
    analytical = []
    for row in rows:
        if row['status']!='ok' or row.get('kind')=='scan':
            continue
        metric = row['metrics']
        source,flux = metric['source_flux'],metric['beamline_flux']
        valid = math.isfinite(source) and math.isfinite(flux) and 0 <= flux <= source*(1+manifest['policy']['normalization_relative_tolerance'])
        analytical.append(dict(case=row['case'],engine=row['engine'],check='flux conservation',passed=valid))
        if row['case']=='propagation':
            analytical.append(dict(case=row['case'],engine=row['engine'],check='unclipped propagation transmission',
                passed=abs(metric['transmission_percent']-100)<=100*manifest['policy']['normalization_relative_tolerance']))
    from importlib.metadata import version,PackageNotFoundError
    from beamline_core.ray_paths import resolve_rayui_executable
    try:
        ray_binary=resolve_rayui_executable(args.ray)
        ray_identity=dict(path=str(ray_binary),sha256=hashlib.sha256(ray_binary.read_bytes()).hexdigest(),
                          version='Not reported by the background protocol; identified by executable SHA-256')
    except (OSError,ValueError):
        ray_identity=None
    report = dict(rayui=ray_identity,platform=platform.platform(),python=sys.version,processor=platform.processor(),
        cpu_count=os.cpu_count(),versions={k:version(k) for k in ('beamline-workbench','numpy','scipy')},
        workers=1,threads=1,seed=None,policy=manifest['policy'],measurements=rows,comparisons=comparisons,analytical_checks=analytical,
        limitations=['Cold/warm refers to Workbench cache directories; OS filesystem cache is uncontrolled.',
          'Each point starts a fresh RAY process. --scan-config measures the full scheduler and saves complete result bundles.',
          'Internal repetitions use independent Sobol scrambles. RAY source seeds are not set; independence depends on RAY.',
          'Warm trials reuse the first cold trial cache directory; RAY processes are restarted for every trial.',
          'Directions and longitudinal focus are not exported by the transverse footprint interface.',
          'Analytical optical validation and cross-platform external runs must be reviewed separately.'])
    try:
        report['versions']['raypyng']=version('raypyng')
    except PackageNotFoundError:
        report['versions']['raypyng']=None
    (args.output/'report.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False))
    errors = [r for r in rows if r['status']!='ok']
    lines = ['# Tracer comparison','',f"Successful trials: {len(rows)-len(errors)}/{len(rows)}.",
        '',f"Platform: {report['platform']}. Python: {platform.python_version()}.",'',
        '| Case | Backend | Rays | Cache | Total seconds | Peak RSS MiB | Status |',
        '|---|---|---:|---|---:|---:|---|']
    for r in rows:
        rss = r.get('peak_rss_bytes')
        lines.append(f"| {r['case']} | {r['engine']} | {r['rays']} | {r['cache_condition']} | {r['wall_seconds']:.3f} | {rss/2**20 if rss else 'unavailable'} | {r['status']} |")
    lines += ['','## Analytical checks','',f"{sum(c['passed'] for c in analytical)}/{len(analytical)} conservation and unclipped-propagation checks passed.",'','## Differences','']
    for c in comparisons:
        if c['status']!='within criterion':
            lines.append(f"- {c['case']} {c['a']} / {c['b']} {c['metric']}: {c['status']}.")
    for r in errors:
        lines.append(f"- {r['case']} / {r['engine']}: {r['error']}")
    lines += ['','## Limitations','',*[f'- {s}' for s in report['limitations']]]
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    return 1 if errors or any(c['status']=='investigate' for c in comparisons) or any(not c['passed'] for c in analytical) else 0


if __name__=='__main__':
    raise SystemExit(main())
