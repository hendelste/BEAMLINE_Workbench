"""Repeatable Workbench smoke tests and a cold-cache RayUI worker comparison."""
import argparse
from pathlib import Path
import json
import os
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

import beamline_workbench as workbench


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'beamline_workbench.py'
DIPOLE = ROOT / 'files' / 'rml/Section_03/ELISA_LB_SH.rml'
DCM = ROOT / 'files' / 'rml/Section_12' / 'U17-DCM-CAT.rml'
OPTICS = ROOT / 'files' / 'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml'


def run_worker(arguments, timeout, cancel=None, extra_env=None):
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    env.update(extra_env or {})
    with subprocess.Popen([sys.executable, str(ENTRY), *map(str,arguments)], cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace') as child:
        start = time.perf_counter()
        try:
            output, _ = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if cancel is not None:
                cancel.touch()
            try:
                output, _ = child.communicate(timeout=15 if cancel is not None else 0)
            except subprocess.TimeoutExpired:
                import psutil
                try:
                    owned = psutil.Process(child.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    owned = []
                for process in reversed(owned):
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
                child.kill()
                output, _ = child.communicate()
            raise RuntimeError(f'Worker timed out after {timeout:g} s.\n{output[-5000:]}') from None
        seconds = time.perf_counter()-start
        if child.returncode:
            raise RuntimeError(f'Worker exit {child.returncode}:\n{output[-5000:]}')
    events = [json.loads(line[len(workbench.EVENT_PREFIX):]) for line in output.splitlines()
              if line.startswith(workbench.EVENT_PREFIX)]
    return seconds, events, output


def trace(settings, engine, folder, timeout):
    folder.mkdir()
    request = folder/'request.json'
    cancel = folder/'cancel.requested'
    cache = folder/'cache'
    cfg = dict(settings, output_dir=str(cache))
    request.write_text(json.dumps(dict(config=cfg, engine=engine, result_dir=str(folder),
                                      cancel_file=str(cancel))),encoding='utf-8')
    seconds, events, _ = run_worker(('--worker', request),timeout,cancel)
    finished = next(event for event in reversed(events) if event['type']=='finished')
    result = workbench.load_result(finished['result_path'])
    if not result['exact_mask'].any():
        raise RuntimeError('No exact traces in result.')
    return seconds, result


def smoke(root, launcher, timeout, gui, cooling):
    inputs = root/'inputs'
    shutil.copytree(ROOT/'files',inputs)
    single = dict(mode='PRECISION', energy_min_ev=400, energy_max_ev=400, energy_step_ev=10,
                  c_values=[2.5], rays_per_point=10000, adaptive_rays=False, max_ray_processes=1,
                  ray_threads_per_worker=1, rml_path=str(inputs/DIPOLE.relative_to(ROOT/'files')),
                  output_dir=str(root/'gui-output'))
    seconds, internal = trace(single, workbench._SCAN_INTERNAL, root/'internal', timeout)
    print(f'Internal dipole scan: {seconds:.2f} s, reopened {internal["exact_mask"].sum()} exact point',flush=True)
    source_request = root/'source.json'
    source_cancel = root/'source.cancel'
    source_request.write_text(json.dumps(dict(config={'rml_path':str(DIPOLE)}, model='detailed',
        energy_eV=400, harmonic=1, grid_size=121, current_mA=300, cancel_file=str(source_cancel),
        tuning_cache_directory=str(root/'tuning'))))
    source_output = root/'source.npz'
    run_worker(('--source-trace', source_request, source_output),timeout,source_cancel)
    with np.load(source_output,allow_pickle=False) as archive:
        if not archive.files:
            raise RuntimeError('Empty Source result.')
    print('Detailed Source calculated and reopened',flush=True)
    heat_request = root/'heat.json'
    heat_cancel = root/'heat.cancel'
    heat_request.write_text(json.dumps(dict(rml_path=str(OPTICS), reuse_cache=True,
        rcwa_cache=str(root/'rcwa'), cancel_file=str(heat_cancel),
        options=dict(energy_eV='425', c_factor='2.25', current_mA='300', harmonic='1',
                     front_width_mm='5', front_height_mm='5', sampling='Standard'))))
    heat_output = root/'heat.npz'
    seconds, cold_events, _ = run_worker(('--heatload', heat_request, heat_output),timeout,heat_cancel)
    cached, warm_events, _ = run_worker(('--heatload', heat_request, heat_output),timeout,heat_cancel)
    for events, expected in ((cold_events, False), (warm_events, True)):
        finished = next((event for event in events if event['type']=='heatload_finished'), {})
        if finished.get('cache_reused') is not expected:
            raise RuntimeError(f'Heatload reported an unexpected cache status: {finished}')
    heat = workbench.load_heatload_result(heat_output)
    print(f'Heatload: {seconds:.2f} s cold, {cached:.2f} s with cache',flush=True)
    if cooling:
        item = next(item for item in heat['maps'] if item['element']['kind']=='mirror'
                    and 'absorbed' in item.get('watts',{}))
        workbench._cooling_fem(item, 20.)
        print('Cooling FEM calculated',flush=True)
    if launcher:
        _, _, probe = run_worker(('--check-ray', launcher, '--output', root/'launcher'),timeout)
        print(probe.strip(),flush=True)
        for label, config in (
                ('dipole',single),
                ('dcm',dict(single,rml_path=str(inputs/DCM.relative_to(ROOT/'files')),energy_min_ev=2000,energy_max_ev=4000,
                            energy_step_ev=1000,harmonics=[1,3,5,7]))):
            seconds, result = trace(dict(config,ray_executable=launcher),workbench._SCAN_RAY,
                                    root/label,timeout)
            print(f'RayUI {label}: {seconds:.2f} s, {result["exact_mask"].sum()} exact points; '
                  f'harmonics {result["harmonic"].tolist()}',flush=True)
    if gui:
        import tkinter as tk
        os.environ['XDG_CONFIG_HOME'] = str(root/'xdg')
        os.environ['LOCALAPPDATA'] = str(root/'appdata')
        os.environ['BEAMLINE_WORKBENCH_SETTINGS'] = str(root/'settings.json')
        window = tk.Tk()
        window.withdraw()
        app = workbench.BeamlineWorkbench(window, initial_config=single)
        try:
            window.update_idletasks()
        finally:
            app.close()
        print('Tk workbench opened successfully',flush=True)


def benchmark(root, launcher, config_path, repeats, timeout):
    cfg = workbench.load_config(config_path)
    cfg['ray_executable'] = launcher
    rml = Path(cfg['rml_path']).expanduser()
    if not rml.is_absolute():
        cfg['rml_path'] = str(Path(config_path).resolve().parent / rml)
    durations = {0:[],8:[]}
    expected = None
    for iteration in range(repeats):
        for workers in ((8,0) if iteration%2==0 else (0,8)):
            seconds, result = trace(dict(cfg,max_ray_processes=workers),workbench._SCAN_RAY,
                                    root/f'round{iteration+1}-workers{workers}',timeout)
            coordinates = (result['energies'], result['c_values'], result['harmonic'])
            if expected is None:
                expected = coordinates
            else:
                for actual, baseline in zip(coordinates,expected):
                    np.testing.assert_array_equal(actual,baseline)
            exact = int(result['exact_mask'].sum())
            durations[workers].append(seconds)
            auto = result['metadata'].get('execution_runtime',{}).get('latest',{}).get('throughput') or {}
            print(f'Round {iteration+1}: {"Auto" if not workers else "8 workers"} '
                  f'{seconds:.2f} s, {exact} exact grid points; Auto comparison {auto.get("last_comparison")}',flush=True)
    print(f'Median wall time: Auto {median(durations[0]):.2f} s | fixed 8 {median(durations[8]):.2f} s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ray', help='Installed RayUI launcher, not the installer')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--cooling', action='store_true')
    parser.add_argument('--benchmark-config', type=Path)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=180)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error('Use at least one repeat and a positive timeout.')
    if args.benchmark_config and not args.ray:
        parser.error('--benchmark-config requires --ray.')
    launcher = str(workbench.resolve_rayui_executable(args.ray)) if args.ray else None
    with tempfile.TemporaryDirectory(prefix='beamline-validation-') as name:
        if args.benchmark_config:
            benchmark(Path(name),launcher,args.benchmark_config,args.repeats,args.timeout)
        else:
            smoke(Path(name),launcher,args.timeout,args.gui,args.cooling)


if __name__ == '__main__':
    main()
