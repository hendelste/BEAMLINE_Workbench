"""Verify that the packaged runtime can initialize and calculate in isolation."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


def smoke_test(exe, stage, commit):
    scratch = stage / 'smoke'
    scratch.mkdir()
    exe = Path(shutil.copyfile(exe, scratch / exe.name))
    data = scratch / 'BEAMLINE_Workbench_data'
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'TCL_LIBRARY', 'TK_LIBRARY',
                'MPLCONFIGDIR', 'MPLBACKEND', 'BEAMLINE_WORKBENCH_SETTINGS',
                'BEAMLINE_WORKBENCH_PORTABLE_DATA'):
        env.pop(key, None)
    system = Path(os.environ['SystemRoot'])
    env.update(PATH=f'{system / "System32"};{system}', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(*args):
        with subprocess.Popen([str(exe), *map(str, args)], cwd=scratch, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW) as child:
            try:
                output, _ = child.communicate(timeout=180)
            except subprocess.TimeoutExpired as error:
                subprocess.run(['taskkill', '/pid', str(child.pid), '/t', '/f'],
                               capture_output=True, timeout=15, check=False)
                raise RuntimeError(f'The packaged command {args[0]} timed out.') from error
            if child.returncode or 'Traceback (most recent call last)' in output:
                raise RuntimeError(f'The packaged command {args[0]} failed.\n{output}')
            return output

    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    require(run('--version').startswith('BEAMLINE Workbench '), 'The executable did not report its version.')
    notices = (data / 'licenses' / 'BUILD.txt').read_text(encoding='utf-8').splitlines()
    require(f'Source: {commit}' in notices, 'The packaged source revision does not match the checkout.')
    for directory in ('results', 'beamline_results'):
        require(not (data / directory).exists(), f'Unexpected results directory on first launch: {directory}')
    print(run('--portable-check-tk').strip())
    print(run('--portable-check-misalignment').strip())

    def calculate(name, beamline, **options):
        destination = scratch / name
        destination.mkdir()
        rml = data / 'files' / beamline
        config = dict(mode='PRECISION', rml_path=str(rml), output_dir=str(destination / 'cache'),
                      optics_mode='fast', rays_per_point=8192, adaptive_rays=False,
                      max_ray_processes=2, ray_threads_per_worker=1,
                      energy_min_ev=270, energy_max_ev=300, energy_step_ev=15, c_values=[2.5])
        request = destination / 'request.json'
        request.write_text(json.dumps(dict(config=config, engine='Internal (spectral)',
                                           result_dir=str(destination), **options)), encoding='utf-8')
        output = run('--worker', request)
        prefix = '@@BEAMLINE_EVENT@@'
        events = [json.loads(line[len(prefix):]) for line in output.splitlines() if line.startswith(prefix)]
        result = next((event['result_path'] for event in events if event['type'] == 'finished'), None)
        require(result is not None, f'The calculation did not save a result.\n{output}')
        return result, events

    result, events = calculate('scan', 'rml/Section_03/ELISA_LB_SH.rml')
    with np.load(result, allow_pickle=False) as archive:
        require(archive['exact_mask'].sum() == 3, 'Expected exactly three traced energy points.')
    require(any(event.get('pool_size') == 2 for event in events), 'The scan did not start two workers.')
    print('Internal spectral scan finished with two workers.')
    design = scratch / 'design'
    design.mkdir()
    request = design / 'request.json'
    request.write_text(json.dumps(dict(parameters={}, optics_source='Geometry only', grid_detail='Quick',
                                      scan_grid=dict(energy_eV=[400., 425., 450.], c=[2., 2.25, 2.5]))),
                       encoding='utf-8')
    run('--pgm-worker', request)
    require((design / 'results.npz').is_file(), 'The packaged MonoDesign worker did not save its map.')
    print(run('--portable-check-desktop', result, design).strip())

    sotexs = 'rml/Section_04/sotexs_1200_Pt_Az_270_SH.rml'
    document = json.loads(run('--inspect', data / 'files' / sotexs))
    m2 = next(index for index, optic in enumerate(document['components']) if optic['name'] == 'Premirror M2')
    result, _ = calculate('thermal', sotexs, point=dict(energy=425., cff=2.25),
                          thermal_effects=dict(temperature=20., elements=[m2], sampling='Quick'))
    with np.load(result, allow_pickle=False) as archive:
        point = json.loads(archive['document_json'].item())['metadata']['experiment_point']
    require(point['thermal']['elements'][0]['peak_temperature_c'] > 20., 'The FEM did not heat M2.')
    require({'Without Heatload', 'With Heatload'} <= point['metrics'].keys(), 'The comparison is incomplete.')
    print('Heatload, cooling FEM and paired ray traces completed.')
