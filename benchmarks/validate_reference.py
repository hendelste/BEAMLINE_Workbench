"""Capture once on the reference commit; compare after every backend stage."""
import argparse
import hashlib
import json
import platform
import tempfile
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy
from beamline_core.pgm import grating_grazing_angles
from beamline_core.rcwa import solve_modal_rcwa
from beamline_core.source_physics import _sr_dipole_vertical_profile
from beamline_core.thermal_materials import _silicon_expansion_coefficient, _silicon_young_100
from beamline_core.rml import inspect_rml


def calculate():
    orders = np.arange(-2, 3)
    harmonics = np.arange(-4, 5)
    fill = .71 * np.sinc(.71 * harmonics) * np.exp(.9j * np.pi * harmonics)
    vacuum = (harmonics == 0).astype(complex)
    empty = np.zeros_like(vacuum)
    mesh = dict(orders=orders, difference=orders[:, None]-orders[None, :]+4,
                thickness_nm=np.array([2.4, 4.3, 5.2]), materials=('vacuum', 'C', 'Si'),
                substrate=2, fractions=np.stack((np.stack((vacuum-fill, fill, empty)),
                np.stack((empty, empty, vacuum)), np.stack((vacuum-fill, fill, empty)))),
                uniform_material=np.array([-1, 2, -1]))
    values = {'pgm': np.asarray(grating_grazing_angles(np.array([.0001, .001, .01]), 2.25)),
              'source': np.asarray(_sr_dipole_vertical_profile(np.linspace(-2, 2, 9), .5)),
              'thermal': np.array([[_silicon_expansion_coefficient(t), _silicon_young_100(t)] for t in (-100., 0., 100.)])}
    for energy in (500., 3000.):
        values[f'rcwa_{energy:g}'] = np.asarray(solve_modal_rcwa(SimpleNamespace(period_nm=416.67), mesh,
            energy, 1.96, [1., .9998+.00004j, .9997+.00008j], with_substrate_flux=True))
    from beamline_core.source_physics import calculate_source_radiation
    from beamline_core.workbench_engine import capture_internal_sideview
    rml = Path(__file__).resolve().parents[1] / 'files' / 'rml/Section_03/ELISA_LB_SH.rml'
    document = inspect_rml(rml)
    source = calculate_source_radiation(document, energy_ev=500., harmonic=None, grid_size=121)
    values['source_map'] = source['density'][::20, ::20]
    values['source_spectrum'] = source['spectrum'][::15]
    with tempfile.TemporaryDirectory() as directory:
        trace = capture_internal_sideview(dict(rml_path=str(rml), output_dir=directory,
            optics_mode='fast', ray_executable=str(Path(directory)/'missing-rayui')),
            500., 2.25, 4096, Path(directory)/'trace.json')
    values['trace_centers'] = np.asarray([segment['centers_mm'][-1] for segment in trace['segments']])
    values['trace_source_flux'] = np.asarray(trace['source_flux'])
    return {key: value.tolist() for key, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Only use on the unchanged reference commit')
    parser.add_argument('--reference', type=Path, default=Path(__file__).with_name('reference.json'))
    args = parser.parse_args()
    actual = calculate()
    if args.capture:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        if commit != 'bf005d1a100a3ad47ad263b62d680fa43031b49c':
            parser.error('Capture requires the original reference commit')
        import sys
        # A checkout can still have the baseline HEAD after files are edited.
        for module_name in ('beamline_core.version', 'beamline_core.workbench_engine',
                            'beamline_core.source_physics', 'beamline_core.rcwa'):
            module = sys.modules[module_name]
            original = subprocess.check_output(['git', 'show', commit + ':' +
                module_name.replace('.', '/') + '.py'])
            if Path(module.__file__).read_bytes() != original:
                parser.error('Capture requires unchanged original modules: ' + module_name)
        args.reference.write_text(json.dumps(dict(commit=commit, python=platform.python_version(),
            platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
            inputs={'files/rml/Section_03/ELISA_LB_SH.rml': hashlib.sha256((Path(__file__).resolve().parents[1]/'files/rml/Section_03/ELISA_LB_SH.rml').read_bytes()).hexdigest()},
            rtol=1e-10, atol=1e-12, values=actual), indent=2)+'\n')
    else:
        reference = json.loads(args.reference.read_text())
        for name, digest in reference.get('inputs', {}).items():
            path = Path(__file__).resolve().parents[1] / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Input changed: {name}'
        assert actual.keys() == reference['values'].keys()
        for name, value in actual.items():
            expected = np.asarray(reference['values'][name])
            array = np.asarray(value)
            assert array.shape == expected.shape and np.isfinite(array).all(), name
            np.testing.assert_allclose(array, expected, rtol=reference['rtol'], atol=reference['atol'], err_msg=name)
        print('Reference numerical results preserved:', ', '.join(actual))

if __name__ == '__main__':
    main()
