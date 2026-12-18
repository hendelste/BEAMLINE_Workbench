"""Run from outside the checkout after installing a wheel (no RAY-UI needed)."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from beamline_core.paths import prepare_examples
from beamline_core.runtime import workbench_command, WORKBENCH_ENTRY
from beamline_core.workbench_engine import load_source_result
from beamline_workbench.api import default_config, inspect_rml, plan_scan


def main():
    with tempfile.TemporaryDirectory(prefix='beamline installed ') as directory:
        folder = Path(directory)
        # Seed editable examples into an isolated location without touching real user data.
        from unittest.mock import patch
        with patch('beamline_core.paths.data_dir', return_value=folder):
            examples = prepare_examples()
        config = default_config()
        config.update(rml_path=str(examples/'rml/Section_03/ELISA_LB_SH.rml'), output_dir=str(folder/'results'))
        assert inspect_rml(config['rml_path'])['source']
        plan = plan_scan(config, engine='internal')
        assert isinstance(plan, dict)
        installed_command = shutil.which('beamline-workbench')
        assert installed_command, 'Installed beamline-workbench command is not on PATH'
        for launcher in ([sys.executable, '-m', 'beamline_workbench'],
                         [installed_command]):
            subprocess.run([*launcher, '--version'], cwd=folder, check=True)
            subprocess.run([*launcher, '--help'], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        request = folder/'source request.json'
        output = folder/'source result.npz'
        request.write_text(json.dumps(dict(config=config, model='detailed', energy_eV=500.,
                                           harmonic=None, grid_size=121)))
        command = workbench_command(WORKBENCH_ENTRY, '--source-trace', str(request), str(output))
        process = subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True, timeout=120)
        assert 'source_finished' in process.stdout, process.stdout
        source = load_source_result(output)
        assert np.isfinite(source['density']).all() and np.max(source['density']) > 0
        # An already requested cancellation must survive installed worker dispatch.
        cancel = folder/'cancel'
        cancel.touch()
        data = json.loads(request.read_text())
        data['cancel_file'] = str(cancel)
        request.write_text(json.dumps(data))
        process = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=120)
        assert process.returncode == 130 and 'cancelled' in process.stdout, process.stdout
    print('Installed CLI, examples, preflight, source worker, and cancellation passed.')

if __name__ == '__main__':
    main()
