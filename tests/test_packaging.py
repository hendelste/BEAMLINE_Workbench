"""Packaging contracts that protect installed and headless workflows."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from beamline_core import paths
from beamline_core.runtime import worker_environment, workbench_command, WORKBENCH_ENTRY
from beamline_workbench.api import default_config, load_config, save_config, inspect_rml


class PackagingTests(unittest.TestCase):
    def test_defaults_are_independent(self):
        first, second = default_config(), default_config()
        first['c_values'].append(123.)
        self.assertNotIn(123., second['c_values'])

    def test_examples_are_complete_and_edits_survive(self):
        with tempfile.TemporaryDirectory(prefix='beamline examples ') as directory:
            with patch.object(paths, 'data_dir', return_value=Path(directory)):
                examples = paths.prepare_examples()
                for i in range(1, 17):
                    self.assertTrue((examples / 'rml' / f'Section_{i:02d}').is_dir())
                rml = examples / 'rml/Section_15/ENERGIZE_SH.rml'
                self.assertIn('source', inspect_rml(rml))
                self.assertTrue((examples/'rml/Section_12'/'U17-DCM-CAT.rml').is_file())
                self.assertTrue((examples/'AXUV.txt').is_file())
                rml.write_text('user edit')
                paths.prepare_examples()
                self.assertEqual(rml.read_text(), 'user edit')

    def test_packaged_examples_match_original_inputs(self):
        from importlib.resources import files
        import hashlib
        root = Path(__file__).resolve().parents[1] / 'files'
        bundled = files('beamline_workbench').joinpath('resources', 'files')
        self.assertEqual(
            {p.relative_to(root) for p in root.rglob('*.rml')},
            {p.relative_to(bundled) for p in bundled.rglob('*.rml')},
        )
        for original in root.rglob('*'):
            if original.suffix.lower() == '.rml' or original.name in {
                    'AXUV.txt', 'GaAsP.txt', 'AuPlate.txt'}:
                relative = original.relative_to(root)
                self.assertEqual(hashlib.sha256(original.read_bytes()).digest(),
                                 hashlib.sha256(bundled.joinpath(*relative.parts).read_bytes()).digest(),
                                 str(relative))

    def test_configuration_roundtrip_preserves_paths(self):
        with tempfile.TemporaryDirectory(prefix='beamline config ') as directory:
            config = default_config()
            config['output_dir'] = str(Path(directory)/'my results')
            target = Path(directory)/'config.json'
            save_config(target, config)
            self.assertEqual(load_config(target)['output_dir'], config['output_dir'])

    def test_worker_launch_is_module_based_or_frozen(self):
        self.assertEqual(workbench_command(WORKBENCH_ENTRY, '--worker', 'request.json'),
                         [sys.executable, '-u', '-m', 'beamline_workbench', '--worker', 'request.json'])
        with patch.object(sys, 'frozen', True, create=True):
            self.assertEqual(workbench_command(WORKBENCH_ENTRY, '--worker', 'request.json'),
                             [sys.executable, '--worker', 'request.json'])

    def test_checkout_worker_can_import_from_run_directory(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        entry = source / 'beamline_workbench' / '__main__.py'
        with tempfile.TemporaryDirectory(prefix='MonoDesign run ') as directory, \
                patch('beamline_core.runtime.WORKBENCH_ENTRY', entry), \
                patch.dict(os.environ, PYTHONPATH=directory):
            env = worker_environment(OMP_NUM_THREADS='1')
            self.assertEqual(os.environ['PYTHONPATH'], directory)
            self.assertEqual(env['PYTHONPATH'].split(os.pathsep), [str(source), directory])
            self.assertEqual(env['OMP_NUM_THREADS'], '1')
            # Dependencies remain available, but a different installed Workbench must not win.
            child = subprocess.run([sys.executable, '-c',
                                    'import beamline_workbench, beamline_core.runtime; print(beamline_workbench.__file__)'],
                                   cwd=directory, env=env, check=True, text=True, stdout=subprocess.PIPE)
            self.assertEqual(Path(child.stdout.strip()).resolve(), source/'beamline_workbench'/'__init__.py')
            with patch.object(sys, 'frozen', True, create=True):
                self.assertEqual(worker_environment()['PYTHONPATH'], directory)

    def test_imports_do_not_load_desktop_or_create_user_data(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, XDG_DATA_HOME=directory, XDG_CONFIG_HOME=directory,
                       XDG_CACHE_HOME=directory)
            subprocess.run([sys.executable, '-c', '''
import sys
import beamline_workbench
from beamline_workbench import api
assert callable(api.run_scan)
assert 'tkinter' not in sys.modules
assert 'matplotlib.pyplot' not in sys.modules
assert 'beamline_core.workbench_gui' not in sys.modules
'''], cwd=directory, env=env, check=True, capture_output=True, text=True)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_settings_override_and_legacy_location(self):
        with tempfile.TemporaryDirectory() as directory:
            override = str(Path(directory)/'custom.json')
            with patch.dict(os.environ, BEAMLINE_WORKBENCH_SETTINGS=override):
                self.assertEqual(paths.settings_path(), Path(override))
            if os.name != 'nt':
                legacy = Path(directory)/'BEAMLINE_Workbench'/'settings.json'
                legacy.parent.mkdir()
                legacy.write_text('{}')
                with patch.dict(os.environ, XDG_CONFIG_HOME=directory):
                    os.environ.pop('BEAMLINE_WORKBENCH_SETTINGS', None)
                    self.assertEqual(paths.settings_path(), legacy)
