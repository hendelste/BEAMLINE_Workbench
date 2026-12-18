import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from beamline_core import workbench_gui as desktop
from beamline_core import workbench_engine as workbench
from beamline_core.history import (HistorySize, delete_history_result, format_history_size, history_result_sizes,
                                   history_rml_document, index_history, measure_history_targets,
                                   plan_history_deletion, plan_history_deletions)
from beamline_core.results import load_cooling_result, save_cooling_result


class HistoryDeletionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def _scan(self, path, document=None):
        metadata = {'config': {'rml_path': 'SOTEXS.rml'}, 'beamline': document}
        np.savez(path, energies=[800.0], c_values=[1.5],
                 document_json=json.dumps({'metadata': metadata}))
        return next(entry for entry in index_history(self.root)[0] if entry.path == path)

    def _history_app(self, *entries):
        app = object.__new__(desktop.BeamlineWorkbench)
        app.busy = app._cooling_running = False
        app._history_pending = None
        app._heat_document = None
        app._history_entries = entries
        app.root = None
        app.variables = {'output_dir': SimpleNamespace(get=lambda: str(self.root))}
        app._history_rows = {str(i): entry for i, entry in enumerate(entries)}
        app._history_table = SimpleNamespace(selection=lambda: tuple(app._history_rows))
        app.status = Mock()
        app._history_worker_uses = Mock(return_value=False)
        app._forget_deleted_history_result = Mock()
        app._refresh_history = Mock()
        return app

    def test_history_uses_archived_profiles_per_optic_and_energy(self):
        body = dict(kind='cuboid',width_mm=25.,length_mm=650.,height_mm=25.)
        m2 = dict(index=3,name='M2',geometry_source='rml',mechanical_profile=body)
        mirror = dict(index=2,name='M1',geometry_source='saved_profile',
            mechanical_profile=dict(body,kind='tee',width_mm=70.,height_mm=60.,
                                    web_width_mm=50.,flange_thickness_mm=12.))
        points = [
            dict(energy=425.,thermal={'elements':[mirror,m2]}),
            dict(energy=500.,thermal={'elements':[mirror,dict(m2,mechanical_profile=dict(body,width_mm=26.))]}),
        ]
        path=self.root/'comparison.npz'
        metadata=dict(thermal_comparison=True,thermal_points=points,config={'rml_path':'SOTEXS.rml'})
        np.savez(path,energies=[425.,500.],c_values=[1.5],document_json=json.dumps({'metadata':metadata}))
        entry=index_history(self.root)[0][0]
        self.assertEqual([(item.name,item.source,item.energies) for item in entry.optic_geometry],
            [('M1','saved_profile',''),('M2','rml','425 eV'),('M2','rml','500 eV')])
        self.assertEqual(entry.optic_geometry[0].profile.flange_thickness_mm,12.)

    def test_history_recovers_legacy_transient_profile_sources(self):
        body = dict(kind='cuboid',width_mm=25.,length_mm=650.,height_mm=25.)
        optics = [dict(index=2,name='M1',mechanical_profile=body),
                  dict(index=3,name='M2',mechanical_profile=body)]
        sweep = dict(settings={'mode':'full','optic_profiles':{'3':body}},optics=optics)
        path=self.root/'transient.npz'
        metadata = dict(thermal_comparison=True,transient_scan=sweep,config={'rml_path':'SOTEXS.rml'})
        np.savez(path,energies=[425.,500.],c_values=[1.5],document_json=json.dumps({'metadata':metadata}))
        entry=index_history(self.root)[0][0]
        self.assertEqual([item.source for item in entry.optic_geometry],['rml','saved_profile'])
        sweep['settings'].pop('optic_profiles')
        np.savez(path,energies=[425.,500.],c_values=[1.5],document_json=json.dumps({'metadata':metadata}))
        entry=index_history(self.root)[0][0]
        self.assertEqual([item.source for item in entry.optic_geometry],['unknown','unknown'])

    def test_cooling_archive_reopens_fields_and_has_its_own_geometry_history(self):
        body = dict(kind='cuboid',width_mm=25.,length_mm=650.,height_mm=25.)
        field = np.arange(12.).reshape(2,2,3)
        optic = dict(element={'name':'M2','index':3},mechanical_profile=body,geometry_source='rml',
                     temperature_c=field,boundary_faces=None)
        metadata = dict(beamline={'summary':{'filename':'SOTEXS.rml'}},rml_sha256='revision',
                        energy_eV=425.,c_factor=2.25,coolant_c=20.)
        run = self.root/'run_20261210_120000_000001'
        archive = Path(save_cooling_result(run,metadata,{3:optic},{4:'FEM unavailable'}))
        restored,results,errors=load_cooling_result(archive)
        np.testing.assert_array_equal(results[3]['temperature_c'],field)
        self.assertEqual(results[3]['mechanical_profile'],body)
        self.assertEqual(restored['coolant_c'],20.)
        self.assertEqual(errors,{4:'FEM unavailable'})
        entry=index_history(self.root)[0][0]
        self.assertEqual((entry.destination,entry.state),('cooling','Partial'))
        self.assertEqual([(item.name,item.source) for item in entry.optic_geometry],[('M2','rml')])
        self.assertEqual(plan_history_deletion(self.root,entry).targets,(run,))

    def test_deletes_workbench_run_directory_and_keeps_shared_files(self):
        run = self.root / 'run_20261206_120000_000001'
        run.mkdir()
        (run / 'request.json').write_text('{}')
        (run / 'exports').mkdir()
        (run / 'exports' / 'footprint.png').touch()
        (run / 'live_preview.npz').touch()
        entry = self._scan(run / 'beamline_SOTEXS_precision_accurate.npz')
        cache = self.root / 'internal_point_cache.sqlite3'
        cache.touch()
        other = self.root / 'run_20261206_120000_000002'
        other.mkdir()
        plan = plan_history_deletion(self.root, entry)
        self.assertEqual(plan.targets, (run,))
        delete_history_result(plan)
        self.assertFalse(run.exists())
        self.assertTrue(cache.exists())
        self.assertTrue(other.is_dir())

    def test_shared_folder_only_loses_selected_archive_and_sidecars(self):
        folder = self.root / 'run_20261206_120000_000001'
        folder.mkdir()
        (folder / 'request.json').write_text('{}')
        entry = self._scan(folder / 'beamline_SOTEXS_precision_accurate.npz')
        unrelated = self._scan(folder / 'beamline_ELISA_precision_fast.npz')
        csv = entry.path.with_suffix('.csv')
        ascii_table = entry.path.with_suffix('.txt')
        metadata = entry.path.with_suffix('.json')
        csv.touch()
        ascii_table.touch()
        metadata.touch()
        plan = plan_history_deletion(self.root, entry)
        self.assertEqual(set(plan.targets), {entry.path, csv, ascii_table, metadata})
        delete_history_result(plan)
        self.assertTrue(unrelated.path.exists())
        self.assertTrue((folder / 'request.json').exists())
        self.assertFalse(any(path.exists() for path in plan.targets))

    def test_heatload_deletes_only_requests_identified_by_cache_key(self):
        cache = self.root / 'heatload_cache'
        cache.mkdir()
        stamp = 'ab' * 10
        archive = cache / f'heatload_{stamp}.npz'
        np.savez(archive, metadata=json.dumps(dict(maps=[], rml_sha256='revision', cache_key=stamp)))
        requests = []
        for i, contents in enumerate(({'cache_key': stamp}, {'legacy': True}, {'cache_key': 'other'})):
            directory = self.root / f'heatload_20261206_120000_{i:06}'
            directory.mkdir()
            (directory / 'request.json').write_text(json.dumps(contents))
            requests.append(directory)
        (cache / 'rcwa').mkdir()
        entry = next(entry for entry in index_history(self.root)[0] if entry.path == archive)
        def legacy_key(request):
            return stamp if request.get('legacy') else None
        plan = plan_history_deletion(self.root, entry, legacy_key)
        self.assertEqual(set(plan.targets), {archive, *requests[:2]})
        expected = archive.stat().st_size + sum((directory / 'request.json').stat().st_size
                                                for directory in requests[:2])
        self.assertEqual(history_result_sizes(self.root, [entry], legacy_key)[entry.path], HistorySize(expected))
        delete_history_result(plan)
        self.assertTrue(requests[2].is_dir())
        self.assertTrue((cache / 'rcwa').is_dir())
        self.assertFalse(archive.exists())

    def test_rejects_an_archive_replaced_after_confirmation(self):
        entry = self._scan(self.root / 'beamline_SOTEXS_precision_accurate.npz')
        companion = entry.path.with_suffix('.csv')
        companion.touch()
        plan = plan_history_deletion(self.root, entry)
        entry.path.write_bytes(b'changed archive')
        with self.assertRaises(ValueError):
            delete_history_result(plan)
        self.assertTrue(companion.exists())
        self.assertTrue(entry.path.exists())

    def test_refuses_a_result_outside_the_selected_folder(self):
        entry = self._scan(self.root / 'beamline_SOTEXS_precision_accurate.npz')
        other_root = self.root / 'other_results'
        other_root.mkdir()
        with self.assertRaises(ValueError):
            plan_history_deletion(other_root, entry)
        self.assertTrue(entry.path.exists())

    def test_does_not_follow_links_inside_a_run(self):
        run = self.root / 'run_20261206_120000_000001'
        run.mkdir()
        (run / 'request.json').write_text('{}')
        entry = self._scan(run / 'beamline_SOTEXS_precision_accurate.npz')
        protected = self.root / 'protected'
        protected.mkdir()
        other = self._scan(protected / 'beamline_other.npz')
        link = run / 'linked'
        if os.name == 'nt':
            from _winapi import CreateJunction
            CreateJunction(str(protected), str(link))
        else:
            link.symlink_to(protected, target_is_directory=True)
        with self.assertRaises(ValueError):
            plan_history_deletion(self.root, replace(other, path=link / other.path.name))
        expected = entry.path.stat().st_size + (run / 'request.json').stat().st_size
        self.assertEqual(measure_history_targets([run]), HistorySize(expected))
        delete_history_result(plan_history_deletion(self.root, entry))
        self.assertTrue(other.path.is_file())
        self.assertFalse(run.exists())

    def test_reads_embedded_rml_revision_without_the_original_file(self):
        document = {'rml_sha256': 'archived-revision', 'summary': {'filename': 'SOTEXS.rml'}}
        entry = self._scan(self.root / 'beamline_SOTEXS_precision_accurate.npz', document)
        self.assertEqual(history_rml_document([entry], 'archived-revision'), document)
        self.assertIsNone(history_rml_document([entry], 'other-revision'))

    def test_records_thermal_openings_from_run_metadata_and_archived_rml(self):
        stored = dict(thermal_comparison=True, transient_scan=dict(settings=dict(mode='full')),
                      effective_controls=dict(effective=dict(front_aperture=dict(name='AU1', width_mm=3.9, height_mm=1.7),
                                                             exit_slit_height_mm=.05)))
        rml = Path(__file__).resolve().parents[1] / 'files' / 'rml/Section_08/NAP-LEEM_SH_gaussU.rml'
        document = workbench.inspect_rml(rml)
        default = workbench._heat_controls(document,{})['effective']['front_aperture']
        legacy = dict(thermal_comparison=True, beamline=document, config=dict(exit_slit_height_mm=0.))
        for name, metadata in (('recorded',stored),('legacy',legacy)):
            np.savez(self.root / f'beamline_{name}.npz',energies=[200.,500.],c_values=[2.25],
                     document_json=json.dumps({'metadata': metadata}))
        entries,_ = index_history(self.root, thermal_openings=lambda meta:
                                  workbench.saved_thermal_openings(meta,workbench._heat_controls))
        captions = {entry.path.stem: entry.settings for entry in entries}
        self.assertIn('AU1 3.9 × 1.7 mm · Exit slit 50 µm',captions['beamline_recorded'])
        self.assertIn(f"AU1 {default['width_mm']:g} × {default['height_mm']:g} mm · Exit slit 0 µm",
                      captions['beamline_legacy'])

    def test_batch_deduplicates_a_run_and_keeps_unselected_results(self):
        run = self.root / 'run_20261206_120000_000001'
        run.mkdir()
        (run / 'request.json').write_text('{}')
        (run / 'live_preview.npz').touch()
        first = self._scan(run / 'beamline_SOTEXS_precision_accurate.npz')
        second = self._scan(run / 'beamline_SOTEXS_precision_fast.npz')
        third = self._scan(self.root / 'beamline_ELISA_precision_fast.npz')
        unselected = self._scan(self.root / 'beamline_ELISA_precision_accurate.npz')
        plan = plan_history_deletions(self.root, [first, second, third])
        self.assertEqual(plan.targets, (run, third.path))
        expected = sum(entry.path.stat().st_size for entry in (first, second, third))
        expected += (run / 'request.json').stat().st_size
        self.assertEqual(measure_history_targets(plan.targets), HistorySize(expected))
        delete_history_result(plan)
        self.assertFalse(run.exists())
        self.assertFalse(third.path.exists())
        self.assertTrue(unselected.path.exists())

    def test_sizes_include_new_nested_files_and_skip_unselected_archives(self):
        run = self.root / 'run_20261206_120000_000001'
        run.mkdir()
        request = run / 'request.json'
        request.write_text('{}')
        entry = self._scan(run / 'beamline_SOTEXS_precision_accurate.npz')
        nested = run / 'exports'
        nested.mkdir()
        image = nested / 'footprint.png'
        image.write_bytes(b'0' * 2048)
        expected = entry.path.stat().st_size + request.stat().st_size + image.stat().st_size
        self.assertEqual(history_result_sizes(self.root, [entry])[entry.path], HistorySize(expected))
        another = self._scan(run / 'beamline_ELISA_precision_fast.npz')
        csv = entry.path.with_suffix('.csv')
        csv.write_bytes(b'0' * 128)
        sizes = history_result_sizes(self.root, [entry, another])
        self.assertEqual(sizes[entry.path], HistorySize(entry.path.stat().st_size + csv.stat().st_size))
        self.assertEqual(sizes[another.path], HistorySize(another.path.stat().st_size))

    def test_measures_available_files_when_a_file_disappears(self):
        file = self.root / 'data.bin'
        file.write_bytes(b'0' * 2048)
        size = measure_history_targets([file, self.root / 'missing'])
        self.assertEqual(size, HistorySize(2048, False))
        self.assertEqual(format_history_size(size), '≥ 2.0 KiB')

    def test_batch_revalidates_all_results_before_deleting(self):
        first = self._scan(self.root / 'beamline_SOTEXS_precision_accurate.npz')
        second = self._scan(self.root / 'beamline_ELISA_precision_accurate.npz')
        plan = plan_history_deletions(self.root, [first, second])
        second.path.write_bytes(b'changed archive')
        with self.assertRaises(ValueError):
            delete_history_result(plan)
        self.assertTrue(first.path.exists())
        self.assertTrue(second.path.exists())

    def test_cancel_does_not_remove_any_selected_result(self):
        first = self._scan(self.root / 'beamline_SOTEXS_precision_accurate.npz')
        second = self._scan(self.root / 'beamline_ELISA_precision_accurate.npz')
        app = self._history_app(first, second)
        with patch.object(desktop, 'messagebox', Mock(), create=True) as messages:
            messages.askyesno.return_value = False
            app._delete_history_entry()
        self.assertTrue(first.path.exists())
        self.assertTrue(second.path.exists())
        messages.askyesno.assert_called_once()
        self.assertEqual(messages.askyesno.call_args.kwargs['default'], 'no')

    def test_one_confirmation_removes_both_selected_run_directories(self):
        entries = []
        for i in range(2):
            run = self.root / f'run_20261206_120000_{i:06}'
            run.mkdir()
            (run / 'request.json').write_text('{}')
            entries.append(self._scan(run / 'beamline_SOTEXS_precision_accurate.npz'))
        app = self._history_app(*entries)
        amount = format_history_size(measure_history_targets([entry.path.parent for entry in entries]))
        with patch.object(desktop, 'messagebox', Mock(), create=True) as messages:
            messages.askyesno.return_value = True
            app._delete_history_entry()
        messages.askyesno.assert_called_once()
        self.assertIn(f'Estimated space freed · {amount}', messages.askyesno.call_args.args[1])
        messages.showerror.assert_not_called()
        self.assertFalse(any(entry.path.parent.exists() for entry in entries))
        app._refresh_history.assert_called_once()
