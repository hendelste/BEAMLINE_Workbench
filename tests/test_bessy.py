import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from beamline_core.bessy import CATALOG, CENTRES, catalog, load_library, section_at


class TestBessy(unittest.TestCase):
    def test_section_defaults(self):
        from beamline_core.bessy import default_files, Hall
        from beamline_core.rml import inspect_rml
        hall = object.__new__(Hall)
        hall.defaults = default_files()
        hall.data = dict(files={}, extra={}, moved={})
        lines = catalog(hall.data)
        self.assertEqual(lines['SoTeXS'][0], 4)
        emil = lines['EMIL'][2]
        self.assertEqual(set(hall.defaults), {*emil, 'ENERGIZE', 'ELISA / LB · Low energy · ELIXIR'})
        for key, file in hall.defaults.items():
            path = Path(file)
            expected = 12 if key in emil else 15 if key == 'ENERGIZE' else 3
            self.assertEqual(path.parent.name, f'Section_{expected:02d}')
            self.assertTrue(inspect_rml(path)['components'])
            self.assertEqual(hall.file_for(key), file)
            hall.data['files'][key] = 'manual.rml'
            self.assertEqual(hall.file_for(key), 'manual.rml')
            hall.data['files'][key] = ''
            self.assertEqual(hall.file_for(key), '')

    def test_map(self):
        self.assertEqual(list(CATALOG), list(range(1, 17)))
        for number, (x, y) in enumerate(CENTRES, 1):
            self.assertTrue(CATALOG[number])
            self.assertEqual(section_at(x, y), number)
            self.assertEqual(section_at(529 + .86*(x-529), 431 + .86*(y-431)), number)
        for x, y, section in [(35, 327, 12), (477, 105, 1), (604, 124, 2),
                              (785, 157, 3), (850, 306, 4), (528, 430, None), (21, 21, None)]:
            self.assertEqual(section_at(x, y), section)

    def test_local_changes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'bessy_ii.json'
            data = load_library(path)
            lines = catalog(data)
            self.assertEqual(lines['ENERGIZE'][0], 15)
            self.assertEqual(lines['EMIL'][0], 12)
            self.assertEqual(lines['ELISA'][0], 3)
            data['extra']['branch'] = dict(name='New', parent='EMIL', section=12)
            data['files']['branch'] = 'sample.rml'
            data['moved']['EMIL'] = 1
            data['names'].update({'EMIL': 'Lab', 'branch': 'Test'})
            path.write_text(json.dumps(data))
            saved = load_library(path)
            self.assertEqual(saved, data)
            self.assertEqual(catalog(saved)['EMIL'][0], 1)
            self.assertEqual(catalog(saved)['EMIL'][1], 'Lab')
            self.assertEqual(catalog(saved)['EMIL'][2]['branch'], 'Test')
            data['moved']['EMIL'] = 17
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_library(path)
