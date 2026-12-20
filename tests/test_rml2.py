"""RML 2 keeps the tracing settings separate from object parameter blocks."""
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from beamline_core import rml_editing
from beamline_core import workbench_engine as engine
from beamline_core.rml import inspect_rml, inspect_pgm_controls


DOCUMENT = b"""<lab><version>2.0.0</version>
<tracing><param id="numberRays">8192</param><sourceRef>src</sourceRef></tracing>
<beamline>
<object name="Source" type="Dipole" uuid="src">
  <placement><param id="worldPosition"><x>0</x><y>0</y><z>0</z></param>
    <param id="worldXdirection"><x>1</x><y>0</y><z>0</z></param>
    <param id="worldYdirection"><x>0</x><y>1</y><z>0</z></param>
    <param id="worldZdirection"><x>0</x><y>0</y><z>1</z></param>
  </placement>
  <opticalSourceProperties><param id="ringCurrent">100</param></opticalSourceProperties>
</object>
<object name="PG" type="Plane Grating" uuid="grating">
  <placement><param id="distancePreceding">500</param></placement>
  <opticalSurfaceProperties>
    <param id="lineDensity">600</param><param id="cFactor">1.5</param>
    <param id="reflectivityType">0</param><param id="totalWidth">25</param>
    <param id="data"><param id="cFactor">99</param></param>
  </opticalSurfaceProperties>
</object>
</beamline></lab>"""


class Rml2Tests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'beam.rml'
        self.path.write_bytes(DOCUMENT)

    def test_inspect_and_edit_rml2(self):
        path = self.path
        doc = inspect_rml(path)
        assert doc['summary']['number_rays_rml'] == '8192'
        assert doc['summary']['reference_c'] == 1.5
        assert inspect_pgm_controls(ET.fromstring(DOCUMENT)) == doc['pgm_controls']
        assert engine.inspect_beamline(path).ring_current_mA == 100
        assert engine.inspect_beamline(path).number_rays_rml == 8192
        assert engine.inspect_beamline(path).reflective_optics == ('PG',)
        assert engine.inspect_grating(path).name == 'PG'
        assert any(p['path'] == 'placement/worldPosition/x' for p in doc['source']['flat_parameters'])
        data = rml_editing.revised_rml(DOCUMENT, 1, doc['grating'], {'totalWidth':'31'}, original=path)
        root = ET.fromstring(data)
        assert root.findtext(".//opticalSurfaceProperties/param[@id='totalWidth']") == '31'
        assert root.find('./beamline/object/param') is None

    def test_runtime_inputs_preserve_rml2(self):
        path = self.path
        settings = [dict(element='PG', parameter='cFactor', value=2)]
        with engine._prepared_trace_rml(path, 512, {'PG':1}, settings) as runtime:
            tree = ET.parse(runtime)
            assert tree.findtext('tracing/param') == '512'
            assert tree.findtext('tracing/sourceRef') == 'src'
            assert tree.find('./beamline/object/param') is None
            assert tree.findtext(".//opticalSurfaceProperties/param[@id='reflectivityType']") == '1'
            assert tree.findtext(".//opticalSurfaceProperties/param[@id='cFactor']") == '2'
            assert tree.findtext(".//param[@id='data']/param") == '99'
        with engine._lightweight_profile_rml(path) as profile:
            assert ET.parse(profile).findtext('tracing/param') == '1'
        assert path.read_bytes() == DOCUMENT

    def test_source_screen_and_native_xml_access(self):
        with engine._source_diagnostic_rml(self.path, current_mA=250) as diagnostic:
            client = engine.RayBackgroundClient(Path('rayui'))
            client._xml_tree = ET.parse(diagnostic)
            self.assertEqual(client._xml_param('Source', 'numberRays').text, '1')
            self.assertEqual(client._xml_param('Source', 'ringCurrent').text, '250')
            screen = client._xml_tree.find("./beamline/object[@type='ImagePlane']")
            self.assertIsNotNone(screen.find('opticalSurfaceProperties'))
            self.assertIsNone(screen.find('param'))
            self.assertEqual(screen.findtext("placement/param[@id='worldPosition']/z"), '10000')
            with self.assertRaises(engine.RayUIError):
                client._xml_param(screen.get('name'), 'numberRays')
