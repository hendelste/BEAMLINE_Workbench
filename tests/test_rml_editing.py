from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from beamline_core import contamination, rml_editing
from beamline_core.rml import inspect_rml
from beamline_core.workbench_engine import _HeatMaterial, _heat_layers, _layout_parameters


class RmlEditingTests(unittest.TestCase):
    def test_contamination_round_trip_preserves_native_coating(self):
        fixture = Path(__file__).resolve().parents[1]/'files'/'rml/Section_12'/'UE48-PGM-CAT.rml'
        original = inspect_rml(fixture)
        index = next(i for i,optic in enumerate(original['components']) if optic['type']=='Plane Grating')
        optic = original['components'][index]
        native_stack = _heat_layers(dict(name=optic['name'], parameters=_layout_parameters(optic)))
        film = contamination.settings(True,'C','2,1','4.5')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/fixture.name
            data = rml_editing.revised_rml(fixture.read_bytes(),index,optic,{},original=fixture,film=film)
            path.write_bytes(data)
            revised = inspect_rml(path)['components'][index]
            self.assertEqual(revised['contamination'],film)
            self.assertEqual(revised['parameters'],optic['parameters'])
            clean_revision = rml_editing.revised_rml(fixture.read_bytes(),index,optic,{},original=fixture)
            self.assertEqual(ET.tostring(ET.fromstring(data)),ET.tostring(ET.fromstring(clean_revision)))
            after = _heat_layers(dict(name=optic['name'],parameters=_layout_parameters(revised),
                                      contamination=revised['contamination']))
            self.assertEqual(after,(native_stack[0],native_stack[1]+((_HeatMaterial('C',2.1),4.5),)))
            for inactive in (dict(film,enabled=False),dict(film,thickness_nm=0.)):
                self.assertEqual(_heat_layers(dict(name=optic['name'],parameters=_layout_parameters(revised),
                                                   contamination=inactive)),native_stack)
            path.write_bytes(rml_editing.revised_rml(data,index,revised,{'lineDensity':'400'},original=fixture))
            stored = inspect_rml(path)['components'][index]
            self.assertEqual(stored['contamination'],film)
            self.assertEqual(_layout_parameters(stored)['lineDensity']['text'],'400')

    def test_contamination_validates_density_and_thickness(self):
        for density, thickness in ((0,1),(-1,1),(2,-1),(2,'NaN'),('inf',0)):
            with self.subTest(density=density,thickness=thickness), self.assertRaises(ValueError):
                contamination.settings(True,'C',density,thickness)

    def test_revisions_keep_the_original_and_each_calculation_input(self):
        fixture = Path(__file__).resolve().parents[1]/'files'/'rml/Section_15/ENERGIZE_SH.rml'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root/fixture.name
            content = fixture.read_bytes()
            original.write_bytes(content)
            revisions = root/'edits'
            document = inspect_rml(original)
            index = next(i for i,element in enumerate(document['components']) if element['type']=='Toroid')
            optic = document['components'][index]
            updated = rml_editing.revised_rml(content,index,optic,{'longRadius':'270000'},original=original)
            first = rml_editing.save_revision(revisions,original,updated,inspect_rml)
            updated_again = rml_editing.revised_rml(updated,index,optic,{'longRadius':'280000'},original=original)
            second = rml_editing.save_revision(revisions,original,updated_again,inspect_rml)
            self.assertNotEqual(first,second)
            self.assertEqual(first.read_bytes(),updated)
            self.assertEqual(original.read_bytes(),content)
            self.assertEqual(rml_editing.active_revision(revisions,original),second)
            rml_editing.use_original(revisions,original)
            self.assertEqual(rml_editing.active_revision(revisions,original),original)
            self.assertTrue(second.is_file())

    def test_editing_a_coating_preserves_its_external_file_reference(self):
        content = b'''<beamline><object type="Plane Mirror" uuid="m1">
            <param id="surfaceCoating">0</param>
            <param id="materialCoating1" enabled="F">Au</param>
            <param id="thicknessCoating1" unit="nm" enabled="F">30</param>
            <param id="densityCoating1" enabled="F">19.3</param>
            <param id="profileFile" relative="profiles/shape.txt">profiles/shape.txt</param>
        </object></beamline>'''
        original = Path.cwd()/'input.rml'
        component = {'type':'Plane Mirror','attributes':{'uuid':'m1'}}
        changes = {'surfaceCoating':'1','materialCoating1':'Pt'}
        result = rml_editing.revised_rml(content,0,component,changes,original=original)
        params = {node.get('id'):node for node in ET.fromstring(result).findall('./object/param')}
        self.assertEqual(params['materialCoating1'].get('enabled'),'T')
        self.assertGreater(float(params['densityCoating1'].text),20)
        self.assertEqual(Path(params['profileFile'].text),original.parent/'profiles'/'shape.txt')
