"""Editable RML parameters and immutable local revisions."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile
import xml.etree.ElementTree as ET

from .atomic_scattering import ATOMIC_INDEX
from . import contamination
from .rml import object_parameters, property_block
from .beamline_library import rml_path_key
from .json_io import _atomic_json


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    text: str
    unit: str
    editable: bool
    choices: tuple = ()


_COATINGS = (('0', 'Substrate only'), ('1', 'Single coating'), ('2', 'Multilayer'),
             ('3', 'Multilayer with cap'))
_SLOPE = (('0', 'On'), ('1', 'Off'))
_FIELDS = {
    'longRadius': 'Meridional radius', 'shortRadius': 'Sagittal radius',
    'radius': 'Curvature radius', 'longHalfAxisA': 'Major semi-axis',
    'shortHalfAxisB': 'Minor semi-axis', 'entranceArmLength': 'Object distance',
    'exitArmLength': 'Image distance', 'designGrazingIncAngle': 'Design grazing angle',
    'grazingIncAngle': 'Grazing incidence angle', 'grazingAlpha': 'Grazing incidence angle',
    'grazingBeta': 'Grazing exit angle', 'grazingDeviationAngle': 'Beam deflection angle',
    'braggAngle': 'Bragg angle', 'lineDensity': 'Groove density',
    'totalWidth': 'Optical width', 'totalLength': 'Optical length',
    'totalHeight': 'Optical height',
    'openingWidth': 'Opening width', 'openingHeight': 'Opening height',
    'surfaceCoating': 'Coating type', 'materialSubstrate': 'Substrate',
    'densitySubstrate': 'Substrate density', 'roughnessSubstrate': 'Substrate roughness (RMS)',
    'materialCoating1': 'Coating', 'thicknessCoating1': 'Coating thickness',
    'densityCoating1': 'Coating density', 'roughnessCoating1': 'Coating roughness (RMS)',
    'materialCoating2': 'Second coating material', 'thicknessCoating2': 'Second layer thickness',
    'densityCoating2': 'Second coating density', 'roughnessCoating2': 'Second layer roughness (RMS)',
    'numberLayer': 'Number of layers',
    'materialTopLayer': 'Cap material', 'thicknessTopLayer': 'Cap thickness',
    'densityTopLayer': 'Cap density', 'roughnessTopLayer': 'Cap roughness (RMS)',
    'slopeError': 'Slope errors', 'slopeErrorMer': 'Meridional slope error (RMS)',
    'slopeErrorSag': 'Sagittal slope error (RMS)',
}
_SHAPE = ('longRadius', 'shortRadius', 'radius', 'longHalfAxisA', 'shortHalfAxisB',
          'entranceArmLength', 'exitArmLength', 'designGrazingIncAngle')
_REFERENCE_ANGLES = ('grazingAlpha', 'grazingBeta', 'grazingDeviationAngle', 'braggAngle')
_MATERIALS = ('Substrate', 'Coating1', 'Coating2', 'TopLayer')
_CHOICES = {'surfaceCoating': _COATINGS, 'slopeError': _SLOPE}
MATERIAL_PRESETS = ('Au', 'Pt', 'Rh', 'Ir', 'Ru', 'Ni', 'Cr', 'C', 'B4C', 'Si', 'Mo', 'W', 'Al', 'Ti')


def material_symbol(text):
    text = text.strip()
    if text.upper() == 'B4C':
        return 'B4C'
    symbol = text.capitalize()
    return symbol if symbol in ATOMIC_INDEX else text


def suggested_density(material):
    material = material_symbol(material)
    if material == 'B4C':
        return '2.52'  # The same reference density as in MonoDesign.
    record = ATOMIC_INDEX.get(material)
    return format(record[2], '.12g') if record and record[2] > 0 else ''


def key_parameters(component, kind):
    rows = {row['id']: row for row in component['parameters']}
    if kind in ('aperture', 'slit'):
        keys = ('openingWidth', 'openingHeight') if 'openingWidth' in rows else ('totalWidth', 'totalHeight')
    elif kind in ('mirror', 'grating', 'crystal', 'foil'):
        keys = tuple(_FIELDS)
    else:
        return []
    fields = []
    for key in keys:
        row = rows.get(key)
        if row is None and key.startswith('density') and 'material'+key.removeprefix('density') in rows:
            row = dict(value='', text='', attributes={'unit':'g/cm³'})
        if row is None or not isinstance(row['value'], str):
            continue
        attributes = row['attributes']
        choices = _CHOICES.get(key, ())
        editable = key not in _REFERENCE_ANGLES and (not choices or row['text'] in dict(choices))
        if key in ('entranceArmLength','exitArmLength') and not any(
                shape in component['type'].lower() for shape in ('ellipsoid','paraboloid')):
            continue
        if key == 'grazingIncAngle':
            editable = kind == 'mirror' and attributes.get('enabled', 'T') != 'F'
        if key in _SHAPE and attributes.get('enabled') == 'F':
            continue
        label = _FIELDS[key]
        if kind == 'aperture':
            label = {'totalWidth': 'Opening width', 'totalHeight': 'Opening height'}.get(key, label)
        unit = attributes.get('unit', '')
        if not unit and key in ('openingWidth','openingHeight','totalWidth','totalHeight','totalLength',*_SHAPE):
            unit = '°' if key == 'designGrazingIncAngle' else 'mm'
        if not unit and key.startswith('slopeError') and key != 'slopeError':
            unit = 'arcsec'
        fields.append(Parameter(key,label,row['text'],unit,editable,choices))
    return fields


def _number(key, text):
    try:
        number = float(text.replace(',', '.'))
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f'{_FIELDS[key]} requires a finite number.')
    return number


def _parameter_value(key, text, *, aperture=False):
    text = text.strip()
    if key in _CHOICES:
        if text in dict(_CHOICES[key]):
            return text
        raise ValueError(f'Choose a value for {_FIELDS[key]}.')
    if key.startswith('material'):
        if text or key != 'materialSubstrate':
            return material_symbol(text)
        raise ValueError('Enter the substrate material.')
    number = _number(key,text)
    if key == 'numberLayer' and (not number.is_integer() or not 2 <= number <= 300):
        raise ValueError('Enter a whole number of layers from 2 to 300.')
    if key in ('longRadius', 'shortRadius', 'radius'):
        if number == 0:
            raise ValueError(f'{_FIELDS[key]} cannot be zero.')
    elif key.startswith(('roughness','slopeError','opening')) or aperture and key in ('totalWidth','totalHeight'):
        if number < 0:
            raise ValueError(f'{_FIELDS[key]} cannot be negative.')
    elif number <= 0:
        raise ValueError(f'{_FIELDS[key]} requires a positive value.')
    return format(number, '.16g')


def _angle_units(parameter):
    return {'': math.pi/180, '°': math.pi/180, 'deg': math.pi/180,
            'rad': 1., 'mrad': .001}.get(parameter.get('unit', '').casefold())


def _orient_mirror(params, incoming):
    angle = params['grazingIncAngle']
    unit = _angle_units(angle)
    if not unit or incoming is None:
        raise ValueError('The mirror needs a supported angle unit and a nominal incident ray.')
    target = float(angle.text)*unit
    if not 0 < target < math.pi/2:
        raise ValueError('The grazing incidence angle must be between 0 and 90 degrees.')
    try:
        axes = [params['world'+axis+'direction'] for axis in 'YZ']
        y,z = [[float(axis.findtext(key)) for key in 'xyz'] for axis in axes]
    except (KeyError,ValueError,TypeError) as error:
        raise ValueError('The mirror needs valid RML surface axes.') from error
    inc_y,inc_z = (sum(a*b for a,b in zip(incoming,axis)) for axis in (y,z))
    normal = math.copysign(math.sin(target),inc_y)
    tangent_sq = inc_y**2 + inc_z**2 - normal**2
    if tangent_sq <= 0:
        raise ValueError('The grazing angle is incompatible with the nominal incident direction.')
    delta = math.atan2(normal,math.copysign(math.sqrt(tangent_sq),inc_z)) - math.atan2(inc_y,inc_z)
    c,s = math.cos(delta),math.sin(delta)
    for axis, vector in zip(axes, ([c*a+s*b for a,b in zip(y,z)], [-s*a+c*b for a,b in zip(y,z)])):
        for key,value in zip('xyz',vector):
            axis.find(key).text = format(value,'.17g')
    for key in ('alpha1','beta1'):
        if key in params and (unit := _angle_units(params[key])):
            params[key].text = format(target/unit,'.16g')


def _density_parameter(obj, params, key):
    if key not in params:
        params[key] = ET.SubElement(property_block(obj),'param',id=key,unit='g/cm³')
    return params[key]


def _update_materials(obj, params, changes):
    for suffix in _MATERIALS:
        material_key,density_key = 'material'+suffix,'density'+suffix
        if material_key not in changes or not params[material_key].text:
            continue
        material = params[material_key].text
        if material in ATOMIC_INDEX:
            weight = ATOMIC_INDEX[material][1]
        elif material == 'B4C':
            weight = 4*ATOMIC_INDEX['B'][1]+ATOMIC_INDEX['C'][1]
        else:
            weight = None
        weight_key = 'atomicWeight'+suffix
        if weight is not None and weight_key in params:
            params[weight_key].text = format(weight,'.12g')
        if density_key not in changes:
            suggestion = suggested_density(material)
            if not suggestion:
                raise ValueError(f'Enter the density for {material} when changing its material.')
            parameter = _density_parameter(obj,params,density_key)
            parameter.text = suggestion
            parameter.set('auto','T')


def _update_coating(params, changes):
    if 'surfaceCoating' not in params or not any(
            key == 'surfaceCoating' or key == 'numberLayer' or key.endswith(('Coating1','Coating2','TopLayer'))
            for key in changes):
        return
    code = params['surfaceCoating'].text
    if code not in dict(_COATINGS):
        raise ValueError('Select a supported coating type before editing its layer stack.')
    enabled = {'Coating1': code != '0', 'Coating2': code in ('2','3'),
               'TopLayer': code == '3' or code == '2' and bool(params.get('materialTopLayer') is not None
                                                              and params['materialTopLayer'].text)}
    for suffix,active in enabled.items():
        if active:
            material = params.get('material'+suffix)
            thickness = params.get('thickness'+suffix)
            if material is None or not material.text or thickness is None or float(thickness.text or 0.) <= 0.:
                raise ValueError(f'Enter a material and positive thickness for {_FIELDS["material"+suffix].lower()}.')
        for prefix in ('material','thickness','density','roughness'):
            if prefix+suffix in params:
                params[prefix+suffix].set('enabled','T' if active else 'F')
    if 'numberLayer' in params:
        params['numberLayer'].set('enabled','T' if code in ('2','3') else 'F')
    params['surfaceCoating'].set('comment',dict(_COATINGS)[code])


def _absolute_resources(root, original):
    for parameter in root.iter('param'):
        relative = parameter.get('relative')
        value = relative or ((parameter.text or '').strip() if parameter.get('id','').endswith('File') else '')
        if value and not (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()):
            path = str((original.parent/Path(value)).resolve())
            parameter.attrib.pop('relative',None)
            parameter.set('absolute',path)
            parameter.text = path


def revised_rml(content, index, component, changes, *, original, incoming=None, film=None):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True,insert_pis=True))
    root = ET.fromstring(content,parser=parser)
    objects = root.findall('./object' if root.tag=='beamline' else './beamline/object')
    obj = objects[index]
    if obj.get('uuid') != component['attributes'].get('uuid'):
        raise ValueError('The RML element changed. Reload the beamline and try again.')
    params = {node.get('id'): node for node in object_parameters(obj, root)}
    aperture = 'aperture' in component['type'].lower()
    values = {key:_parameter_value(key,text,aperture=aperture) for key,text in changes.items()}
    for key,value in values.items():
        parameter = _density_parameter(obj,params,key) if key.startswith('density') else params[key]
        parameter.text = value
        if key.startswith('density') or (key in _SHAPE and 'auto' in parameter.attrib):
            parameter.set('auto','F')
    if 'grazingIncAngle' in changes:
        _orient_mirror(params,incoming)
    _update_materials(obj,params,changes)
    _update_coating(params,changes)
    if {'slopeError','slopeErrorMer','slopeErrorSag'} & changes.keys() and 'slopeError' in params:
        selector = params['slopeError']
        selector.text = values.get('slopeError','0')
        selector.set('comment','Yes' if selector.text == '0' else 'No')
        for key in ('slopeErrorMer','slopeErrorSag'):
            if key in params:
                params[key].set('enabled','T' if selector.text == '0' else 'F')
    if film is not None:
        contamination.write(obj, film)
    _absolute_resources(root,original)
    return ET.tostring(root,encoding='utf-8',xml_declaration=True)


def _revision_folder(directory, original):
    key = hashlib.sha256(rml_path_key(original).encode()).hexdigest()
    return directory/key


def active_revision(directory, original):
    folder = _revision_folder(directory,original)
    try:
        revision = json.loads((folder/'active.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return original
    if revision is None:
        return original
    if not isinstance(revision,str) or not re.fullmatch('[a-f0-9]{64}',revision):
        raise ValueError('The beamline revision record is invalid.')
    return folder/revision/original.name


def save_revision(directory, original, content, inspect):
    folder = _revision_folder(directory,original)
    revision = hashlib.sha256(content).hexdigest()
    path = folder/revision/original.name
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            os.replace(temporary,path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    inspect(path)
    _atomic_json(folder/'active.json',revision)
    return path


def use_original(directory, original):
    _atomic_json(_revision_folder(directory,original)/'active.json',None)
