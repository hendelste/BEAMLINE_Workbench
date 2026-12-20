"""Read RML documents and resolve optics controls without launching RAY."""
import base64
import hashlib
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

from . import contamination


_PARAMETER_BLOCKS = ('placement', 'opticalSourceProperties', 'opticalSurfaceProperties')


def object_parameters(obj, root=None):
    """Yield live parameter nodes from legacy objects or RML 2 property blocks.

    Only the first object owns the document-wide trace count in the Workbench
    model. Keep nested data inside individual parameters opaque.
    """
    if root is not None and root.find('./beamline/object') is obj:
        yield from root.findall("./tracing/param[@id='numberRays']")
    for child in obj:
        if child.tag in _PARAMETER_BLOCKS:
            yield from child.findall('param')
        elif child.tag == 'param':
            yield child


def object_param(obj, key, root=None):
    return next((p for p in object_parameters(obj, root) if p.get('id') == key), None)


def property_block(obj):
    for tag in ('opticalSourceProperties', 'opticalSurfaceProperties'):
        block = obj.find(tag)
        if block is not None:
            return block
    return obj


def set_ray_count(root, source, count):
    node = object_param(source, 'numberRays', root)
    if node is None:
        tracing = root.find('tracing')
        if tracing is None and (root.findtext('version') or '').strip() == '2.0.0':
            raise ValueError('Missing tracing block in RML 2.0.0.')
        node = ET.Element('param', id='numberRays')
        (source if tracing is None else tracing).insert(0, node)
    node.text = str(int(count))


def is_image_plane(component):
    label = re.sub(r'[^a-z]', '', component.get('type', '').lower())
    return label in ('imageplane', 'imageplanebundle', 'screen', 'detector')


def experiment_index(components):
    """Select the incident sample surface or the last monitor in RML order.

    Accept both XML objects and inspection records. A bundle represents its
    current world plane, not an average over the longitudinal sweep.
    """
    if len(components) < 2:
        return None
    last = components[-1]
    if (last.get('name', '').strip().casefold() in ('sample', 'experiment')
            and last.get('type', '').strip().casefold() in ('aperture', 'slit', 'plane mirror')):
        return len(components) - 1
    return next((i for i in range(len(components)-1, 0, -1)
                 if is_image_plane(components[i])), None)


def _xml_value(element):
    children=[child for child in element if child.tag is not ET.Comment]
    if not children: return (element.text or '').strip()
    return dict(text=(element.text or '').strip(), attributes=dict(element.attrib),
                children=[dict(tag=child.tag,value=_xml_value(child)) for child in children])

def inspect_pgm_controls(raw, selection=''):
    """Identify PGM/DCM controls without guessing an ambiguous exit slit.

    Accept the public inspect_rml document or an already parsed XML root. All
    values are original RML values. A selected slit must be downstream of the
    monochromator and expose RAY's vertical openingHeight parameter.
    """
    if isinstance(raw, ET.Element):
        objects=raw.findall('./beamline/object')
        if not objects and raw.tag=='beamline': objects=raw.findall('./object')
        components=[dict(index=i+1,name=o.get('name',''),type=o.get('type',''),
            parameters=[dict(id=p.get('id',p.tag),text=(p.text or '').strip(),attributes=dict(p.attrib)) for p in object_parameters(o)])
            for i,o in enumerate(objects)]
    elif isinstance(raw,dict):
        components=raw.get('components',[])
    else:
        raise TypeError('PGM inspection needs an RML inspection document or XML root.')
    def parameters(obj):
        return {p.get('id'):p for p in obj.get('parameters',[])}
    def numeric(obj,key):
        item=parameters(obj).get(key,{})
        try:
            value=float(item.get('text',item.get('value')))
            return value if math.isfinite(value) else None
        except (TypeError,ValueError,OverflowError):
            return None
    grating_index=next((i for i,o in enumerate(components)
        if 'cFactor' in parameters(o) and 'lineDensity' in parameters(o)),None)
    crystal_indices=[i for i,o in enumerate(components) if 'crystal' in str(o.get('type','')).lower()]
    dcm_available=grating_index is None and len(crystal_indices)>=2
    mono_index=grating_index if grating_index is not None else crystal_indices[1] if dcm_available else None
    result=dict(pgm_available=grating_index is not None,dcm_available=dcm_available,
        monochromator_type='PGM' if grating_index is not None else 'DCM' if dcm_available else None,
        grating_name=None,line_density_l_mm=None,
        exit_slit_name=None,exit_slit_height_mm=None,candidates=[],exit_slit_candidates=[],
        ambiguous=False,selection_reason='No PGM grating or DCM crystal pair was found.',
        selection_error=None)
    if mono_index is None:
        if selection:
            result['selection_error']='No PGM or DCM is available for selecting an exit slit.'
        return result
    if grating_index is not None:
        grating=components[grating_index]
        result.update(grating_name=grating.get('name'),line_density_l_mm=numeric(grating,'lineDensity'))
    candidates=[]
    for i,obj in enumerate(components[mono_index+1:],start=mono_index+1):
        if 'slit' not in str(obj.get('type','')).lower() or 'openingHeight' not in parameters(obj):
            continue
        name=str(obj.get('name',''))
        if not name:
            continue
        words=re.sub(r'[^a-z0-9]+',' ',name.lower()).strip()
        positive=any(word in words for word in ('exit','energy','austritt','energie')) or words in ('es','es1','es2')
        negative=any(word in words for word in ('horizontal','entrance','eintritt'))
        candidates.append(dict(name=name,height_mm=numeric(obj,'openingHeight'),
            index=obj.get('index',i+1),type=obj.get('type',''),
            explicit_exit_name=positive,other_slit_name=negative))
    result['candidates']=candidates
    result['exit_slit_candidates']=[c['name'] for c in candidates]
    chosen=None
    if selection:
        chosen=next((c for c in candidates if c['name']==selection),None)
        if chosen is None:
            result['selection_error']=f'Exit slit element {selection!r} is not an eligible downstream slit.'
            result['selection_reason']=result['selection_error']
        else:
            result['selection_reason']='Exit slit selected explicitly.'
    else:
        named=[c for c in candidates if c['explicit_exit_name']]
        neutral=[c for c in candidates if not c['other_slit_name']]
        if len(named)==1:
            chosen=named[0]
            result['selection_reason']='Unique downstream slit with an exit/energy name.'
        elif len(named)>1:
            result['ambiguous']=True
            result['selection_reason']='Several downstream slits have exit/energy names; choose the intended exit slit.'
        elif len(candidates)==1 and len(neutral)==1:
            chosen=candidates[0]
            result['selection_reason']='Only one neutral downstream slit is available.'
        elif candidates:
            result['ambiguous']=len(candidates)>1
            result['selection_reason']=('Several downstream slits are available; choose the intended exit slit.'
                if len(candidates)>1 else 'The only downstream slit is named horizontal/entrance; choose explicitly if it is intended.')
        else:
            result['selection_reason']='No downstream slit with openingHeight was found.'
    if chosen is not None:
        result.update(exit_slit_name=chosen['name'],exit_slit_height_mm=chosen['height_mm'])
    return result

def resolve_pgm_controls(raw, config):
    """Resolve original/effective values and only the physical XML overrides."""
    selected=inspect_pgm_controls(raw,config.get('exit_slit_element',''))
    if selected['selection_error']:
        raise ValueError(selected['selection_error'])
    density=config.get('grating_line_density_l_mm')
    height=config.get('exit_slit_height_mm')
    if density is not None and not selected['pgm_available']:
        raise ValueError('A grating line-density override requires a PGM grating in the RML.')
    if height is not None and not selected['exit_slit_name']:
        raise ValueError('Choose an exit slit element before overriding its height. '+selected['selection_reason'])
    original=dict(grating_line_density_l_mm=selected['line_density_l_mm'],
                  exit_slit_height_mm=selected['exit_slit_height_mm'])
    effective=dict(grating_line_density_l_mm=original['grating_line_density_l_mm'] if density is None else float(density),
                   exit_slit_height_mm=original['exit_slit_height_mm'] if height is None else float(height))
    settings=[]
    for key,element,parameter in (
        ('grating_line_density_l_mm',selected['grating_name'],'lineDensity'),
        ('exit_slit_height_mm',selected['exit_slit_name'],'openingHeight')):
        value=effective[key]
        if element is not None and value is not None and value!=original[key]:
            settings.append(dict(element=element,parameter=parameter,value=float(value)))
    settings.sort(key=lambda s:(s['element'],s['parameter']))
    return dict(grating_name=selected['grating_name'],exit_slit_name=selected['exit_slit_name'],
                monochromator_type=selected.get('monochromator_type'),
                crystal_names=[c['name'] for c in (raw.get('components',[]) if isinstance(raw,dict) else [])
                               if 'crystal' in c.get('type','').lower()],
        selection_reason=selected['selection_reason'],candidates=selected['candidates'],
        requested={key:config.get(key) for key in ('grating_line_density_l_mm','exit_slit_height_mm','exit_slit_element')},
        original=original,effective=effective,parameter_settings=settings,cache_overrides=list(settings))


def beam_openings_caption(effective):
    def finite(value):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if math.isfinite(value) else None

    parts = []
    aperture = effective.get('front_aperture') or {}
    width, height = finite(aperture.get('width_mm')), finite(aperture.get('height_mm'))
    if width is not None and height is not None:
        parts.append(f"{aperture.get('name') or 'Entrance aperture'} {width:g} × {height:g} mm")
    slit = finite(effective.get('exit_slit_height_mm'))
    if slit is not None:
        parts.append(f'Exit slit {1000.*slit:g} µm')
    return ' · '.join(parts)


def saved_thermal_openings(metadata, resolve_controls=resolve_pgm_controls):
    """Use recorded controls or recover them from an older result's own inputs."""
    effective = dict((metadata.get('effective_controls') or {}).get('effective') or {})
    if {'front_aperture','exit_slit_height_mm'} <= effective.keys():
        return beam_openings_caption(effective)

    sweep = metadata.get('transient_scan') or metadata.get('transient_preview') or {}
    options = {**(sweep.get('settings') or {}), **(metadata.get('config') or {})}
    document = metadata.get('beamline')
    if document:
        try:
            resolved = resolve_controls(document,options)['effective']
        except (KeyError, TypeError, ValueError):
            pass
        else:
            for key, value in resolved.items():
                effective.setdefault(key,value)
    if 'front_aperture' not in effective:
        effective['front_aperture'] = dict(width_mm=options.get('front_width_mm'),
                                          height_mm=options.get('front_height_mm'))
    effective.setdefault('exit_slit_height_mm',options.get('exit_slit_height_mm'))
    return beam_openings_caption(effective)


def inspect_rml(path):
    path=Path(path).expanduser().resolve()
    content=path.read_bytes()
    root=ET.fromstring(content, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    objects=root.findall('./beamline/object')
    if not objects and root.tag=='beamline': objects=root.findall('./object')
    if not objects: raise ValueError('The RML has no beamline objects.')
    # Flatten nested XML without losing duplicated IDs or nested component values.
    @cache
    def serialize(element):
        return ET.tostring(element, encoding='unicode')

    def parameter_rows(obj, *, include_direct=True):
        parameters, flattened = [], []

        def visit(element, prefix):
            for child in element:
                if child.tag is ET.Comment:
                    continue
                name = child.get('id') or child.get('name') or child.tag
                location = f'{prefix}/{name}' if prefix else name
                xml = serialize(child)
                text = (child.text or '').strip()
                flattened.append(dict(id=name, path=location, value=text, attributes=dict(child.attrib), xml=xml))
                visit(child, location)

        if include_direct:
            if any(child.tag in _PARAMETER_BLOCKS for child in obj):
                nodes = object_parameters(obj, root)
            else:
                # Legacy inspection also exposes direct non-parameter children.
                nodes = (child for child in obj if child.tag is not ET.Comment)
            for node in nodes:
                parameters.append(dict(id=node.get('id', node.tag), value=_xml_value(node),
                                       text=(node.text or '').strip(), attributes=dict(node.attrib),
                                       xml=serialize(node)))
        visit(obj, '')
        return parameters, flattened
    components=[]
    for index,obj in enumerate(objects):
        parameters, flattened = parameter_rows(obj)
        component = dict(index=index+1,name=obj.get('name') or f'Element {index+1}',
                         type=obj.get('type','unknown'),attributes=dict(obj.attrib),
                         parameters=parameters,flat_parameters=flattened)
        film = contamination.read(obj)
        if film is not None:
            component['contamination'] = film
        components.append(component)
    source=components[0]; target=components[experiment_index(components) or -1]
    grating=next((o for o in components if any(p['id']=='cFactor' for p in o['parameters'])),None)
    def value(obj,key):
        if obj is None: return None
        return next((p['text'] for p in obj['parameters'] if p['id']==key),None)
    summary=dict(filename=path.name,path=str(path),source=source['name'],source_type=source['type'],
                 target=target['name'],grating=grating['name'] if grating else None,
                 reference_c=float(value(grating,'cFactor')) if grating else None,
                 line_density_l_mm=value(grating,'lineDensity'),ring_current_mA=value(source,'ringCurrent'),
                 number_rays_rml=value(source,'numberRays'),object_count=len(components),
                 source_bandwidth_rml=value(source,'energySpread') or value(source,'bandwidth'),
                 flux_units='ph/s (RAY output; source normalization and bandwidth from RML)')
    document=dict(summary=summary,source=source,grating=grating,components=components,
                  global_parameters=parameter_rows(root, include_direct=False)[1],
                  rml_sha256=hashlib.sha256(content).hexdigest())
    document['pgm_controls']=inspect_pgm_controls(document)
    summary['exit_slit_name']=document['pgm_controls']['exit_slit_name']
    summary['exit_slit_height_mm']=document['pgm_controls']['exit_slit_height_mm']
    summary['monochromator_type']=document['pgm_controls']['monochromator_type']
    return document


def _result_rml_identity(metadata):
    document = metadata.get('rml_document') or metadata.get('beamline') or {}
    if not isinstance(document, dict):
        document = {}
    summary = document.get('summary') or {}
    provenance = metadata.get('provenance') or {}
    config = metadata.get('config') or {}
    snapshot = metadata.get('rml_snapshot')
    paths = (provenance.get('rml_path'), config.get('rml_path'), metadata.get('rml_path'),
             summary.get('path'), snapshot.get('origin') if isinstance(snapshot, dict) else None)
    recorded = [Path(str(value).replace('\\', '/')).expanduser() for value in paths if value]
    revision = (provenance.get('rml_sha256') or document.get('rml_sha256') or
                metadata.get('rml_sha256') or (metadata.get('fingerprints') or {}).get('rml_sha256'))
    return recorded, revision, summary


def attach_result_rml(metadata, path, content=None):
    """Keep the original file bytes only when they match the calculation's RML."""
    _, revision, _ = _result_rml_identity(metadata)
    if not revision or metadata.get('rml_snapshot'):
        return
    path = Path(path)
    try:
        content = path.read_bytes() if content is None else content
    except OSError:
        return
    if hashlib.sha256(content).hexdigest() == revision:
        metadata['rml_snapshot'] = dict(filename=path.name, origin=str(path.resolve()),
                                        data=base64.b64encode(content).decode('ascii'))


def find_result_rml(metadata, result_path, current_path, examples_dir, search_dirs=(),
                    snapshot_directory=None):
    """Resolve the original RML or restore the exact embedded input revision."""
    recorded, revision, summary = _result_rml_identity(metadata)
    suffixes = ('.rml', '.xml')
    candidates = [path for path in recorded if path.suffix.lower() in suffixes]
    named = [Path(str(value).replace('\\', '/')) for value in
             (metadata.get('rml_name'), summary.get('filename')) if value]
    filenames = tuple(dict.fromkeys(path.name for path in candidates+named
                                    if path.suffix.lower() in suffixes))
    names = {name.casefold() for name in filenames}
    result_dir = Path(result_path).expanduser().parent
    examples_dir = Path(examples_dir)
    current = Path(current_path).expanduser() if current_path else None
    folders = [result_dir, examples_dir, *(Path(folder).expanduser() for folder in search_dirs if folder)]
    if current is not None:
        folders.insert(1, current.parent if current.suffix.lower() in suffixes else current)
    for folder in folders:
        candidates.extend(folder / name for name in filenames)
    if current is not None and (revision or current.name.casefold() in names):
        candidates.append(current)
    def matching_file(paths):
        for candidate in paths:
            try:
                if (candidate.is_file() and candidate.suffix.lower() in suffixes and
                        (not revision or hashlib.sha256(candidate.read_bytes()).hexdigest() == revision)):
                    return candidate.resolve()
            except OSError:
                continue
        return None

    match = matching_file(dict.fromkeys(candidates))
    if match is not None:
        return match
    snapshot = metadata.get('rml_snapshot')
    if snapshot_directory is not None and revision and isinstance(snapshot, dict):
        filename = snapshot.get('filename', '')
        try:
            content = base64.b64decode(snapshot['data'], validate=True)
            if (isinstance(filename, str) and filename and
                    not re.search(r'[<>:"/\\|?*\x00-\x1f]', filename) and
                    Path(filename).suffix.lower() in suffixes and
                    hashlib.sha256(content).hexdigest() == revision):
                folder = Path(snapshot_directory) / revision
                file = folder / filename
                if matching_file((file,)) is None:
                    folder.mkdir(parents=True, exist_ok=True)
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
                            temporary = Path(handle.name)
                            handle.write(content)
                        os.replace(temporary, file)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                return file.resolve()
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return matching_file(path for path in examples_dir.rglob('*') if path.name.casefold() in names)


def _layout_parameters(component):
    return {p.get('id'): p for p in component.get('parameters', [])}


def _layout_scalar(parameters, key, default=None, length=False):
    row = parameters.get(key)
    if row is None:
        return default
    try:
        value = float(row.get('text', row.get('value', '')))
        if not math.isfinite(value):
            return default
        if length:
            unit = str(row.get('attributes', {}).get('unit', 'mm')).strip().lower()
            factors = {'': 1., 'mm': 1., 'm': 1000., 'cm': 10., 'µm': .001,
                       'μm': .001, 'um': .001, 'nm': .000001}
            if unit not in factors:
                return default
            value *= factors[unit]
        return value
    except (TypeError, ValueError, OverflowError):
        return default
