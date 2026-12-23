"""Read and write Workbench result bundles and tabular exports."""
import copy as _statistics_copy
import json
import os
import re
from pathlib import Path
import numpy as np

from .json_io import _atomic_json
from .rml import attach_result_rml
from .csv_export import csv_table
from .thermal_readings import ALL_END_FACE_READINGS, PEAK_READING


def _safe_stem(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_.")
    return value or "beamline"

RESULT_FIELDS=('source_flux','transmission_percent','beamline_flux','resolving_power','spot_hor_um',
               'spot_ver_um','axuv_current_A','gaasp_current_A','auplate_current_A')
DERIVED_MAP_FIELDS=('grating_efficiency_percent','premirror_reflectivity_percent')
SAVED_FIELD_NAMES=(*RESULT_FIELDS,*DERIVED_MAP_FIELDS)
_CENTRAL_CONE_SOURCE_PROFILE_MODEL = 'internal-central-cone-selection-v1'


def central_cone_profile(bundle):
    """Return only an explicitly identified reference on the saved energy axis."""
    profile = bundle.get('metadata', {}).get('source_profile') or {}
    if profile.get('model') != _CENTRAL_CONE_SOURCE_PROFILE_MODEL:
        return None
    data = np.asarray(profile.get('selected_flux'), dtype=float)
    if data.ndim == 1 and data.shape == np.shape(bundle.get('energies')):
        return data
    return None


_BRAGG_SETTING_FIELDS=('theta_deg','alpha_deg','beta_deg','half_power_overlap',
                       'mirror_relative_response','grating_relative_response','throughput_unpolarized')
_BRAGG_LOAD_FIELDS=('absorbed_W','footprint_x_mm','footprint_y_mm','footprint_width_mm',
                    'footprint_length_mm','footprint_y_low_mm','footprint_y_high_mm',
                    'incident_W','unresolved_W','rcwa_check_absolute')


def _bragg_csv_header(optics):
    return [*_BRAGG_SETTING_FIELDS,*(f"Bragg {optic['name']} {key}" for optic in optics for key in _BRAGG_LOAD_FIELDS)]


def _bragg_csv_values(setting,loads):
    return [*(setting.get(key) for key in _BRAGG_SETTING_FIELDS),
            *(load.get(key) for load in loads for key in _BRAGG_LOAD_FIELDS)]

def _json_native(value):
    if isinstance(value,dict): return {str(k):_json_native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set)): return [_json_native(v) for v in value]
    if isinstance(value,Path): return str(value)
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    return value

def save_result(bundle,directory):
    directory=Path(directory).expanduser().resolve(); directory.mkdir(parents=True,exist_ok=True)
    stem=_safe_stem(Path(bundle['metadata']['config']['rml_path']).stem)
    path=directory/f"beamline_{stem}_{bundle['metadata']['mode'].lower()}_{bundle['metadata']['optics_mode']}.npz"
    if _on_bragg_result(bundle):
        path=path.with_name(path.stem+'_on_bragg.npz')
    metadata={key:_json_native(bundle.get(key)) for key in ('metadata','validation','exact_values')}
    attach_result_rml(metadata['metadata'],bundle['metadata']['config']['rml_path'])
    arrays={key:np.asarray(bundle[key]) for key in ('energies','c_values','harmonic','exact_mask','validation_mask','allowed_mask','uncertainty')}
    field_names=[key for key in SAVED_FIELD_NAMES if key in bundle.get('fields',{})]
    arrays.update({f'field_{key}':np.asarray(bundle['fields'][key]) for key in field_names})
    if bundle.get('refined_c_fields'):
        arrays['refined_c'] = np.asarray(bundle['refined_c'])
        arrays.update({f'refined_field_{key}': np.asarray(matrix)
                       for key, matrix in bundle['refined_c_fields'].items()})
    arrays['document_json']=np.asarray(json.dumps(metadata,ensure_ascii=False,allow_nan=True))
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as handle: np.savez_compressed(handle,**arrays)
    os.replace(temporary,path)
    _atomic_json(path.with_suffix('.json'),metadata)
    _export_scan_csv(bundle,path.with_suffix('.txt'))
    return str(path)

def load_result(path):
    path=Path(path).expanduser().resolve()
    if path.is_dir():
        matches=sorted(path.glob('beamline_*.npz'),key=lambda p:p.stat().st_mtime)
        if not matches: raise FileNotFoundError('No saved result bundle in directory.')
        if len(matches)>1: raise ValueError('Several result bundles found; select the .npz file explicitly.')
        path=matches[0]
    with np.load(path,allow_pickle=False) as archive:
        result={key:archive[key].copy() for key in ('energies','c_values','harmonic','exact_mask','validation_mask','allowed_mask','uncertainty')}
        field_names=[key[len('field_'):] for key in archive.files if key.startswith('field_')]
        result['fields']={field:archive['field_'+field].copy() for field in field_names}
        if 'refined_c' in archive:
            result['refined_c'] = archive['refined_c'].copy()
            result['refined_c_fields'] = {key[len('refined_field_'):]: archive[key].copy()
                                          for key in archive.files if key.startswith('refined_field_')}
        result.update(json.loads(str(archive['document_json'].item())))
    shape=(len(result['c_values']),len(result['energies']))
    if not set(RESULT_FIELDS)<=set(result['fields']):
        raise ValueError('Saved result is missing required result fields.')
    if any(matrix.shape!=shape for matrix in result['fields'].values()): raise ValueError('Saved result grid dimensions are inconsistent.')
    if result['harmonic'].shape!=(shape[1],): raise ValueError('Saved harmonic grid is inconsistent.')
    for key in ('exact_mask','validation_mask','allowed_mask','uncertainty'):
        if result[key].shape!=shape: raise ValueError(f'Saved {key} dimensions are inconsistent.')
    if 'refined_c' in result:
        c_grid = result['refined_c']
        if (c_grid.ndim != 1 or len(c_grid) < 2 or not np.isfinite(c_grid).all()
                or np.any(np.diff(c_grid) <= 0.)
                or any(values.shape != (len(c_grid), shape[1]) for values in result['refined_c_fields'].values())):
            raise ValueError('Saved refined c grid dimensions are inconsistent.')
    return result


def save_cooling_result(directory, metadata, results, errors):
    """Archive stand-alone FEM fields and their resolved per-optic geometry."""
    directory = Path(directory)
    stem = _safe_stem(Path(metadata['beamline']['summary']['filename']).stem)
    path = directory/f'beamline_{stem}_cooling_fem.npz'
    arrays = {}
    optics = {}
    # Native mesh nodes and connectivity are solver intermediates. Reopened
    # plots and surface exports use the sampled fields and boundary faces.
    for index, result in results.items():
        scalars = {}
        array_names = []
        for key,value in result.items():
            if key in ('mesh_nodes','mesh_tetrahedra'):
                continue
            if isinstance(value,np.ndarray):
                arrays[f'optic_{index}_{key}'] = value
                array_names.append(key)
            else:
                scalars[key] = value
        optics[str(index)] = dict(scalars,array_fields=array_names)
    document = _json_native(dict(metadata,result_type='cooling_fem',schema=1,optics=optics,errors=errors))
    directory.mkdir(parents=True,exist_ok=False)
    _atomic_json(directory/'request.json', {
        key:document[key] for key in ('result_type','rml_sha256','energy_eV','coolant_c')
    })
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,metadata=np.asarray(json.dumps(document,ensure_ascii=False)),**arrays)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path)


def load_cooling_result(path):
    with np.load(path,allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].item())
        if metadata.get('result_type')!='cooling_fem' or metadata.get('schema')!=1:
            raise ValueError('Unsupported Cooling FEM result format.')
        results = {}
        for index, fields in metadata['optics'].items():
            result = dict(fields)
            for key in result.pop('array_fields'):
                result[key] = archive[f'optic_{index}_{key}']
            results[int(index)] = result
    return metadata,results,{int(index):message for index,message in metadata['errors'].items()}


def _export_scan_csv(bundle,path):
    """Write the full run table. New .txt companions use tab-delimited ASCII."""
    path=Path(path)
    sweep = bundle.get('metadata',{}).get('transient_scan')
    if sweep is not None:
        trajectory = ('time_s','leg','energy_eV','undulator_k','absorbed_W',
                      'footprint_x_mm','footprint_y_mm','footprint_width_mm','footprint_length_mm',
                      'steady_surface_c','transient_surface_c','hotspot_y_mm')
        probe_keys = tuple(phase+key for phase in ('steady_','transient_') for key,*_ in ALL_END_FACE_READINGS)
        metrics = ('focus_hits','passband_hits','centroid_x_um','centroid_y_um','spot_hor_um','spot_ver_um',
                   'rms_x_um','rms_y_um','beamline_flux','energy_centroid_eV','energy_fwhm_eV','resolving_power',
                   'transmission_percent')
        extra_optics = [optic for optic in sweep.get('optics',()) if optic['name']!=sweep['mirror']]
        bragg_settings={item['energy_eV']:item for item in sweep.get('bragg_settings',())}
        bragg_optics=sweep.get('bragg_optics',())
        extra_columns = [(optic,key) for optic in extra_optics
                         for key in (*trajectory[4:],*(probe for probe in probe_keys if probe in optic['rows'][0]))]
        trajectory += tuple(key for key in probe_keys if key in sweep['rows'][0]) if sweep['rows'] else ()
        harmonics = [row.get('harmonic',sweep['settings'].get('harmonic')) for row in sweep['rows']]
        has_harmonics = any(h is not None and h>0 for h in harmonics)
        header=(*(['harmonic'] if has_harmonics else []),*trajectory,'c','trace',*metrics,
                *(f"{optic['name']} {key}" for optic,key in extra_columns),
                *(_bragg_csv_header(bragg_optics) if bragg_settings else ()))
        with csv_table(path,header) as write_row:
            for index,(row,harmonic) in enumerate(zip(sweep['rows'],harmonics)):
                source = [harmonic if harmonic and harmonic>0 else None] if has_harmonics else []
                thermal_values=[optic['rows'][index].get(key) for optic,key in extra_columns]
                bragg_values=_bragg_csv_values(bragg_settings[row['energy_eV']],
                    [optic['rows'][optic['series_indices'][index]] for optic in bragg_optics]) if bragg_settings else ()
                for trace, values in row['metrics'].items():
                    write_row([*source,*(row.get(key) for key in trajectory),row.get('cff',sweep['settings']['cff']),
                               trace,*(values.get(key) for key in metrics),*thermal_values,*bragg_values])
        return str(path.resolve())
    if bundle.get('metadata',{}).get('thermal_comparison'):
        meta = bundle['metadata']
        points = meta.get('thermal_points') or [meta['experiment_point']]
        bragg = next((point['bragg'] for point in points if point.get('bragg')), None)
        bragg_header = _bragg_csv_header(bragg['optics']) if bragg else ()
        has_harmonics = any((point.get('harmonic') or 0) > 0 for point in points)
        fields=('centroid_x_um','centroid_y_um','spot_hor_um','spot_ver_um',
                'rms_x_um','rms_y_um','beamline_flux','energy_centroid_eV','energy_fwhm_eV','resolving_power',
                'transmission_percent')
        elements = [optic for point in points for optic in point['thermal'].get('elements', ())]
        thermal_columns = tuple(dict.fromkeys(
            (optic.get('index'),optic['name'],key) for optic in elements
            if any(key in optic for key,*_ in ALL_END_FACE_READINGS)
            for key,*_ in (PEAK_READING,*ALL_END_FACE_READINGS) if key in optic))
        annotated = any('extrapolated_intervals_c' in optic for optic in elements)
        header=(*(['harmonic'] if has_harmonics else []),'trace','energy_eV','c',*fields,
                *(['extrapolated_optics'] if annotated else []),*bragg_header,
                *(f'{name} {key}' for _,name,key in thermal_columns))
        with csv_table(path,header) as write_row:
            for point in points:
                thermal = point['thermal']
                coolant = thermal.get('coolant_c')
                optics = {(optic.get('index'),optic['name']): optic for optic in thermal.get('elements',())}
                readings = [optics.get((index,name),{}).get(key) for index,name,key in thermal_columns]
                extension = '; '.join(
                    f"{optic['name']} ({optic['material']}): "
                    + ', '.join(f'{low:.2f} to {high:.2f} °C' for low,high in optic['extrapolated_intervals_c'])
                    for optic in optics.values() if optic.get('extrapolated_intervals_c'))
                source = (point.get('harmonic'),) if has_harmonics else ()
                bragg = point.get('bragg')
                bragg_values = _bragg_csv_values(bragg['setting'],bragg['optics']) if bragg else [None]*len(bragg_header)
                for name, metrics in point['metrics'].items():
                    heated = name == 'With Heatload'
                    write_row((*source,name,point['energy'],point['cff'],
                               *(metrics.get(field) for field in fields),
                               *([extension if heated else ''] if annotated else []),*bragg_values,
                               *(readings if heated else [coolant]*len(readings))))
                write_row((*source,'Change (with - without)',point['energy'],point['cff'],
                           *(thermal['delta'].get(field) for field in fields),*([extension] if annotated else []),
                           *([None]*len(bragg_header)),
                           *(value-coolant if value is not None and coolant is not None else None for value in readings)))
        return str(path.resolve())
    partial=bool(bundle.get('metadata',{}).get('partial') or bundle.get('metadata',{}).get('preview'))
    statistics=_statistics_cells(bundle)
    has_harmonics = bool(np.any(np.asarray(bundle['harmonic'])>0))
    field_names=[name for name in SAVED_FIELD_NAMES if name in bundle.get('fields',{})]
    header=(*(['harmonic'] if has_harmonics else []),'energy_eV',*_scan_c_columns(bundle),
            'origin',*field_names,'sampling_indicator',*STATISTICS_EXPORT_FIELDS)
    with csv_table(path,header) as write_row:
        for row,c_value in enumerate(bundle['c_values']):
            for column,energy in enumerate(bundle['energies']):
                origin=('unavailable' if not bundle['allowed_mask'][row,column] else
                        'validation-exact' if bundle['validation_mask'][row,column] else
                        'exact' if bundle['exact_mask'][row,column] else
                        'provisional-survey' if partial and bundle.get('metadata',{}).get('preview_model')=='provisional-survey' and np.isfinite(bundle['fields']['beamline_flux'][row,column]) else
                        'pending' if partial else 'surrogate')
                recorded=statistics.get((row,column),{})
                extra=[]
                for name in STATISTICS_EXPORT_FIELDS:
                    value=recorded.get(name)
                    if isinstance(value,(dict,list)):value=json.dumps(value,sort_keys=True,allow_nan=True)
                    extra.append(value)
                h = int(bundle['harmonic'][column])
                source = [h if h>0 else None] if has_harmonics else []
                write_row([*source,float(energy),*_scan_c_values(bundle, c_value, column),origin,
                    *[float(bundle['fields'][field][row,column]) for field in field_names],
                    float(bundle['uncertainty'][row,column]),*extra])
    return str(path.resolve())

STATISTICS_EXPORT_FIELDS = ('actual_number_rays','launched_rays_total',
    'sample_incoming_rays','sample_outgoing_rays','count_relative_error','flux_relative_error',
    'effective_sample_size','statistics_basis','statistics_status','adaptive_passes',
    'quality_target_met','metric_relative_change','zero_hit_probability_upper95',
    'adaptive_settings','adaptive_trace_history','resolution_window_pct','resolution_extra_rays',
    'x_se_um','y_se_um','rp_se','other_harmonics_pct','stokes','performance')

def _plot_grid(bundle):
    energies = np.asarray(bundle['energies'], dtype=float)
    c_values = np.asarray(bundle['c_values'], dtype=float)
    if energies.ndim != 1 or c_values.ndim != 1 or not energies.size or not c_values.size:
        raise ValueError('The result does not contain a valid energy/c grid.')
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(c_values)):
        raise ValueError('Energy and c coordinates must be finite.')
    return energies, c_values

def _on_bragg_result(bundle):
    return (bundle.get('metadata') or {}).get('scan_axis') == 'bragg_energy'


def _energy_only_result(bundle):
    metadata = bundle.get('metadata') or {}
    return metadata.get('scan_axis') in ('energy','bragg_energy') or metadata.get('monochromator_type') == 'DCM'


def _scan_c_columns(bundle):
    if _on_bragg_result(bundle):
        return ('c','bragg_half_power_overlap','bragg_unavailable_reason')
    return () if _energy_only_result(bundle) else ('c',)


def _scan_c_values(bundle, c_value, column):
    if _on_bragg_result(bundle):
        curve = bundle['metadata']['bragg_curve']
        return curve['c'][column], curve['half_power_overlap'][column], curve['unavailable_reason'][column]
    return () if _energy_only_result(bundle) else (float(c_value),)

def _statistics_recorded(row):
    return any(row.get(key) is not None for key in
        ('actual_number_rays','launched_rays_total','sample_incoming_rays','sample_outgoing_rays',
         'flux_relative_error','count_relative_error','effective_sample_size'))

def statistics_rows(bundle):
    """Detached exact-point rows; uncertainties retain their stored fractions."""
    rows=[]
    for value in bundle.get('exact_values') or []:
        if not isinstance(value,dict):continue
        row=_statistics_copy.deepcopy(value)
        row['c_applicable']=_on_bragg_result(bundle) or not _energy_only_result(bundle)
        available=_statistics_recorded(row)
        row['statistics_available']=available
        if not available:
            # Earlier result files did not record statistics. Dataclass defaults
            # in a reused old cache do not turn those into measured pass counts.
            row['adaptive_passes']=None;row['quality_target_met']=None
            row['statistics_status']=row.get('statistics_status') or 'not_recorded'
        rows.append(row)
    return rows

def _statistics_cells(bundle):
    energy,c_values=_plot_grid(bundle);shape=(len(c_values),len(energy))
    allowed=np.asarray(bundle.get('allowed_mask',np.ones(shape)),dtype=bool)
    exact=np.asarray(bundle.get('exact_mask',np.ones(shape)),dtype=bool)
    harmonic=np.asarray(bundle.get('harmonic',np.zeros(len(energy))),dtype=int)
    energies={round(float(v),9):i for i,v in enumerate(energy)}
    factors={round(float(v),9):i for i,v in enumerate(c_values)}
    cells={}
    bragg = _on_bragg_result(bundle)
    for row in statistics_rows(bundle):
        try:
            r=0 if bragg else factors.get(round(float(row.get('cff',row.get('c'))),9))
            c=energies.get(round(float(row['energy_eV']),9))
            if r is None or c is None or not allowed[r,c] or not exact[r,c]:continue
            selected=int(harmonic[c]) if harmonic.shape==energy.shape else None
            actual=row.get('harmonic')
            actual=-1 if actual is None else int(actual)
            if selected is not None and ((selected>0 and actual!=selected) or (selected<=0 and actual>0)):continue
            cells[r,c]=row
        except (TypeError,ValueError,KeyError,OverflowError):continue
    return cells
