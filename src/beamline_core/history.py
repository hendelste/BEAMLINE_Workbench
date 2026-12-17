"""Metadata index for calculations the Workbench can open."""

import json
import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .rml import beam_openings_caption, saved_thermal_openings
from .thermal_profile import OpticProfile


@dataclass(frozen=True)
class HistoryOpticGeometry:
    index: int
    name: str
    source: str
    profile: OpticProfile | None
    energies: str = ''


@dataclass(frozen=True)
class HistoryEntry:
    path: Path
    modified: float
    beamline: str
    rml_path: str
    rml_sha256: str
    calculation: str
    destination: str
    energy: str
    settings: str
    state: str
    cache_key: str = ''
    optic_geometry: tuple[HistoryOpticGeometry, ...] = ()


@dataclass(frozen=True)
class HistorySize:
    bytes: int = 0
    complete: bool = True


def format_history_size(size):
    if not size.complete and size.bytes == 0:
        return 'Unavailable'
    prefix = '' if size.complete else '≥ '
    if size.bytes < 1024:
        return f'{prefix}{size.bytes} B'
    value = size.bytes
    for unit in ('KiB', 'MiB', 'GiB', 'TiB'):
        value /= 1024
        if value < 1024 or unit == 'TiB':
            return f'{prefix}{value:.1f} {unit}'


def measure_history_targets(targets):
    """Measure file lengths without following links inside run folders."""
    pending = list(targets)
    total = 0
    complete = True
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
            if _is_link(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                with os.scandir(path) as children:
                    pending.extend(Path(child.path) for child in children)
            elif stat.S_ISREG(info.st_mode):
                total += info.st_size
        except OSError:
            complete = False
    return HistorySize(total, complete)


@dataclass(frozen=True)
class HistoryDeletion:
    root: Path
    results: tuple[Path, ...]
    targets: tuple[Path, ...]
    stamps: tuple[tuple, ...]

    def contains(self, path):
        if not path:
            return False
        try:
            path = Path(path).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        return any(path.is_relative_to(target) for target in self.targets)


_RUN_DIRECTORY = re.compile(r'(run|source|sideview|heatload)_\d{8}_\d{6}_\d{6}')
_HEATLOAD_ARCHIVE = re.compile(r'heatload_([a-f0-9]{20})\.npz')


def _is_link(info):
    return (stat.S_ISLNK(info.st_mode) or
            getattr(info, 'st_reparse_tag', None) == getattr(stat, 'IO_REPARSE_TAG_MOUNT_POINT', -1))


def _deletion_stamp(root, path):
    """Keep recursive deletion within the indexed folder, including on Windows."""
    relative = path.relative_to(root)
    if not relative.parts or '..' in relative.parts:
        raise ValueError(f'Cannot delete a path outside the selected result: {path}')
    for candidate in (*reversed(path.parents[:len(relative.parts) - 1]), path):
        info = candidate.lstat()
        if _is_link(info):
            raise ValueError(f'Cannot delete a result through a link: {candidate}')
    if path.resolve(strict=True) != path:
        raise ValueError(f'The result path changed: {path}')
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def _run_directory(scope, result, selected):
    candidate = result.parent
    match = _RUN_DIRECTORY.fullmatch(candidate.name)
    request = candidate / 'request.json'
    if candidate == scope or not match or not request.is_file() or request.is_symlink():
        return None
    kind = match[1]
    if kind == 'source' and result.name in ('source_radiation.npz', 'source_phase.npz'):
        if set(candidate.glob('*.npz')) <= selected:
            return candidate
    if kind == 'sideview' and result.name == 'traced_beam.json':
        return candidate
    if kind == 'run':
        archives = set(candidate.glob('*.npz')) - {candidate / 'live_preview.npz'}
        if archives <= selected and (result.name.startswith('beamline_') or result.name == 'live_preview.npz'):
            return candidate
    return None


def _heatload_run_directories(root, keys, legacy_key):
    for directory in sorted(root.glob('heatload_*')):
        match = _RUN_DIRECTORY.fullmatch(directory.name)
        if not match or match[1] != 'heatload' or not directory.is_dir():
            continue
        request = directory / 'request.json'
        try:
            _deletion_stamp(root, request)
            settings = json.loads(request.read_text(encoding='utf-8-sig'))
            if not isinstance(settings, dict):
                continue
            recorded_key = settings.get('cache_key')
            if not recorded_key and legacy_key is not None:
                recorded_key = legacy_key(settings)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if isinstance(recorded_key, str) and recorded_key in keys:
            yield recorded_key, directory


def _result_companions(path):
    sidecars = (path.with_suffix('.txt'), path.with_suffix('.csv'), path.with_suffix('.json'))
    companions = tuple(item for item in sidecars if item != path and (item.exists() or item.is_symlink()))
    if any(not item.is_file() for item in companions):
        raise ValueError('An associated result file is no longer a regular file.')
    return companions


def _heatload_filename_key(scope, path, entry):
    if entry.destination == 'heatload' and path.parent == scope / 'heatload_cache':
        match = _HEATLOAD_ARCHIVE.fullmatch(path.name)
        if match:
            return match[1]
    return None


def history_result_sizes(root, entries, legacy_heatload_key=None):
    """Measure what an individual delete would remove for every History row."""
    if not entries:
        return {}
    scope = Path(root).expanduser().resolve()
    cached_heatload = {}
    for entry in entries:
        key = _heatload_filename_key(scope, entry.path, entry)
        if key and key == entry.cache_key:
            cached_heatload[entry.path] = key
    requests = {}
    if cached_heatload:
        for key, directory in _heatload_run_directories(scope, set(cached_heatload.values()), legacy_heatload_key):
            requests.setdefault(key, []).append(directory)

    sizes = {}
    for entry in entries:
        path = entry.path
        try:
            _deletion_stamp(scope, path)
            directory = _run_directory(scope, path, {path})
            targets = (directory,) if directory is not None else (path, *_result_companions(path))
            targets = (*targets, *requests.get(cached_heatload.get(path), ()))
            for target in targets:
                _deletion_stamp(scope, target)
            sizes[path] = measure_history_targets(targets)
        except (OSError, ValueError):
            sizes[path] = HistorySize(complete=False)
    return sizes


def plan_history_deletion(root, entry, legacy_heatload_key=None):
    return plan_history_deletions(root, (entry,), legacy_heatload_key)


def plan_history_deletions(root, entries, legacy_heatload_key=None):
    """Describe the exact paths to display in the confirmation dialog."""
    if not str(root).strip():
        raise ValueError('Set the results folder before deleting a result.')
    scope = Path(root).expanduser().resolve(strict=True)
    selected = {entry.path.absolute(): entry for entry in entries}
    if not selected:
        raise ValueError('Select at least one result to delete.')
    result_stamps = {}
    for path, entry in selected.items():
        stamp = _deletion_stamp(scope, path)
        if not stat.S_ISREG(stamp[2]) or path.stat().st_mtime != entry.modified:
            raise ValueError(f'The selected result changed: {path.name}. Refresh History and try again.')
        result_stamps[path] = stamp

    owned_folders = set()
    targets = []
    heatload_keys = set()
    archives = []
    for path, entry in selected.items():
        directory = _run_directory(scope, path, selected.keys())
        if directory is not None:
            owned_folders.add(directory)
            targets.append(directory)
            continue
        targets.extend(_result_companions(path))
        archives.append(path)
        heatload_key = _heatload_filename_key(scope, path, entry)
        if heatload_key:
            try:
                with np.load(path, allow_pickle=False) as archive:
                    key = json.loads(archive['metadata'].item()).get('cache_key')
            except (BadZipFile, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f'The Heatload archive metadata could not be read: {path.name}') from error
            if key == heatload_key:
                heatload_keys.add(key)
    if heatload_keys:
        for _, directory in _heatload_run_directories(scope, heatload_keys, legacy_heatload_key):
            owned_folders.add(directory)
            targets.append(directory)
    targets.extend(archives)
    distinct = tuple(path for path in dict.fromkeys(targets) if owned_folders.isdisjoint(path.parents))
    stamps = tuple(_deletion_stamp(scope, target) for target in distinct)
    return HistoryDeletion(scope, tuple(selected), distinct, (*stamps, *result_stamps.values()))


def delete_history_result(plan):
    """Revalidate the confirmed plan before removing any files."""
    paths = (*plan.targets, *plan.results)
    if tuple(_deletion_stamp(plan.root, path) for path in paths) != plan.stamps:
        raise ValueError('The result changed while confirmation was open. Refresh History and try again.')
    for path, stamp in zip(plan.targets, plan.stamps):
        if _deletion_stamp(plan.root, path) != stamp:
            raise ValueError(f'The result changed during deletion: {path}')
        if stat.S_ISDIR(stamp[2]):
            shutil.rmtree(path)
        else:
            path.unlink()


def history_rml_document(entries, revision):
    """Find an embedded copy of an earlier RML revision."""
    for entry in entries:
        if entry.rml_sha256 != revision or entry.destination == 'heatload':
            continue
        try:
            if entry.path.suffix.lower() == '.json':
                metadata = json.loads(entry.path.read_text(encoding='utf-8-sig'))
            else:
                with np.load(entry.path, allow_pickle=False) as archive:
                    field = 'document_json' if 'document_json' in archive.files else 'metadata'
                    metadata = json.loads(archive[field].item())
                metadata = metadata.get('metadata', metadata)
            document = metadata.get('beamline') or metadata.get('rml_document') or {}
            if document.get('rml_sha256') == revision:
                return document
        except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, BadZipFile):
            continue
    return None


def _range_label(values, unit=''):
    numbers = sorted({float(value) for value in values if value is not None and np.isfinite(float(value))})
    if not numbers:
        return ''
    return (f'{numbers[0]:g}' if len(numbers) == 1 else f'{numbers[0]:g}–{numbers[-1]:g}') + unit


def _recorded_optic_geometry(metadata, path, destination):
    """Read the recorded FEM geometry without consulting current presets."""
    sweep = metadata.get('transient_scan')
    preview = metadata.get('transient_preview')
    if destination == 'cooling':
        batches = [(metadata.get('energy_eV'),
                    [dict(result,index=int(index),name=result['element']['name'])
                     for index,result in metadata['optics'].items()])]
        profiles = None
    elif sweep or preview:
        run = sweep or preview
        batches = [(None,run.get('optics',()) if sweep else run.get('temperatures',()))]
        profiles = (run.get('settings') or {}).get('optic_profiles')
    else:
        points = metadata.get('thermal_points') or [metadata.get('experiment_point') or {}]
        batches = [(point.get('energy'),(point.get('thermal') or {}).get('elements',())) for point in points]
        profiles = None
        if any(optics and any(not item.get('geometry_source') for item in optics) for _,optics in batches):
            # Older point comparisons recorded the chosen presets in their own run request.
            request_path = path.with_name('request.json')
            if _RUN_DIRECTORY.fullmatch(path.parent.name):
                try:
                    request = json.loads(request_path.read_text(encoding='utf-8-sig'))
                    revision = (metadata.get('beamline') or {}).get('rml_sha256')
                    if request.get('rml_sha256') in (None,revision):
                        profiles = (request.get('thermal_effects') or {}).get('optic_profiles')
                except (OSError,ValueError,TypeError,AttributeError):
                    pass
    seen = {}
    for energy,optics in batches:
        for item in optics:
            if 'index' not in item or 'name' not in item:
                # Early checkpoints include the heat series before the FEM geometry is available.
                continue
            index,name = item['index'],item['name']
            try:
                profile = OpticProfile(**item['mechanical_profile'])
            except (KeyError,TypeError,ValueError):
                profile = None
            source = item.get('geometry_source')
            if source not in ('rml','saved_profile'):
                if isinstance(profiles,dict):
                    source = 'saved_profile' if profiles.get(str(index)) is not None else 'rml'
                elif profile and profile.is_tee:
                    source = 'saved_profile'
                else:
                    source = 'unknown'
            seen.setdefault((index,name,source,profile),[]).append(energy)
    repeat = {}
    for index,name,_,_ in seen:
        repeat[index,name] = repeat.get((index,name),0)+1
    return tuple(HistoryOpticGeometry(*key, _range_label(seen[key],' eV') if repeat[key[:2]]>1 else '')
                 for key in sorted(seen,key=lambda key:key[:2]))


def _read_entry(path, modified, thermal_openings):
    comparison = None
    if path.suffix.lower() == '.json':
        meta = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(meta.get('layout'), dict) or 'segments' not in meta:
            return None
        destination, calculation = 'sideview', 'Side view trace'
        energy, c_values = [meta.get('energy_ev')], [meta.get('cff')]
    else:
        with np.load(path, allow_pickle=False) as archive:
            if 'document_json' in archive.files and 'energies' in archive.files:
                meta = json.loads(archive['document_json'].item())['metadata']
                energy, c_values = archive['energies'], archive['c_values']
                sweep = meta.get('transient_scan') or meta.get('transient_preview')
                if sweep:
                    comparison = sweep.get('settings') or {}
                    calculation = ('Transient full scan' if comparison.get('mode') == 'full' or
                                   any(row.get('leg') == 'Harmonic change' for row in sweep.get('rows', ()))
                                   else 'Transient hysteresis scan')
                    destination = 'thermal'
                elif meta.get('thermal_comparison'):
                    destination, calculation = 'thermal', 'Heatload beam comparison'
                    points = meta.get('thermal_points')
                    if points:
                        total = meta.get('total_points',len(points))
                        count = f'{len(points)}/{total}' if len(points)<total else str(total)
                        calculation += f' ({count} energies)'
                        comparison = {'bragg': bool(points[0].get('bragg'))}
                elif meta.get('on_bragg') or path.stem.endswith('_on_bragg'):
                    destination, calculation = '2d', 'On Bragg'
                elif len(energy) == 1 and len(c_values) == 1:
                    destination, calculation = '2d', 'Single operating point'
                elif meta.get('scan_axis') == 'energy' or len(c_values) == 1:
                    destination, calculation = '2d', 'Energy curve'
                else:
                    destination = 'map'
                    calculation = 'Refined Energy/c map' if meta.get('map_refinements') else 'Energy/c map'
            elif 'metadata' in archive.files:
                meta = json.loads(archive['metadata'].item())
                if meta.get('result_type')=='cooling_fem' and meta.get('schema')==1:
                    destination, calculation = 'cooling', 'Cooling FEM'
                    energy, c_values = [meta.get('energy_eV')], [meta.get('c_factor')]
                elif isinstance(meta.get('maps'), list) and meta.get('rml_sha256'):
                    destination, calculation = 'heatload', 'Broadband / power maps' if meta.get('broadband') else 'Heatload power maps'
                    energy, c_values = [meta.get('energy_eV')], [meta.get('c_factor')]
                elif path.name == 'source_radiation.npz' or 'rml_document' in meta or meta.get('model') == 'compare':
                    meta = meta.get('metadata', meta)
                    destination, calculation = 'source', 'Source radiation'
                    energy, c_values = [meta.get('energy_ev')], []
                else:
                    return None
            else:
                return None
    config = meta.get('config') or {}
    document = meta.get('rml_document') or meta.get('beamline') or {}
    summary = document.get('summary') or {}
    snapshot = meta.get('rml_snapshot') or {}
    rml_path = str(snapshot.get('origin') or config.get('rml_path') or summary.get('path') or
                   meta.get('rml_path') or '')
    name = meta.get('rml_name') or summary.get('filename') or rml_path.replace('\\', '/').rsplit('/', 1)[-1]
    rml_hash = document.get('rml_sha256') or meta.get('rml_sha256') or ''
    c_range = _range_label(c_values)
    if calculation == 'On Bragg' or (comparison and comparison.get('bragg')):
        c_range = 'Bragg auto'
    elif c_range:
        c_range = 'c = ' + c_range
    openings = ''
    if destination == 'thermal':
        openings = thermal_openings(meta)
    elif destination == 'cooling':
        openings = f"Coolant {meta['coolant_c']:g} °C"
    elif destination == 'heatload':
        openings = beam_openings_caption(meta.get('controls') or {})
    details = ' · '.join(str(value) for value in
                        (c_range, openings, meta.get('mode'), meta.get('optics_mode'), meta.get('engine') or meta.get('sampling'))
                        if value is not None and value != '')
    state = ('Checkpoint' if path.name == 'live_preview.npz' or meta.get('transient_preview') else
             'Partial' if meta.get('partial') or (destination=='cooling' and meta.get('errors')) else 'Saved')
    geometry = _recorded_optic_geometry(meta,path,destination) if destination in ('thermal','cooling') else ()
    return HistoryEntry(path, modified, name or 'RML unavailable', rml_path, rml_hash, calculation,
                        destination, _range_label(energy, ' eV'), details, state,
                        str(meta.get('cache_key') or '') if destination == 'heatload' else '',geometry)


def index_history(root, previous=None, *, thermal_openings=saved_thermal_openings):
    """Read archive headers off the GUI thread and retain metadata for unchanged files."""
    root = Path(root).expanduser().resolve()
    previous = previous or {}
    current = {}
    for folder, directories, filenames in os.walk(root):
        directories[:] = [name for name in directories if name not in
                          ('rcwa_cache', 'transient', 'thermal_scan_cache', '__pycache__')]
        saved = any(name.startswith('beamline_') and name.endswith('.npz') for name in filenames)
        for name in filenames:
            if name.startswith('.') or (name == 'live_preview.npz' and saved):
                continue
            if not name.lower().endswith('.npz') and name != 'traced_beam.json':
                continue
            path = Path(folder) / name
            try:
                stat = path.stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
                old = previous.get(path)
                entry = old[1] if old and old[0] == stamp else _read_entry(path, stat.st_mtime, thermal_openings)
                current[path] = (stamp, entry)
            except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, BadZipFile):
                continue
    entries = [entry for _, entry in current.values() if entry is not None]
    return sorted(entries, key=lambda entry: (entry.modified, str(entry.path)), reverse=True), current
