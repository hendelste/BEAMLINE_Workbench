"""Build and verify a single-file Windows x64 executable from the checked-out commit."""

import argparse
from importlib.metadata import distributions
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from PyInstaller.archive.readers import CArchiveReader

from smoke_portable import smoke_test


ROOT = Path(__file__).resolve().parents[2]
CALIBRATIONS = {'files/AXUV.txt', 'files/GaAsP.txt', 'files/AuPlate.txt'}
EXCLUDED = {'results', 'beamline_results'}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, encoding='utf-8')


def stage_source(commit, stage):
    files = git('ls-tree', '-r', '-z', '--name-only', commit, '--', 'files').split('\0')
    inputs = sorted(path for path in files if path in CALIBRATIONS or
                    (path.lower().endswith('.rml') and
                     EXCLUDED.isdisjoint(part.lower() for part in PurePosixPath(path).parts)))
    archive_path = stage / 'source.zip'
    subprocess.run(
        ['git', 'archive', '--format=zip', '-o', str(archive_path), commit, '--',
         'beamline_workbench.py', 'src', 'tools/windows/portable_entry.py', *inputs],
        cwd=ROOT, check=True,
    )
    with ZipFile(archive_path) as archive:
        archive.extractall(stage)
    if not (stage / 'files' / 'rml/Section_15/ENERGIZE_SH.rml').is_file():
        raise ValueError('The default ENERGIZE example is missing from this commit.')
    return {'portable_files/' + path.removeprefix('files/') for path in inputs}


def stage_runtime(stage, version, slug, commit):
    notices = stage / 'licenses'
    notices.mkdir()
    python = Path(sys.base_prefix)
    shutil.copyfile(python / 'LICENSE.txt', notices / 'Python-LICENSE.txt')
    runtime = [f'BEAMLINE Workbench {version}', f'Source: {commit}',
               f'CPython {platform.python_version()} (64-bit)']
    datas = [(notices, 'licenses'), (stage / 'files', 'portable_files'),
             (stage / 'src' / 'beamline_core' / 'assets', 'beamline_core/assets')]

    # CPython on Windows can use DLL-embedded Tcl/Tk ZIPs. Explicitly collect
    # the matching script libraries so that initialization also works frozen.
    for component in ('tcl', 'tk'):
        library, = sorted((python / 'tcl').glob(f'lib{component}[0-9]*.zip'))
        with ZipFile(library) as archive:
            archive.extractall(stage)
        scripts = stage / f'{component}_library'
        shutil.copyfile(scripts / 'license.terms', notices / f'{library.stem}-license.terms')
        runtime.append(library.stem)
        datas.append((scripts, f'_{component}_data'))

    stats = Path(importlib.util.find_spec('scipy.stats').origin).parent
    datas.append((stats / '_sobol_direction_numbers.npz', 'scipy/stats'))
    metadata = stage / 'portable-release.json'
    metadata.write_text(json.dumps(dict(version=version, slug=slug, commit=commit)), encoding='utf-8')
    datas.append((metadata, '.'))
    for dist in sorted(distributions(), key=lambda item: item.name.lower()):
        runtime.append(f'{dist.name} {dist.version}')
        for item in dist.files or ():
            if item.is_absolute() or '..' in item.parts:
                continue
            if any(part.upper().startswith(('LICENSE', 'COPYING', 'NOTICE')) for part in item.parts):
                source = dist.locate_file(item)
                if source.is_file():
                    output = notices / dist.name / item
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, output)
    (notices / 'BUILD.txt').write_text('\n'.join(runtime) + '\n', encoding='utf-8')
    return datas


def write_version_info(path, version, exe_name):
    numbers = tuple(int(value) % 65536 for value in re.findall(r'\d+', version)[:4])
    numbers += (0,) * (4 - len(numbers))
    file_version = version.removeprefix('v')
    info = [
        ('FileDescription', 'BEAMLINE Workbench portable (Windows x64)'),
        ('FileVersion', file_version),
        ('OriginalFilename', exe_name),
        ('ProductName', 'BEAMLINE Workbench'),
        ('ProductVersion', file_version),
    ]
    fields = ', '.join(f'StringStruct({key!r}, {value!r})' for key, value in info)
    path.write_text(
        f'VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, '
        f'OS=0x40004, fileType=1), kids=[StringFileInfo([StringTable("040904b0", [{fields}])]), '
        'VarFileInfo([VarStruct("Translation", [1033, 1200])])])',
        encoding='utf-8',
    )


def verify_archive(exe, expected_files):
    archive = CArchiveReader(str(exe))
    names = {path.replace('\\', '/') for path in archive.toc}
    for name in sorted(names):
        if not EXCLUDED.isdisjoint(part.lower() for part in name.split('/')):
            raise ValueError(f'Unexpected results in executable payload: {name}')
    included = {name for name in names if name.startswith('portable_files/')}
    if included != expected_files:
        raise ValueError(f'Unexpected bundled input files: {sorted(included ^ expected_files)}')
    needed = {'scipy/stats/_sobol_direction_numbers.npz', '_tcl_data/init.tcl', '_tk_data/tk.tcl',
              'beamline_core/assets/bessy_ii.png',
              'beamline_core/assets/workbench.ico', 'beamline_core/assets/workbench.png', 'beamline_core/assets/diodes.npz'}
    if not needed <= names:
        raise ValueError(f'Missing runtime files: {sorted(needed - names)}')
    print(f'Checked {len(included)} example and calibration files. No saved results in the bundle.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', help='Release tag, or omit to label a development build.')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist' / 'portable')
    args = parser.parse_args()
    if sys.platform != 'win32' or platform.machine().upper() != 'AMD64' or sys.maxsize <= 2**32:
        parser.error('Run this build with x64 CPython on Windows.')
    commit = git('rev-parse', 'HEAD').strip()
    version = args.version or f'dev-{commit[:12]}'
    slug = re.sub(r'[^A-Za-z0-9._-]+', '-', version).strip('.-')
    if not slug:
        parser.error('The version needs at least one filename-safe character.')
    name = f'BEAMLINE-Workbench-{slug}-win-x64'
    output = args.output.resolve()
    runtime_build = ROOT / 'build'
    runtime_build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=runtime_build, prefix='portable-') as scratch:
        stage = Path(scratch)
        inputs = stage_source(commit, stage)
        datas = stage_runtime(stage, version, slug, commit)
        version_file = stage / 'file-version.txt'
        write_version_info(version_file, version, name + '.exe')
        subprocess.run(
            [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onefile', '--console',
             '--hide-console', 'hide-early', '--noupx', '--name', name, '--version-file', str(version_file),
             '--specpath', str(stage), '--workpath', str(stage / 'work'), '--distpath', str(stage / 'dist'),
             '--icon', str(stage / 'src' / 'beamline_core' / 'assets' / 'workbench.ico'),
             '--paths', str(stage / 'src'),
             *(arg for source, target in datas for arg in ('--add-data', f'{source}:{target}')),
             str(stage / 'tools' / 'windows' / 'portable_entry.py')],
            cwd=stage, check=True,
        )
        exe = stage / 'dist' / (name + '.exe')
        verify_archive(exe, inputs)
        smoke_test(exe, stage, commit)
        output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exe, output / exe.name)
    print(f'Verified portable executable: {output / exe.name}')


if __name__ == '__main__':
    main()
