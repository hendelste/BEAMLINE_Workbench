"""Locate the RAY-UI background launcher."""
import os
import shutil
import sys
from pathlib import Path


def default_ray_launcher():
    if os.name == 'nt':
        name = 'rayui-background.exe'
        local = Path.home() / 'RAY-UI-development' / name
        return shutil.which(name) or (str(local) if local.is_file() else name)
    names = ('rayui-background', 'rayui.sh', 'rayui')
    return next((found for name in names if (found:=shutil.which(name))), names[0])


def resolve_rayui_executable(value,platform=None):
    """Resolve a RAY-UI launcher, preserving the Linux wrapper's Qt paths."""
    platform=platform or sys.platform;windows=platform.startswith('win')
    value=os.path.expandvars(str(value).strip());path=Path(value).expanduser()
    names=('rayui-background.exe',) if windows else ('rayui-background','rayui.sh','rayui')
    if path.is_dir():
        for relative in (*names,*['bin/'+name for name in names]):
            candidate=path/relative
            if candidate.is_file():return candidate.resolve()
        raise FileNotFoundError('No rayui-background / rayui.sh launcher in '+str(path))
    if not path.is_file() and path.name==str(path):
        found=shutil.which(value)
        if found:path=Path(found)
    if not path.is_file():raise FileNotFoundError('RAY-UI launcher not found: '+str(path))
    if path.name.lower().endswith(('-installer','-installer.run','-installer.exe')):
        raise ValueError('Run the RAY-UI installer first, then select the installed launcher or installation folder.')
    if path.name.lower() in ('ray','ray.exe','ray-tracing','ray-tracing.exe'):
        raise ValueError('Select rayui-background, not the standalone RAY solver.')
    if windows and path.name.lower() in ('rayui.exe','ray-ui.exe'):
        raise ValueError('On Windows select rayui-background.exe, the dedicated RAY-UI background server.')
    # In Unix installations the wrapper configures the bundled Qt libraries.
    if not windows and path.name.lower() in ('rayui','ray-ui'):
        wrapper=path.with_name('rayui.sh')
        if wrapper.is_file():path=wrapper
    return path.absolute()
