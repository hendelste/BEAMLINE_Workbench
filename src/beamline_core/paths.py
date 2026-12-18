"""Installed resources and writable paths, without import-time filesystem writes."""
from importlib.resources import files
import os
from pathlib import Path
import shutil
import sys
import tempfile

from platformdirs import PlatformDirs

_DIRS = PlatformDirs('BEAMLINE_Workbench', appauthor=False)


def data_dir():
    if getattr(sys, 'frozen', False):
        return Path(os.environ['BEAMLINE_WORKBENCH_PORTABLE_DATA'])
    return Path(_DIRS.user_data_dir)


def cache_dir():
    if getattr(sys, 'frozen', False):
        return data_dir() / 'cache'
    return Path(_DIRS.user_cache_dir)


def settings_path():
    override = os.environ.get('BEAMLINE_WORKBENCH_SETTINGS')
    if override:
        return Path(override).expanduser()
    if os.name == 'nt':
        legacy = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    else:
        legacy = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    legacy = legacy / 'BEAMLINE_Workbench' / 'settings.json'
    return legacy if legacy.is_file() else Path(_DIRS.user_config_dir) / 'settings.json'


def prepare_examples():
    """Copy missing examples atomically; never overwrite a user's existing file."""
    destination = data_dir() / 'files'
    for number in range(1, 17):
        (destination / 'rml' / f'Section_{number:02d}').mkdir(parents=True, exist_ok=True)
    if getattr(sys, 'frozen', False):
        return destination  # The portable launcher seeds these before application startup.

    def copy_tree(source, target):
        for item in source.iterdir():
            output = target / item.name
            if item.is_dir():
                copy_tree(item, output)
            elif not output.exists():
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    with item.open('rb') as incoming:
                        shutil.copyfileobj(incoming, stream)
                try:
                    # Exclusive creation preserves edits even during concurrent startup.
                    try:
                        os.link(temporary, output)
                    except FileExistsError:
                        pass
                finally:
                    temporary.unlink(missing_ok=True)
    copy_tree(files('beamline_workbench').joinpath('resources', 'files'), destination)
    return destination
