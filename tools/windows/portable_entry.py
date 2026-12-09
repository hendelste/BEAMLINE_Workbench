"""Initialize a writable installation before importing the Workbench."""

import ctypes
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile


DATA_ENV = 'BEAMLINE_WORKBENCH_PORTABLE_DATA'


def copy_missing(source, destination):
    for bundled in source.rglob('*'):
        if not bundled.is_file():
            continue
        path = destination / bundled.relative_to(source)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(bundled, temporary)
            # Windows rename leaves an existing destination intact if another
            # instance has just seeded the same file.
            temporary.rename(path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)


def prepare_data(bundle):
    override = os.environ.get(DATA_ENV)
    if override:
        candidates = [Path(override).resolve()]
    else:
        release = json.loads((bundle / 'portable-release.json').read_text(encoding='utf-8'))
        local = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
        candidates = [
            Path(sys.executable).resolve().parent / 'BEAMLINE_Workbench_data',
            local / 'BEAMLINE_Workbench_Portable' / release['slug'],
        ]
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
            copy_missing(bundle / 'portable_files', directory / 'files')
            copy_missing(bundle / 'licenses', directory / 'licenses')
        except OSError as error:
            last_error = error
        else:
            os.environ[DATA_ENV] = str(directory)
            os.environ.setdefault('BEAMLINE_WORKBENCH_SETTINGS', str(directory / 'settings.json'))
            os.environ.setdefault('MPLCONFIGDIR', str(directory / 'matplotlib'))
            return
    raise OSError('Could not set up a writable Workbench data directory.') from last_error


def check_tk():
    import tkinter as tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    try:
        root.withdraw()
        figure = Figure(figsize=(2, 1))
        figure.add_subplot().plot([0, 1], [0, 1])
        FigureCanvasTkAgg(figure, master=root).draw()
    finally:
        root.destroy()
    print('Tk and Matplotlib canvas initialized.')


if __name__ == '__main__':
    multiprocessing.freeze_support()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding='utf-8', errors='backslashreplace', write_through=True)

    try:
        prepare_data(Path(sys._MEIPASS))
    except OSError as error:
        if len(sys.argv) == 1:
            ctypes.windll.user32.MessageBoxW(None, f'{error}\n{error.__cause__}', 'BEAMLINE Workbench', 0x10)
        else:
            print(error, file=sys.stderr)
        raise SystemExit(1) from error

    if sys.argv[1:] == ['--portable-check-tk']:
        check_tk()
    else:
        from beamline_workbench_v0600 import main

        raise SystemExit(main())
