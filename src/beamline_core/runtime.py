"""Shared calculation control and worker startup."""

import os
from pathlib import Path
import subprocess
import sys
import threading


WORKBENCH_ENTRY = Path(__file__).resolve().parents[1] / 'beamline_workbench' / '__main__.py'


class CalculationCancelled(RuntimeError):
    """Cooperative cancellation after saving exact point checkpoints."""


def workbench_command(script, *arguments):
    if getattr(sys, 'frozen', False):
        return [sys.executable, *arguments]
    return [sys.executable, '-u', '-m', 'beamline_workbench', *arguments]


def worker_environment(**overrides):
    """Keep checkout workers on the GUI's source tree even in a run directory."""
    env = dict(os.environ, **overrides)
    # Spyder and the checkout launcher add src to sys.path in this process
    # only. A new python -m process needs that path at interpreter startup.
    source = WORKBENCH_ENTRY.parents[1]
    if not getattr(sys, 'frozen', False) and source.name == 'src':
        previous = env.get('PYTHONPATH')
        env['PYTHONPATH'] = str(source) + (os.pathsep + previous if previous else '')
    return env


_external_launch_lock = threading.Lock()


def launch_external_tracer(*args, **kwargs):
    if sys.platform != 'win32' or not getattr(sys, 'frozen', False):
        return subprocess.Popen(*args, **kwargs)

    import ctypes

    # Restore the normal Windows DLL search order for the separately installed RAY-UI.
    set_dll_directory = ctypes.windll.kernel32.SetDllDirectoryW
    set_dll_directory.argtypes = (ctypes.c_wchar_p,)
    with _external_launch_lock:
        set_dll_directory(None)
        try:
            return subprocess.Popen(*args, **kwargs)
        finally:
            set_dll_directory(sys._MEIPASS)
