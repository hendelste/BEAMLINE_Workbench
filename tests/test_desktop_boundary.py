from pathlib import Path
import subprocess
import sys
import unittest


class DesktopBoundaryTests(unittest.TestCase):
    def test_worker_entry_points_do_not_import_tk_or_desktop_modules(self):
        project = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, "-B", "-c", """
import sys
from beamline_core import workbench_engine, mono_design_engine
from beamline_workbench import main
from beamline_core.mono_design import main as mono_main

desktop_modules = {
    'tkinter', 'matplotlib.pyplot', 'beamline_core.workbench_gui', 'beamline_core.mono_design_gui',
}
assert desktop_modules.isdisjoint(sys.modules), desktop_modules.intersection(sys.modules)
assert callable(main) and callable(mono_main)
"""],
            cwd=project, check=True, capture_output=True, text=True, timeout=30,
        )
