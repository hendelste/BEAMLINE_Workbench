"""Workbench version and installation location."""
from pathlib import Path
import os
import sys


APP_VERSION = "0.600"
SCRIPT_VERSION = "BEAMLINE Workbench " + APP_VERSION
PORTABLE = getattr(sys, 'frozen', False)
BASE_DIR = Path(os.environ['BEAMLINE_WORKBENCH_PORTABLE_DATA']) if PORTABLE else Path(__file__).resolve().parent.parent
