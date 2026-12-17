"""Workbench version and writable application data location."""
import sys
from ._version import APP_VERSION
from .paths import data_dir

SCRIPT_VERSION = 'BEAMLINE Workbench ' + APP_VERSION
PORTABLE = getattr(sys, 'frozen', False)
# Compatibility alias: this is writable application data, never site-packages.
BASE_DIR = data_dir()
