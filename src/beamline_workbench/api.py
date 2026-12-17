"""Supported backend API. No desktop imports or implicit calculation startup.

``run_scan`` retains the existing RAY-UI workflow and requires RAY-UI.
Use separate processes for concurrent scans. Result bundles and configuration
schemas are the same as those used by the desktop application.
"""
from copy import deepcopy

from beamline_core.configuration import load_config, save_config, validate_config
from beamline_core.results import load_result, save_result
from beamline_core.rml import inspect_rml

__all__ = ['default_config', 'load_config', 'save_config', 'validate_config',
           'inspect_rml', 'load_result', 'save_result', 'plan_scan', 'run_scan']


def default_config():
    from beamline_core.configuration import DEFAULT_CONFIG
    return deepcopy(DEFAULT_CONFIG)


def plan_scan(config, *, engine='rayui'):
    from beamline_core.workbench_engine import _SCAN_INTERNAL, _SCAN_RAY, scan_preflight
    engines = {'rayui': _SCAN_RAY, 'internal': _SCAN_INTERNAL}
    if engine not in engines:
        raise ValueError("engine must be 'rayui' or 'internal'")
    return scan_preflight(config, engines[engine])


def run_scan(config, event_callback=None, cancel_file=None, preview_callback=None):
    """Run the existing RAY-UI scan; callbacks and cancellation retain their semantics."""
    from beamline_core.workbench_engine import run_scan as execute
    return execute(config, event_callback=event_callback, cancel_file=cancel_file,
                   preview_callback=preview_callback)
