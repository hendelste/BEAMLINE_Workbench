"""Public API for BEAMLINE Workbench.

The package currently exposes the stable scientific and RML workflows from
the application module. Importing this module does not start the GUI.
"""
from pathlib import Path
from ._application import (
    AdaptiveSurrogate,
    BeamlineInfo,
    CalculationCancelled,
    GratingInfo,
    GridPoint,
    GridValue,
    RayUIError,
    RayUIProcessClosedError,
    RayUITimeoutError,
    ScanJob,
    ScanResult,
    ValidationReport,
    build_grid_points,
    build_dipole_jobs,
    build_overlap_reference_jobs,
    cff_grid,
    energy_grid,
    inspect_rml,
    load_result,
    make_energy_grid,
    run_adaptive_survey,
    run_scan,
    save_result,
    validate_config,
    inspect_beamline as _inspect_beamline,
    inspect_grating as _inspect_grating,
)

__version__ = "0.210"

__all__ = [
    "AdaptiveSurrogate", "BeamlineInfo", "CalculationCancelled", "GratingInfo",
    "GridPoint", "GridValue", "RayUIError", "RayUIProcessClosedError",
    "RayUITimeoutError", "ScanJob", "ScanResult", "ValidationReport",
    "build_grid_points", "build_dipole_jobs",
    "build_overlap_reference_jobs", "cff_grid", "energy_grid", "inspect_beamline",
    "inspect_grating", "inspect_rml", "load_result", "make_energy_grid",
    "run_adaptive_survey", "run_scan", "save_result", "validate_config", "__version__",
]


def inspect_beamline(path):
    """Inspect one RML file and return its :class:`BeamlineInfo` summary."""
    return _inspect_beamline(Path(path))


def inspect_grating(path):
    """Inspect a grating definition from an RML file."""
    return _inspect_grating(Path(path))


