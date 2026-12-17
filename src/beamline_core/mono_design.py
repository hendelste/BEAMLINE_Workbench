"""Command-line and Spyder entry point for MonoDesign."""

import argparse
import sys

from beamline_core import mono_design_engine as _engine
from beamline_core.mono_design_engine import (
    run_worker,
)


def __getattr__(name):
    """Retain the source import surface for scripts and notebooks."""
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return getattr(_engine, name)
    except AttributeError:
        from beamline_core import mono_design_gui

        return getattr(mono_design_gui, name)


def main(argv=None):
    parser=argparse.ArgumentParser(description="pgm_workbench 0.170")
    parser.add_argument("--worker",metavar="REQUEST_JSON",help=argparse.SUPPRESS)
    parser.add_argument("--config",type=str,help="Load a JSON parameter configuration at startup.")
    parser.add_argument("--output-dir",type=str,help="Root directory for calculation results.")
    parser.add_argument("--open-result",type=str,help="Display a saved PGM Workbench result without recalculating.")
    parser.add_argument("--run",action="store_true",help="Start a calculation after opening the window.")
    args,_unknown=parser.parse_known_args(argv)
    if args.worker:return run_worker(args.worker)
    from beamline_core.mono_design_gui import launch_gui

    return launch_gui(args)

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    # Do not terminate an interactive Spyder session after closing the GUI.
    status = main()
    if "--worker" in sys.argv:
        raise SystemExit(status)
