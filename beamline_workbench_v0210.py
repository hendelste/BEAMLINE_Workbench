"""Compatibility launcher for BEAMLINE Workbench 0.210."""
from beamline_workbench._application import *  # noqa: F401,F403
from beamline_workbench._application import main

if __name__ == "__main__":
    raise SystemExit(main())
