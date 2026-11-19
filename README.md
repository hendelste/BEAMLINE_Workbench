# BEAMLINE Workbench

Install the package and launch the Tk desktop application with `beamline-workbench`.
Use `beamline-workbench --help` for configuration, RML inspection, and headless scan options.

## Installation

Requires Python 3.10 or newer, NumPy, Matplotlib, and a Python build with Tcl/Tk for the desktop app. Install with `python -m pip install .`; install optional scientific survey interpolation and process monitoring support with `python -m pip install '.[all]'`. RAY itself is external: configure its `rayui-background.exe` path in the app or with `--ray`.

On macOS, run `./bootstrap-macos.sh` to check for Tk support, create or reuse the project `.venv`, install the package, and launch the app. Use `./bootstrap-macos.sh --setup-only` to prepare the environment without launching. If the existing `.venv` Python lacks Tk, the script keeps the old environment with a timestamped `.venv.without-tk.*` name and recreates `.venv` from an available Tk-enabled Python 3.12.

On Windows, run `.\bootstrap-windows.ps1` from PowerShell for the same setup and launch flow. Use `.\bootstrap-windows.ps1 -SetupOnly` to prepare without launching. The script checks the existing venv first, then tries the Python launcher (`py -3.12`, then `py -3`) and `python`/`python3`; if it must replace a venv without Tk, it preserves the old one with a timestamped `.venv.without-tk.*` name. If PowerShell blocks local scripts, run `Set-ExecutionPolicy -Scope Process Bypass` in that PowerShell window, then retry.

## Python API

```python
from beamline_workbench import inspect_rml, validate_config, run_scan, save_result

info = inspect_rml("path/to/beamline.rml")
config = validate_config({"rml_path": "path/to/beamline.rml"}, require_files=True)
results = run_scan(config)
save_result(results, "beamline_results")
```

The public API includes RML inspection, configuration validation, scan workflows, result loading/saving, and core scan/result data types. Importing the package does not open the GUI.

## Bundled data

Calibration and example files are installed as package data and resolved independently of the current working directory. A user-selected RML, calibration folder, and RAY executable can be configured explicitly.

`beamline_workbench_v0210.py` remains as a compatibility launcher for users of the original standalone script.
