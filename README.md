# BEAMLINE Workbench 0.600

Desktop application for analysing synchrotron beamlines from RML files. The Workbench calculates ray paths, spectral transmission, resolving power, and the thermal load on optical elements. **Internal** is the default tracer. You can install **RAY-UI** separately and select it as an alternative.

## Features

- **Side view** shows the RML geometry, traced rays with RMS divergence, or a schematic with a beam envelope and a path-length scale. Export the schematic as a 16:9 PNG, PDF, or SVG.
- **Source**, **Energy curves**, and **Energy/c maps** show source radiation, transmission, flux at the sample, resolving power, and spot size.
- **Heatload** calculates absorbed power and power density. **Cooling & deformation** uses finite element analysis to calculate temperature and thermoelastic deformation. **Beam comparison** compares the focus, spot position, photon spectrum, and resolving power at one operating point with and without deformation. Both traces use the same initial broadband ray samples.
- **Broadband** shows spectra and footprints along the beamline.

## Installation and launch

The Workbench requires Python 3.10 or later with Tkinter. Run the commands from the project directory. The `[cooling]` extra installs `scikit-fem` for finite element calculations and beam comparisons with deformation. For the other features, `pip install -e .` is sufficient in your chosen Python environment.

**Windows with PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[cooling]"
.\.venv\Scripts\python.exe beamline_workbench_v0600.py --rml files/ENERGIZE_SH.rml
```

**Ubuntu or Debian**

Install `python3-venv` and `python3-tk` through your package manager if needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[cooling]'
.venv/bin/python beamline_workbench_v0600.py --rml files/ENERGIZE_SH.rml
```

### Set up RAY-UI

Install RAY-UI separately to use the external tracer. Select its launcher under **Settings → Files**, or pass it at startup with `--ray`. Use `rayui-background.exe` on Windows. On Linux, use `rayui-background` or the supplied `rayui.sh` wrapper, which configures the bundled libraries.

### Try ENERGIZE

Open **Side view**, select **Internal**, and click **Trace beam** at **800 eV** and **c = 1.5**. The display switches to **Traced rays**. To create a figure for a slide, select **Schematic** under **Beam display** and click **Export figure**. Press **F1** to see help for the active tab.

## Results and tests

Set the output directory under **Settings → Files** or with `--output`. The default directory is `results/`. Git ignores both `results/` and `beamline_results/`. Use **Open saved result…** to reopen local result files.

Run the automated tests with the Python interpreter from the Workbench environment.

```bash
python -m unittest discover -s tests -v
```

To check the RAY-UI integration, use [validate_workbench_v0600.py](validate_workbench_v0600.py) or the [Docker test for Ubuntu 24.04](tests/ubuntu/Dockerfile). The [source file](beamline_workbench_v0600.py) documents the provenance of the embedded optical material data.
