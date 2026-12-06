# BEAMLINE Workbench 0.600

Desktop application for analysing synchrotron beamlines from RML files. The Workbench calculates ray paths, spectral transmission, resolving power, and the thermal load on optical elements. **Internal** is the default tracer. You can install **RAY-UI** separately and select it as an alternative.

## Updates since the v0.600 release

- **Simpler scan setup.** The active beamline is prominent in the header. **Energy curves** and **Energy/c maps** share controls for energy and c start, stop and step, the optics model, and **Standard** (300,000) or **Fine** (1.2 million) samples per point. **Precision** traces the reachable grid. **Survey** uses a budget for new traces, reuses compatible cached points and refines the grid adaptively. Detailed settings and custom grids are under **Advanced…**, with tooltips.
- **Multilayer PGM diagnostics.** **Trace On Bragg** finds an RCWA-based setting c(E) and traces it to the sample. Energy/c maps sample the Bragg band and its flanks. Choose **Transmission vs c** for a cross-section at a selected energy and its half-power crossings where resolved. Separate RCWA maps show M2 reflectivity and selected-order grating efficiency.
- **Transient Heatload.** Run a forward-and-reverse hysteresis scan or a one-way full scan with harmonic-dependent undulator tuning and configurable holds. Live and saved plots show absorbed power, moving footprints, temperature, hotspot position and beam performance. Blockwise Heatload sampling reduces worker memory use, and compatible operating-point loads can be reused when scan rate or hold time changes.
- **History and exports.** Browse saved calculations by beamline, reopen them, and see how much disk space their run folders use. Select several runs to delete together with a single confirmation and an estimate of the space recovered. Plot CSV exports offer Excel and Origin-compatible formats.

## Features

- **Side view** shows the RML geometry, traced rays with RMS divergence, or top and side schematics with a beam envelope, deflection angles, distances between elements, and a cumulative path-length scale. Export the schematic as a 16:9 PNG, PDF, or SVG.
- **Source**, **Energy curves**, and **Energy/c maps** show source radiation, transmission, flux at the sample, resolving power, and spot size.
- **Heatload** calculates absorbed power and power density. **Cooling & deformation** uses finite element analysis to calculate temperature and thermoelastic deformation. **Beam comparison** compares the focus, spot position, photon spectrum, and resolving power at one operating point with and without deformation. Both traces use the same initial broadband ray samples.
- **Broadband** shows spectra and footprints along the beamline.

### Thermal substrate materials

In **Heatload → Cooling & deformation**, choose an element and set its **FEM material**. Select **Material properties** to see its linear thermal expansion coefficient α(T) and thermal conductivity k(T). **Beam comparison → Optics & materials…** uses the same assignment for each optic in the current session. Heat absorption and reflectivity use the optical properties and coatings in the RML. Leave **k override** blank to use each material’s conductivity model.

- **Si** is the default and uses high-purity silicon data. [NIST expansion fit](https://trc.nist.gov/cryogenics/materials/Silicon/Silicon.htm), [TPRC conductivity table I-10](https://ntrs.nasa.gov/citations/19660014513).
- **Zerodur** uses approximate curves digitized from SCHOTT’s typical data, with conductivity anchored to the tabulated value at 20 °C. [SCHOTT catalog, Fig. 2.1](https://www.schott.com/en-au/products/zerodur/-/media/project/onex/products/z/zerodur/downloads/schott_zerodur_katalog_july_2011_en06.pdf#page=10), [SCHOTT TIE-43](https://media.schott.com/api/public/content/e540adfb2c56438f99a741a1deb5719f?download=true&v=b0f8a34a).
- **ULE** and **Cordierite** use expansion fits for a ULE mirror pair and a NEXCERA cordierite sample over 10–34 °C. Conductivity is approximated as constant at the room-temperature value for each. [Wagner et al., Tables 1–2](https://arxiv.org/html/2603.24247v1).
- **Al** uses 6061-T6 data, with NASA expansion data and TPRC conductivity estimates above 300 K. **Cu** uses OFHC copper with RRR 50, with SRM 736 expansion and TPRC high-purity copper conductivity data above 300 K. [NIST Al](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm), [NASA Al measurements](https://ntrs.nasa.gov/citations/20230018422), [NIST Cu](https://trc.nist.gov/cryogenics/materials/OFHC%20Copper/OFHC_Copper_rev1.htm), [SRM 736](https://tsapps.nist.gov/srmext/certificates/archives/736.pdf), [TPRC tables I-4 and I-15](https://ntrs.nasa.gov/citations/19660014513).

The thermal calculation conserves the absorbed watts during remapping and resolves the surface temperature on a finer grid than the thermoelastic FEM. The model uses a homogeneous isotropic cuboid with isothermal long side faces, constant elastic coefficients and adiabatic remaining faces. At high temperatures, cooling by thermal radiation and the real mount can affect the result.

Outside a material’s data range, the calculation holds α and k at their nearest endpoint values. A manual k override applies throughout. Cooling and Beam comparison mark results that use extrapolated properties. The **Material properties** plot shows the extrapolated sections as dashed continuations.

### Transient Heatload scans

Open **Heatload → Beam comparison** with an undulator PGM beamline. In SOTEXS, both scan dialogs let you select M1, M2 and the grating individually or together. Each selected optic begins in thermal equilibrium at the lower energy. The undulator K follows the active harmonic and nominal energy.

- **Transient Hysterese Scan** ramps up, holds, ramps down and holds again on one harmonic. The SOTEXS presets are 425–1200 eV, H1, c = 2.25, 100 eV/s, 2 s holds and a 25 eV maximum step. **Hysteresis difference** shows reverse minus forward at matching energies.
- **Transient Full Scan** starts from the Energy curves energy limits and the configured undulator harmonics, within the RML source tuning range. These inputs are editable. A single up-scan follows the strongest reachable harmonic estimated by the internal source model at each grid point. A change occurs at the first new-harmonic grid point or the end of the tuning overlap, whichever comes first. The thermal state carries over to the new harmonic at the same energy, where the hold is applied.

The calculation traces the broadband source through the nominal optics and conserves absorbed watts on a separate mesh for each selected optic. It integrates the moving heat load independently on each mesh and includes all selected deformations together in the focus trace. Both thermal variants use the same silicon model with ideal side cooling, room-temperature heat capacity and constant conductivity evaluated at the coolant temperature or set by **k override**. The thermoelastic calculation uses the silicon expansion curve. The heat capacity and density come from the [APS silicon data](https://www.aps.anl.gov/files/APS-sync/technical_bulletins/files/APS_1422140.pdf#page=4).

Both scans compare the undeformed, steady and time-dependent focus traces with matched broadband rays. The **View** menu offers **Power & footprints**, **Temperature & hotspot**, and individual plots for these quantities. **Full scan comparison** also offers each panel as a separate view. The CSV saved with the finished NPZ includes holds, active harmonic, source K, spot metrics, absolute energy centroids and passband hit counts.

**Export CSV** saves the data from the currently displayed plot. Choose **Excel (decimal comma)** for semicolon-separated columns or **Origin / international (decimal point)** for comma-separated columns. Plot CSVs include the panel, series and axis labels with units. Missing values are left blank.

For a supported multilayer premirror and grating pair, **Beam comparison** and both transient scans use **Bragg auto**. The heat load and optical traces share one PGM pose per energy, including during a harmonic change at fixed photon energy. Where the half-power bands do not overlap, the scan uses the setting with the highest combined M2 reflectivity and grating efficiency. **Bragg · transmission** shows the traced transmission to the sample. **Bragg · power & footprints** shows effective c, absorbed broadband power on M2 and the grating, and the interval containing the central 90% of absorbed power along each optic. The CSV also records the three grazing angles and the footprint coordinates.

The heat maps and paired ray traces run in parallel by energy using the configured worker limit. The temperature history is integrated in scan order. **Sampling** sets the broadband packet count for both the heat maps and the paired traces. **Optics** controls the target traces. Fast uses unit mirror reflectivity and selected-order grating efficiency for the standard SOTEXS optics. Accurate weights those rays with the RML optical response. Both settings calculate absorbed power with the physical RML response.

In Bragg mode, Fast uses the full multilayer mirror response and the grating efficiency at the nominal energy and angle. Accurate evaluates the grating response at each ray's energy and local angle. Both integrate all propagating grating orders for the heat balance.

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

Install RAY-UI separately to use the external tracer. Select its launcher under **Settings → Advanced → Workers and recovery**, or pass it at startup with `--ray`. Choose **RayUI (RML optics)** as the **Scan tracer** under **Advanced → Scan and optics**. Use `rayui-background.exe` on Windows. On Linux, use `rayui-background` or the supplied `rayui.sh` wrapper, which configures the bundled libraries.

### Try ENERGIZE

Open **Side view**, select **Internal**, and click **Trace beam** at **800 eV** and **c = 1.5**. The display switches to **Traced rays**. To create a figure for a slide, select **Schematic** under **Beam display** and click **Export figure**. Press **F1** to see help for the active tab.

## Results and tests

Set the output directory under **Settings → Files** or with `--output`. The default directory is `results/`. Git ignores both `results/` and `beamline_results/`. Open a saved calculation from **History**, or use the open button in the relevant calculation tab. [Example SOTEXS plots](figures/sotexs) are included separately.

Run the automated tests with the Python interpreter from the Workbench environment.

```bash
python -m unittest discover -s tests -v
```

To check the RAY-UI integration, use [validate_workbench_v0600.py](validate_workbench_v0600.py) or the [Docker test for Ubuntu 24.04](tests/ubuntu/Dockerfile). The [source file](beamline_workbench_v0600.py) documents the provenance of the embedded optical material data.
