# Backend development plan

## Goal and scope

Make the current BEAMLINE Workbench installable and reusable as a Python package, then integrate raypyng and GraxPy as alternative calculation backends so their results and performance can be compared with the internal implementations.

**The graphical user interface must remain unchanged throughout all three steps.** Preserve its appearance, controls, navigation, plots, and existing user workflows. Backend selection and benchmarking will be available through Python APIs, configuration, or developer commands without adding GUI controls. Internal wiring may change where necessary to connect the existing interface to the packaged backend.

Work on `codex/package-and-backend-comparison`, based on current `main`. Keep the three stages in separate, reviewable commits. The older `make-python-package` branch is a reference for useful ideas; current `main` is the implementation baseline.

This document defines the overall sequence. Detailed implementation planning for each step happens before that step begins.

## Step 0 — Capture reference results and validate every stage

Before changing application code, capture numerical reference outputs from commit `bf005d1a100a3ad47ad263b62d680fa43031b49c` and record the original tracked test results. Keep input fixtures, numerical tolerances, software versions, and reproducible commands with the reference. Never regenerate expected outputs from refactored code just to pass checks.

Validate existing results after packaging and after each backend integration. Match input rays and seeds where supported; otherwise use predefined statistical uncertainty criteria. Compare numerical arrays and meaningful physical metadata, not timestamps, temporary paths, archive bytes, or rendering differences. Use analytical checks and conservation laws in addition to implementation agreement. Preserve the existing backend's results even when new backends differ; measure and explain those differences separately.

Cover RML/configuration, source physics, internal tracing, PGM geometry, optical efficiencies, thermal/deformation calculations, and result round trips through reference cases and the tracked regression suite. Record unavailable optional dependencies and external RAY-UI cases as outstanding, never passed. Run cross-platform checks on macOS, Windows, and Linux. A numerical discrepancy must be investigated before accepting a stage.

## Step 1 — Python package

Establish a maintainable package structure around the current application and calculation engines, building on the existing `pyproject.toml` and GUI/engine separation.

- Define the importable package, supported public backend API, and application entry points.
- Preserve existing calculations and GUI behavior while organizing code and imports.
- Include required assets, example inputs, and calibration data in the distribution as appropriate; resolve installed resources independently of the working directory.
- Store writable settings, results, and caches outside installed package files.
- Define dependencies, optional extras, Python compatibility, and worker startup behavior.
- Document installation, desktop launch, and use of the calculation API without launching the GUI.

**Completion criteria:** build a wheel and source distribution; install and launch from outside the repository; exercise the public calculation API without starting the GUI; confirm that packaging preserves existing GUI workflows and numerical results on representative cases.

The next task is to develop the detailed plan for this step before implementation.

## Step 2 — raypyng integration and raytracer comparison

Add an optional raypyng adapter for running RAY-UI while retaining the internal tracer. Use the existing direct Workbench RAY-UI client as a reference during integration.

- Define common tracing requests and results, including units, coordinate conventions, source settings, ray weights, and backend metadata.
- Translate existing beamline inputs into raypyng workflows and normalize exported results for existing consumers.
- Handle external RAY-UI discovery, process lifecycle, cancellation, errors, and supported platforms in the backend.
- Compare the internal tracer, the existing direct RAY-UI client, and RAY-UI driven through raypyng on matched cases.
- Progress from propagation, apertures, and simple mirrors to gratings and representative complete beamlines. Separate geometry, source physics, and efficiency effects.
- Assess accuracy using analytical cases, convergence, and statistical uncertainty. Compare footprints, focus, transmission, flux, dispersion, and resolving power where applicable.
- Measure startup, tracing, export, analysis, total scan time, and memory with controlled process counts and cache conditions.

**Completion criteria:** a documented optional adapter and reproducible comparison reports that explain numerical differences and performance. Select backends through the Python API or configuration while preserving the GUI and its existing default behavior.

RAY-UI is an external installation requirement. Confirm raypyng's current API and platform support when planning this stage; do not assume that installing the Python dependency installs RAY-UI.

## Step 3 — GraxPy integration and grating efficiency comparison

Add an optional GraxPy adapter alongside Workbench's internal grating efficiency calculation. The distribution is named `graxpy`; its Python import is `grax`.

- Define common grating geometry, materials, coating stacks, polarization, incidence, diffraction orders, and efficiency results.
- Keep grating efficiency selection independent of the ray propagation backend. Specify supported combinations and prevent applying efficiency weights twice.
- Compare internal RCWA with GraxPy RCWA and, where suitable, GraxPy's Nevière solver.
- Start with smooth laminar and blazed profiles, then add coatings and multilayers. Match optical constants, densities, geometry, angle conventions, and polarization before attributing discrepancies to solvers.
- Study convergence with Fourier truncation and spatial discretization; compare selected-order and all-order efficiencies and energy balance where available.
- Measure initialization or compilation, repeated solves, sweeps, memory, and cache effects. Report runtime at comparable numerical accuracy as well as fixed-setting timings.
- Resolve optional dependency and Python version compatibility using the supported GraxPy release selected for the integration.

**Completion criteria:** a documented optional adapter and reproducible accuracy and performance reports, usable through the Python API or configuration with the existing GUI preserved.

## Shared comparison requirements

Record software versions, input files, physical assumptions, numerical settings, hardware, process/thread counts, random seeds where supported, and cache conditions. Retain machine-readable results and scripts so comparisons can be repeated. Use identical input rays where supported; otherwise compare matched source distributions with statistical uncertainties. Agreement between implementations alone does not establish accuracy.

Choose any future default backend changes only after reviewing the comparison evidence. No backend replacement or numerical model change is implied by packaging the application.

## Step 2 implementation status

The optional `raypyng==2.0.0a3` adapter, public backend selection, common
point-tracing interface, and reproducible comparison commands are implemented
on `codex/raypyng-backend`. See [setup and API documentation](docs/RAYPYNG.md)
and the [recorded validation report](docs/RAYPYNG_VALIDATION.md).

The original numerical references remain unchanged. Live macOS RAY-UI checks
pass, including scan/result round trips and timeout cleanup. Full scientific
validation remains open for Windows/Linux external runs, tighter confidence bounds,
focus/dispersion sweeps and accuracy-matched scan throughput remain outstanding.
This status does not authorize changing the default backend.

ENERGIZE now passes through both external clients with the user-selected latest
macOS RAY-UI installation. Its previous failure was a comparison-manifest error:
harmonic 1 had been assigned to a Dipole source. The manifest and source-type
validation are corrected; the earlier installation-incompatibility attribution
is withdrawn. See the updated validation report for retained diagnostics.
