# Numerical and packaging validation

The baseline is upstream commit `bf005d1a100a3ad47ad263b62d680fa43031b49c`.
`benchmarks/reference.json` contains deterministic numerical outputs captured
from that original code, not the packaged implementation. It records versions,
platform, input hash, and tolerances (relative `1e-10`, absolute `1e-12`).
The cases cover PGM angles, dipole radiation, a sampled full source map and
spectrum, internal beam positions and source flux, silicon material properties,
and coated grating RCWA at two energies. They use deterministic existing
sampling. Structural shape changes and nonfinite values fail comparison.

Run from an editable installation:

```sh
python -m pip install -e ".[dev,cooling]"
python benchmarks/validate_reference.py
python benchmarks/run_regressions.py --report build/regressions.json
python -m unittest discover -s tests -p test_packaging.py
python -m build
```

The reference runner's `--capture` command is reserved for the original baseline
commit. Do not refresh fixtures or increase tolerances to accept a refactor.
New physics or intentionally changed results require explicit review and a
separate reference version. Runtime, timestamps, rendering, and archive byte
ordering are not numerical outputs.

The regression manifest lists the tracked tests from the original commit. It
excludes the untracked historical raypyng adapter test, which targets an obsolete
application. The initial local discovery included that untracked test: 169 tests,
1 failure, 13 errors, and 4 optional-FEM skips. Twelve errors were a Windows-only
`stat` constant accessed on macOS in history deletion; one failure compared a
resolved `/private/var` path with its `/var` alias. Packaging includes a portable
constant guard and a resolved-path assertion to address those platform issues.
Neither changes calculation code. Install the cooling extra to exercise FEM.

The existing regression tests supplement the frozen numerical cases with
transport, clipping, focusing, flux weighting, RCWA conservation, heat mapping,
thermal/deformation, cancellation, and saved-result checks. This is representative
regression coverage, not proof of equivalence for every possible simulation.
RAY-UI simulation equivalence requires an external RAY-UI installation and remains
outstanding when none is available. Randomized future comparisons must use matched
input rays or predefined statistical uncertainty criteria.

After building, install the wheel in a separate environment and run the following
scripts by their absolute paths from a directory outside the checkout:

```sh
python /path/to/checkout/benchmarks/smoke_installed.py
python /path/to/checkout/benchmarks/validate_reference.py
```

The installed smoke check exercises CLI/module entry points, seeded examples,
internal scan planning, an actual source worker, and cancellation. The numerical
reference runner reads fixtures from the checkout but imports the installed
calculation modules. Wheel and source distribution tests must also check that
example resources and icons are present. Build a wheel from the source archive
with `python -m pip wheel --no-deps dist/beamline_workbench-0.704.tar.gz`.

CI runs Python 3.10–3.13 on macOS, Windows, and Linux, including installed-wheel
checks and Tk startup. Windows portable packaging retains its separate workflow.
A green local macOS run does not establish Windows/Linux success; check those CI
jobs before release. Full interactive GUI workflow validation (open RML/results,
MonoDesign, progress, and cancellation) must be recorded separately from Tk startup.

## Local implementation validation (macOS, Python 3.12)

- All 168 original tracked regression tests passed with the cooling extra installed;
  no skips, failures, or errors.
- Seven packaging contract checks and the desktop import-boundary check passed.
- All nine numerical reference groups matched the original implementation.
- Wheel and source distribution built successfully; rebuilding a wheel from the
  source archive succeeded. Bundled resources and archive exclusions were checked.
- A separate virtual environment installed the built wheel and passed source worker,
  cancellation, entry point, preflight, and reference checks from `/tmp`. Numerical
  dependencies were shared with the development environment without processing its
  editable installation files; the application itself loaded from the wheel.
- Native desktop construction, example loading, and embedded MonoDesign startup passed with macOS window-server
  access outside the sandbox (the sandboxed attempt aborted with exit code 134).
  Full interactive GUI validation, external RAY-UI simulations, Windows portable
  builds, and the Windows/Linux/Python-version CI matrix are outstanding.
