# RayPyNG tracing backend

Install with Python 3.12 or newer:

```sh
python -m pip install 'beamline-workbench[raypyng]'
```

This extra pins `raypyng==2.0.0a3`. Its dependency metadata requires Python
3.12 even though its package description mentions 3.10. The base Workbench
continues to support Python 3.10+. RayPyNG imports only when selected. The
portable frozen desktop build uses the existing direct client; install the
Python package to use this adapter.

RAY-UI must be installed separately. Pass its launcher as `ray_executable`;
this dependency does not install RAY-UI. Supported launchers are
`rayui-background.exe` on Windows, the application executable on macOS, and
`rayui-background` or `rayui.sh` on Linux. Native Linux Qt launchers may need
`xvfb-run` without a display. The adapter checks for the native
parameter/results API and `RawRaysOutgoing` export support at startup. Older
XML-only installations remain accessible through `engine='rayui'`.

## Python and command line

```python
from beamline_workbench.api import default_config, plan_scan, run_scan, save_result

config = default_config()
config.update(rml_path='/path/to/beamline.rml',
              ray_executable='/path/to/RAY-UI/launcher',
              output_dir='/path/to/results')
plan = plan_scan(config, engine='raypyng')
bundle = run_scan(config, engine='raypyng')
path = save_result(bundle, config['output_dir'])
```

`engine` accepts `rayui` (the unchanged default), `internal`, or `raypyng`.
The existing positional event, cancellation-file, and preview callbacks are
preserved. Planning inspects inputs and caches without launching RAY; live
capabilities are checked when the adapter starts. Independent concurrent scans
require separate Python processes. Backend selection does not add GUI controls.

```sh
beamline-workbench --config settings.json --plan raypyng
beamline-workbench --headless --config settings.json --engine raypyng
beamline-workbench --headless --config settings.json --engine internal
```

Both external clients use Workbench's scan scheduler, source selection, RML
preparation, optics settings, and analysis. RayPyNG supplies the process and
command API, without its own simulation pool, RayX, or GraxPy efficiency
corrections. Backend identity/version separates source-profile and point caches.
Changing backend invalidates old unidentified cache contexts; original reference
outputs remain unchanged. RayPyNG cache filenames also have a release suffix.
Use separate result directories to retain bundles from each backend, since saved
result filenames retain the existing naming convention.

Blocking RayPyNG calls run in a supervised Python child. Workbench polls
cancellation while waiting and applies existing command, trace, export, and
startup deadlines. Closing attempts graceful quit, then terminates/kills only
captured process identities. Memory leases remain reserved when tree cleanup
cannot be verified. No legacy transport fallback is silently selected.

## Common point interface

```python
from pathlib import Path
from beamline_core.tracing import TraceRequest
from beamline_workbench.api import trace_point

request = TraceRequest(Path(config['rml_path']), 500., 16384,
                       ('DetectorAtFocus',),
                       parameters={'c_factor': 2.25},
                       optics={'optics_mode': 'fast'})
result = trace_point(request, config, engine='raypyng')['DetectorAtFocus']
```

Results contain local transverse XY coordinates in mm, energies in eV,
dimensionless weights, absolute photon weights in photons/s, source flux,
emitted/surviving counts, metrics, and timings. Dimensionless weights equal
absolute photon weights times the emitted count divided by source flux; they
are importance weights, not necessarily probabilities in [0,1]. The result
type also supports explicitly absent absolute flux and normalizes supplied
nonzero directions to unit vectors. This footprint interface does not export
directions: `directions` is `None`, and the local frame is named explicitly.

Point comparisons use a 0.1% full source energy band. Other bandwidths and
explicit seeds are rejected rather than ignored. `replicate` chooses independent
internal Sobol scrambles; external seeds remain controlled by RAY. Supported
request overrides are `c_factor` and `optics_mode`. A harmonic must be a positive
integer and can be selected only for an undulator source; dipole requests must
leave `harmonic=None`. Multiple observation planes
currently retrace independently, so their rays are not paired. Point requests
use the existing internal and direct trace paths with the same shared analysis.

## Reproducing comparisons

```sh
python benchmarks/compare_tracers.py --ray /path/to/launcher \
  --output build/tracer-comparison --rays 16384 65536 --repetitions 5
```

The manifest `benchmarks/tracing_cases.json` fixes inputs and tolerance policy.
It constructs propagation, aperture, plane-mirror, focusing-mirror, and grating
fixtures from private copies of ELISA, then runs the full ELISA and ENERGIZE
beamlines and an accurate-optics ELISA case. Input hashes, private RMLs, requests,
raw ray arrays, metrics, logs, process-tree RSS, and phase timings are retained.
No fixture or expected reference output is rewritten.

Each trial uses one process and one numerical thread. Cold/warm labels describe
Workbench cache directories; OS file caches are uncontrolled. Every point trial
starts a fresh external process. These timings measure point transport and
startup, not persistent-worker full-scan throughput. Benchmark persistent-worker scans separately with:

```sh
python benchmarks/compare_tracers.py --scan-config settings.json \
  --ray /path/to/launcher --output build/scan-comparison \
  --rays 16384 65536 --repetitions 5
```

This saves full result bundles, total scan timings, per-point timing metadata,
and peak process-tree memory. Scan runs keep the configured adaptive policy;
use fixed ray counts when comparing fixed settings. Scan maps are retained for
scientific analysis rather than reduced to point-metric comparisons.

Repeated independent samples are compared with Welch confidence intervals.
A result is within criterion only when its whole interval fits the tolerance;
intervals crossing the tolerance are inconclusive. Sparse FWHM measurements are
reported as insufficient samples. Agreement alone is not analytical validation:
conservation and unclipped-propagation checks are recorded, and existing tests
independently verify the fixed-exit grating relation. Longitudinal focus sweeps,
measured dispersion, higher-ray convergence, and accuracy-matched full-scan
throughput remain necessary before selecting a future default backend.

To run the opt-in external lifecycle and normalization tests:

```sh
BEAMLINE_TEST_RAYUI=/path/to/launcher python -m unittest discover -s tests -p test_tracing_external.py
```

Without that variable, external tests report explicit skips. Cross-platform CI
runs the dependency-free contracts and verifies the optional release import on
Python 3.12. It does not claim that RAY-UI integration passed on hosted runners.
