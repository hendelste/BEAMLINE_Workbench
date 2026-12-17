# RayPyNG integration validation

Validated on macOS with the installed RAY-UI and the published RayPyNG 2.0.0a3 wheel. The adapter and comparison tooling are implemented; the full cross-platform scientific validation stage remains open.

## Recorded evidence

- Original 168-test regression suite and numerical reference validator pass. Saved reference data is unchanged.
- Fifteen backend contracts, seven packaging contracts, and three live external integration tests pass. External tests cover both transports, normalization, a complete scan with callbacks and result reload, and timeout cleanup.
- Wheel and source distribution build successfully. The installed wheel passes CLI, resources, source-worker, and cancellation smoke checks outside the repository.
- 132 valid successful point trials are retained in [machine-readable results](tracing-results.json). The original twelve ENERGIZE trials are retained separately as superseded invalid-input diagnostics.

## Higher-statistics ELISA comparison

Each backend used three independent 65,536-ray samples per cache condition, with six timed trials in total, one worker and one numerical thread. Internal scrambles repeat across cache conditions; confidence intervals are calculated separately for each condition. These are point timings including a fresh external process, not full-scan throughput. Host activity and OS file caches were uncontrolled.

| Backend | Mean transmission | Mean resolving power | Mean point time | Mean peak process-tree RSS |
|---|---:|---:|---:|---:|
| internal | 4.221% | 4489 | 0.306 s | 182.1 MiB |
| rayui | 4.243% | 4441 | 4.791 s | 417.7 MiB |
| raypyng | 4.259% | 4674 | 5.832 s | 547.2 MiB |

No high-statistics ELISA or focusing-mirror metric is flagged outside the preset criterion. Many confidence intervals remain inconclusive at the 2% relative or 2 µm centroid tolerance; this does not establish backend equivalence. Sparse FWHM measurements remain unavailable.

## Investigated differences and limits

Initial truncated fixtures retained detector world coordinates from the complete beamline, while RAY recomputed its detector from the preceding distance. They were rejected and rebuilt with explicit detector positions and axes. The corrected grating fixture retains the upstream reference axes required by the SX700. The corrected staged suite completes all 60 trials and passes conservation and unclipped-propagation checks.

One low-count focusing centroid comparison was flagged among 300 comparisons. At 65,536 rays the flag did not persist in either cache condition. With two low-count repetitions and many simultaneous comparisons, an isolated flag is not evidence of an optical-model discrepancy. It remains in the raw results; no tolerance or solver was changed.

The original ENERGIZE failure was a comparison setup error, not evidence that RAY-UI lacked a required feature. ENERGIZE uses a **Dipole** source, but the manifest incorrectly selected undulator harmonic 1, causing a request for the undulator-only `photonEnergyAtNthHarmonic`. The earlier installation-incompatibility attribution was wrong. The corrected manifest omits the harmonic, and the common point interface now rejects harmonic settings for non-undulator sources before launching RAY.

The corrected ENERGIZE case completes all twelve 4,096-ray trials (two repetitions per cache condition for each of the three backends) using `/Users/vadilonga/Applications/Ray-UI-development-latest/Ray-UI.app/Contents/MacOS/Ray-UI`. The executable SHA-256 is `dec60cd4a70c8e93d72f3d5d6098b39b997f62e02310f199a0c455dd35da2e8e`. Both external transports succeed, and all twelve flux-conservation checks pass. No numerical comparison is flagged outside its preset criterion, but 48 of 60 comparisons are inconclusive and six lack sufficient samples; these low-count runs establish execution, not tight numerical agreement. The three external integration tests also pass with this installation. Earlier ELISA and staged measurements in this document used the previous installation and were not regenerated.

RayPyNG adds a Python supervisor process and imports its dependencies, explaining extra startup time and memory in these short traces. Persistent-worker scan throughput must be measured separately with `--scan-config`; a real one-point RayPyNG scan also passed callbacks, memory admission, and saved-result reload.

The first campaigns used separate initially empty warm-cache directories, so their first warm trial was a warmup. This limitation is retained in the JSON notes. The current benchmark reuses the first cold directory for warm trials. Every point trial still starts a fresh external process.

Windows and Linux CI jobs are configured for contracts, packaging, and optional-release imports. Their external RAY-UI checks have not run here. Further convergence, analytical focus and measured dispersion sweeps, tighter source/efficiency confidence bounds, and comparisons at matched accuracy remain outstanding. The existing GUI and default backend remain unchanged.

## Reproduction

See [backend setup and commands](RAYPYNG.md). Raw requests, RML fixtures, logs and NPZ ray arrays remain under `build/raypyng-*`; compact measurements and comparisons are committed in `docs/tracing-results.json`.

## RayPyNG dependency update

The active dependency and runtime version guard now require `raypyng==2.0.0a4`.
The local release wheel matches the PyPI SHA-256
`c6649edc52c84d8bab1b93eeb0d5ea0f3189cd79548fc8b9f90d0269ce399449`.
The published metadata still requires Python 3.12+.

The comparison measurements above were collected with 2.0.0a3 and remain
labelled with that version. They were not regenerated for this dependency
update. With 2.0.0a4 installed, all 15 backend contracts, seven packaging
contracts, and three live RAY-UI integration tests pass. Speed tests were not
repeated.
