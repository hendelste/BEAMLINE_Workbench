# RayPyNG integration validation

Validated on macOS with the installed RAY-UI and the published RayPyNG 2.0.0a3 wheel. The adapter and comparison tooling are implemented; the full cross-platform scientific validation stage remains open.

## Recorded evidence

- Original 168-test regression suite and numerical reference validator pass. Saved reference data is unchanged.
- Thirteen backend contracts, seven packaging contracts, and three live external integration tests pass. External tests cover both transports, normalization, a complete scan with callbacks and result reload, and timeout cleanup.
- Wheel and source distribution build successfully. The installed wheel passes CLI, resources, source-worker, and cancellation smoke checks outside the repository.
- 124 successful point trials are retained in [machine-readable results](tracing-results.json). The eight ENERGIZE external failures remain explicit.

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

The installed RAY-UI rejects the ENERGIZE undulator parameter `photonEnergyAtNthHarmonic`. Both external clients fail at the same required energy readback. Internal ENERGIZE runs succeed. This is a source-capability limit of this external installation; external ENERGIZE validation remains outstanding.

RayPyNG adds a Python supervisor process and imports its dependencies, explaining extra startup time and memory in these short traces. Persistent-worker scan throughput must be measured separately with `--scan-config`; a real one-point RayPyNG scan also passed callbacks, memory admission, and saved-result reload.

The first campaigns used separate initially empty warm-cache directories, so their first warm trial was a warmup. This limitation is retained in the JSON notes. The current benchmark reuses the first cold directory for warm trials. Every point trial still starts a fresh external process.

Windows and Linux CI jobs are configured for contracts, packaging, and optional-release imports. Their external RAY-UI checks have not run here. Further convergence, analytical focus and measured dispersion sweeps, tighter source/efficiency confidence bounds, and comparisons at matched accuracy remain outstanding. The existing GUI and default backend remain unchanged.

## Reproduction

See [backend setup and commands](RAYPYNG.md). Raw requests, RML fixtures, logs and NPZ ray arrays remain under `build/raypyng-*`; compact measurements and comparisons are committed in `docs/tracing-results.json`.
