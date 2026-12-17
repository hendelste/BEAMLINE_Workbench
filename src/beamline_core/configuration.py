"""Parameter schema and validated scan settings."""
import math
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
import numpy as np

from .json_io import _atomic_json
from .gap_tuning import CUSTOM, LEGACY_PRESETS, ON_AXIS, PRESETS, REMOVED_BLUE_80, custom_offset
from .ray_paths import default_ray_launcher, resolve_rayui_executable
from .version import BASE_DIR, PORTABLE, SCRIPT_VERSION


CFF_VALUES = (1.1,1.25,1.5,1.75,2,2.25,2.5,3,4,5,6,8,10)
DEFAULT_PGM_C_STEP = .20
ENERGY_MIN_EV=50.0
ENERGY_MAX_EV=2000.0
ENERGY_STEP_EV=10.0
UNDULATOR_HARMONICS=(1,3,5,7)
_MAX_SCAN_GRID_CELLS = 2_000_000

PARAMETER_SCHEMA = []
def _setting(key, label, group, kind, default, help_text, choices=None, modes=None):
    row = dict(key=key, label=label, group=group, kind=kind, default=default, help=help_text)
    if choices is not None: row['choices'] = choices
    if modes is not None: row['modes'] = modes
    PARAMETER_SCHEMA.append(row)

_setting('rml_path', 'Beamline file (.rml)', 'Files', 'path',
         str(BASE_DIR/'files'/'ENERGIZE_SH.rml' if PORTABLE else BASE_DIR/'files'),
         'Select the RAY beamline file that defines the source, geometry, slits, gratings and coatings. A folder is also accepted: its only RML is selected automatically, or a file picker opens when several RML files are present.')
_setting('ray_executable', 'rayui-background', 'Files', 'path', default_ray_launcher(),
         'Windows: select rayui-background.exe. Linux: select rayui-background or the native rayui.sh launcher. Native rayui.sh is started with -b. The installed build is checked for the native parameter/results API; older builds use RAY-computed RML snapshots and CSV exports. The Linux build must support the source and optical-element types in your RML. An installation folder is also accepted. The standalone RAY solver is not this command interface.')
_setting('output_dir', 'Results folder', 'Files', 'path', str(BASE_DIR/'results'),
         'Folder for result bundles, numeric exports and reusable exact-point/source-spectrum caches. Each GUI run gets its own result subfolder. Reuse this folder to resume a compatible scan.')
_setting('diode_dir', 'Diode overrides (optional)', 'Files', 'path', '',
         'AXUV and GaAsP use built-in calibrations by default. To replace one or add AuPlate, select a folder containing AXUV.txt, GaAsP.txt or AuPlate.txt. Missing files leave built-in responses active. An invalid override disables that detector. Each table gives energy in keV in column 1 and the photon-to-nA conversion factor in column 2. A current is available within the energy range of its own calibration.')
_setting('mode', 'Calculation method', 'Scan', 'str', 'PRECISION',
         'PGM: PRECISION traces every available energy/c grid point; SURVEY interpolates between selected exact support points. DCM: both modes trace every available energy exactly, without a c axis. Adaptive ray counts remain available. The optical reflectivity model is a separate choice.', choices=('PRECISION', 'SURVEY'))
_setting('optics_mode', 'Optical reflectivity', 'Scan', 'str', 'fast',
         'For an internal ML-PGM scan, fast calculates the ML mirror reflectivity per ray and the ML grating efficiency for the central energy and design angle. Otherwise fast gives mirrors and gratings 100% reflection probability while retaining geometric clipping, apertures and slits. The Internal tracer uses the material response on optics with an enabled, positive-thickness contamination film in both modes. Crystal diffraction and foil attenuation remain active in either tracer. accurate uses the material/coating models defined in the RML. Existing active RML layer models are preserved.', choices=('fast', 'accurate'))
_setting('undulator_sync', 'Undulator synchronization', 'Source', 'str', ON_AXIS,
         'Global position of the monochromator on the harmonic. On-axis resonance is the default and is required for comparing tracers. RayUI couples the photon energy to the resonance.',
         choices=(*PRESETS, *LEGACY_PRESETS))
_setting('undulator_offset_ev', 'Custom offset from peak [eV]', 'Source', 'float', 0.,
         'Used with Custom. Positive values are on the high-energy flank of the source harmonic. Range −20 to +20 eV.')
_setting('energy_min_ev', 'Photon energy start [eV]', 'Scan', 'float', 50.0,
         'First photon energy in electronvolts. Use a positive value; this is the lower boundary of the energy scan.')
_setting('energy_max_ev', 'Photon energy stop [eV]', 'Scan', 'float', 2000.0,
         'Upper photon-energy boundary in electronvolts. The last point is the last complete energy increment that does not exceed this boundary.')
_setting('energy_step_ev', 'Energy increment [eV]', 'Scan', 'float', 10.0,
         'Spacing between successive photon-energy points. Smaller increments give finer curves and maps but require more exact traces in PRECISION and more source-spectrum queries in exact mode.')
_setting('refine_absorption_edges', 'Refine near absorption edges', 'Scan', 'bool', False,
         'Use accurate Internal optics and add exact energy points near absorption edges in the active RML. '
         'The base energy step still applies outside the edge windows.')
_setting('grating_line_density_l_mm', 'Grating line density [l/mm]', 'Scan', 'optional_float', None,
         'Read from the PGM grating lineDensity in the RML. Enter a positive groove density in lines per millimetre to override it for this scan. Leave blank to use the current RML value. The original RML remains unchanged; modified optics settings have a separate point cache.')
_setting('c_values', 'c factors', 'Scan', 'float_list',
         [*(round(1.1 + DEFAULT_PGM_C_STEP*i, 12) for i in range(45)), 10.],
         'Use the range controls to fill this list or enter values greater than 1, separated by commas or spaces. For continuous ML-PGM map coverage, use a c step of 0.20 or less. Internal ML-PGM maps can add local Bragg flank points between the entered rows.')
_setting('ml_bragg_wing_span_c', 'ML flank range ±Δc', 'Scan', 'float', 0.60,
         'Maximum range of the local Bragg refinement on either side of the RCWA setting. The existing base c grid still covers the full range. The Survey trace budget limits directly traced flank points.')
_setting('ml_bragg_wing_step_c', 'ML flank spacing Δc', 'Scan', 'float', 0.01,
         'Target c spacing for the Bragg band. The grating map uses extra points near the Bragg maximum and where efficiency varies steeply on the flanks. In Survey, the ray-trace budget can limit how closely adjacent flank points are traced.')
_setting('exit_slit_height_mm', 'Exit slit height [mm]', 'Scan', 'optional_float', None,
         'Optional vertical opening of a selected exit/energy slit, in millimetres. No exit slit is required for a scan, including DCM beamlines. Read from the RML; for example 0.05 mm is 50 micrometres. Leave blank to use the RML value. Zero closes an existing slit; it does not mean no slit. Other slits and apertures are not changed.')
_setting('exit_slit_element', 'Exit slit element', 'Scan', 'str', '',
         'Automatic selection uses a downstream slit clearly named Exit/Energy/Austrittsspalt, or a single neutral downstream slit. With multiple ambiguous slits, select the intended component explicitly. A horizontal or entrance slit is never chosen automatically merely because it is the last or narrowest slit.')
_setting('front_width_mm', 'Aperture width [mm]', 'Scan', 'optional_float', None,
         'Full horizontal opening of the Aperture Unit. Shared with Performance, Heatload and Broadband. Blank uses the RML opening. Zero closes the aperture.')
_setting('front_height_mm', 'Aperture height [mm]', 'Scan', 'optional_float', None,
         'Full vertical opening of the Aperture Unit. Shared with Performance, Heatload and Broadband. Blank uses the RML opening. Zero closes the aperture.')
_setting('rays_per_point', 'Rays per point', 'Scan', 'int', 300000,
         'Number of source rays in every directly calculated point. More rays improve sampling statistics, especially at weak transmission, but increase trace time and memory use. SURVEY selects exact points adaptively within Max traces and interpolates the rest; PRECISION traces the complete available entered grid.')
_setting('adaptive_rays', 'Adaptive rays', 'Scan', 'bool', False,
         'Adapt source rays independently at each exact energy/c point. Rays per point becomes the pilot count. Completed sample counts and, where available, per-ray weights determine estimated flux statistics. SURVEY still controls where points are traced. Internal adds independent batches and pools all samples. RayUI uses the latest complete pass.')
_setting('adaptive_target_error_pct', 'Target flux uncertainty [%]', 'Scan', 'float', 3.0,
         'Target estimated relative Monte Carlo standard uncertainty of flux, in percent. This is numerical sampling statistics, not an uncertainty of the RML/coating model. Weighted targets are verified only when per-ray weight statistics are available.')
_setting('adaptive_max_rays', 'Maximum rays per point', 'Scan', 'int', 5000000,
         'Internal limits cumulative source samples per point. RayUI limits rays in one adaptive pass. Already adequate cached results may contain more rays and are reused. Maximal passes and a between-pass time budget also bound work; an unmet target is explicitly reported.')
_setting('adaptive_quality_scope', 'Statistical target scope', 'Scan', 'str', 'flux',
         'flux checks the estimated flux sampling uncertainty. performance additionally requires a second pass and stable horizontal/vertical spot widths and resolving power. Successive-pass stability is a convergence diagnostic, not a calibrated confidence interval.',choices=('flux','performance'))
_setting('adaptive_min_rays', 'Minimum adaptive rays', 'Advanced', 'int', 10000,
         'Lower bound for the initial count. RayUI can also use this count when nearby results predict sufficient statistics. The pilot and maximum must be at least this value. Only used with Adaptive rays.')
_setting('adaptive_max_passes', 'Maximum adaptive passes', 'Advanced', 'int', 3,
         'Maximum passes per point, including the pilot. Internal pools independently sampled hits and recomputes all widths. RayUI uses its last complete trace.')
_setting('adaptive_metric_tolerance_pct', 'Metric convergence tolerance [%]', 'Advanced', 'float', 5.0,
         'Maximum relative change in spot widths and resolving power for the performance target. Internal compares the new independent batch with the pooled earlier samples. RayUI compares its two latest passes. It is a practical convergence check and is separate from the flux uncertainty estimate.')
_setting('adaptive_max_point_time_s', 'Adaptive point budget [s]', 'Advanced', 'float', 300.0,
         'Elapsed budget checked between adaptive passes. A running trace is not interrupted by this limit; the separate ray-trace timeout remains its hard communication deadline.')
_setting('harmonics', 'Undulator harmonics', 'Source', 'int_list', [1, 3, 5, 7],
         'Harmonic numbers to consider for a Gaussian Undulator source, for example 1, 3, 5, 7. Reachable ranges come from the RML for the internal tracer and from RAY for RayUI. This field is not used for a dipole source.')
_setting('source_selection_max_queries', 'Maximum source flux evaluations', 'Source', 'int', 20000,
         'Hard limit for comparing reachable harmonics at map energies and SURVEY refinement midpoints. Internal evaluates its detailed source model; RayUI queries source-only RAY spectra. If exceeded, the run stops before beamline traces. Narrow the range, increase ΔE, or raise this limit. Cached values avoid repeated evaluations but still count toward the limit.')
_setting('undulator_flux_range_decades', 'Overlap-curve flux range [decades]', 'Source', 'optional_float', 2.0,
         'Limits only additional lower-flux harmonic points used for overlap reference curves. It never removes a harmonic from the exact per-energy comparison: each map energy uses the configured available harmonic with the highest exact source flux. Blank, None or off keeps all overlap points.')
_setting('harmonic_overlap_points_per_side', 'Harmonic overlap samples / side', 'Source', 'int', 2,
         'Number of neighbouring energy-grid samples on each side of a dominant-harmonic switch where additional reference-c traces retain both harmonics. Use 0 to disable these extra overlap traces. This field is not used for dipole sources.')
_setting('ml_survey_use_monodesign', 'Use MonoDesign guide', 'Survey', 'bool', False,
         'Use a matching MonoDesign optical map for Internal ML-PGM surveys. The completed map reports whether the independent checks met the survey target.', modes=('SURVEY',))
_setting('survey_initial_ray_points', 'Additional starting traces', 'Survey', 'int', 24,
         'Additional exact support traces used to spread the initial survey over energy and c. Required reference/source anchors are added separately, so the initial stage can contain more traces than this number.', modes=('SURVEY',))
_setting('survey_max_ray_points', 'Maximum survey traces', 'Survey', 'int', 500,
         'One trace computes one energy/c position with the selected rays per point. This limit covers all new positions in the run, including base-grid points, refinement and validation. Compatible cached traces leave the budget available for other points. Use Preview workload to compare the budget with full local sampling.', modes=('SURVEY',))
_setting('survey_batch_size', 'New traces per survey round', 'Survey', 'int', 32,
         'Number of additional exact points requested in one adaptive round. The model ranks midpoint candidates by local gradient, prediction disagreement, distance from exact support and low-flux boundaries. Smaller batches let it redirect traces sooner; the fixed survey budget remains the hard ceiling.', modes=('SURVEY',))
_setting('survey_validation_points', 'Independent validation traces', 'Survey', 'int', 32,
         'Exact points reserved for the final accuracy check. They are excluded from model fitting until validation. Increase this count for broader validation coverage; these traces still count toward Maximum survey traces. Use 0 to omit the final held-out set.', modes=('SURVEY',))
_setting('survey_min_adaptive_rounds', 'Minimum survey rounds', 'Survey', 'int', 2,
         'Minimum number of adaptive refinement rounds before accuracy-based early stopping is allowed. The survey can still stop when the trace budget is exhausted or no untraced points remain.', modes=('SURVEY',))
_setting('survey_convergence_patience', 'Successful rounds to stop', 'Survey', 'int', 2,
         'Number of consecutive refinement rounds that must meet the target error before stopping early. Larger values make early stopping more cautious. The independent final validation remains a separate check.', modes=('SURVEY',))
_setting('survey_target_log10_error', 'Target interpolation error [log10]', 'Survey', 'float', 0.08,
         'Target 90th-percentile error on log10-transformed validation values. An error of 0.08 corresponds to a multiplicative factor of about 1.20; 0.04 is about 1.10. A target is not an accuracy guarantee. Check the reported independent validation errors.', modes=('SURVEY',))
_setting('survey_rbf_neighbors', 'Local interpolation neighbours', 'Survey', 'int', 64,
         'Maximum nearby exact support points used by the local radial-basis interpolation model; at least 3. More neighbours can smooth the model but increase fitting/prediction work. This setting is separate from the number of traced points.', modes=('SURVEY',))
_setting('survey_rbf_smoothing', 'Interpolation smoothing', 'Survey', 'float', 1e-06,
         'Nonnegative regularization of the survey interpolation model. Small positive values can reduce sensitivity to trace noise; 0 disables this regularization.', modes=('SURVEY',))
_setting('max_ray_processes', 'Parallel RAY workers', 'Execution', 'int', 0,
         'Requested concurrent RAY worker processes. Enter 0 or select Auto to use up to eight workers as the measured reference, respecting affinity, CPU quota and remaining points. Higher concurrency is tested up to the available physical CPU cores and retained only after a measured gain of at least 5%. Manual values such as 4 or 8 are retained. Actual CPU use and available RAM can reduce concurrent work; a fixed bytes-per-ray forecast does not set the runtime worker limit.')
_setting('ray_threads_per_worker', 'RAY thread limit / worker', 'Execution', 'int', 1,
         'Maximum OpenMP threads per RAY child process. Default 1 prevents competing workers from oversubscribing CPUs; 0 inherits the parent environment. This limit does not enable RAY internal multithreading and does not modify RAY preferences.')
_setting('max_jobs_per_ray_process', 'Restart after N completed points', 'Execution', 'int', 0,
         'Number of completed energy/c points before a RAY process closes and restarts. Adaptive passes at one point normally share one process. 1 releases retained RAY memory after every completed point and preserves the previously tested default. 0 keeps workers running. Larger values can reduce launch overhead but retain memory longer.')
_setting('max_retries_per_point', 'Retries after a failed trace', 'Execution', 'int', 2,
         'Maximum retries for a failed grid point, each after restarting that RAY worker. The first attempt is separate, so 2 allows up to 3 attempts. Use 0 to fail immediately after the first unsuccessful attempt.')
_setting('ray_start_stagger_s', 'Worker launch interval [s]', 'Execution', 'float', 0.15,
         'Minimum spacing in seconds between starting RAY processes. A small delay can avoid several heavy launches competing at once. Use 0 to allow immediate concurrent launches.')
_setting('checkpoint_interval', 'Save cache every N points', 'Execution', 'int', 5,
         'RayUI writes its exact-point cache at this interval. Internal commits every completed point. Completed points are also saved at the end and after a handled error or cancellation. Smaller values reduce possible work lost after an unexpected crash.')
_setting('startup_timeout_s', 'RML load timeout [s]', 'Advanced', 'float', 60.0,
         'Maximum seconds to wait for a RAY process to load the beamline file. A slow file system or large model can need a larger value. The run log still reports progress and waiting commands.')
_setting('command_timeout_s', 'RAY command timeout [s]', 'Advanced', 'float', 120.0,
         'Maximum seconds to wait for a parameter or result command. This is separate from the longer trace timeout. Increase only when the installed RAY version legitimately needs more time to answer.')
_setting('export_timeout_s', 'Ray-table export timeout [s]', 'Advanced', 'float', 600.0,
         'Maximum seconds allowed for a native export or binary ray-table transfer. Large SideView ray tables can take substantially longer than tracing. Separate from the 120-second parameter/result command timeout; live waiting messages and cancellation remain available.')
_setting('trace_timeout_s', 'Ray-trace timeout [s]', 'Advanced', 'float', 14400.0,
         'Maximum seconds allowed for one trace; 14400 is 4 hours. This is an upper limit, not a requested duration. Live waiting messages and cancellation remain available during a long trace.')
_setting('quit_timeout_s', 'Worker shutdown grace [s]', 'Advanced', 'float', 2.0,
         'Seconds allowed for a RAY process to exit after a normal quit request before the program terminates it. This also limits cleanup waits after errors or cancellation.')
_setting('flux_map_decades_below_max', 'Low-flux refinement range [dec]', 'Advanced', 'float', 4.0,
         'Number of sample-flux decades below the map maximum used to prioritise adaptive support-point refinement near the useful flux boundary. For example, 4 corresponds to 0.01% of the maximum. This controls survey sampling priority, not the displayed colour scale or the source-spectrum cutoff.', modes=('SURVEY',))
DEFAULT_CONFIG = {row['key']: row['default'] for row in PARAMETER_SCHEMA}
_CONFIG_KEYS = set(DEFAULT_CONFIG)
_CONFIG_LABELS = {row['key']: row['label'] for row in PARAMETER_SCHEMA}

def _as_sequence(value, cast):
    if isinstance(value, str):
        value = re.split(r'[;,\s]+', value.strip())
    if not isinstance(value, (list,tuple,np.ndarray)):
        raise ValueError('Expected a comma/space separated list.')
    answer=[]
    for item in value:
        if item == '': continue
        number=float(item)
        if not math.isfinite(number): raise ValueError('List values must be finite.')
        if cast is int and number != int(number): raise ValueError('Expected integer list values.')
        answer.append(cast(number))
    if not answer: raise ValueError('List must contain at least one value.')
    return sorted(set(answer))


def c_factors_from_range(start, stop, step, *, energy_points=1, include_stop=False):
    """Generate the c grid, optionally adding the exact Stop as a shorter last interval."""
    try:
        start, stop, step = (Decimal(str(value).strip().replace(',','.'))
                             for value in (start,stop,step))
        finite = all(math.isfinite(float(value)) for value in (start,stop,step))
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError('Enter numbers for c Start, Stop and Step.') from error
    if not finite:
        raise ValueError('c Start, Stop and Step must be finite.')
    if start <= 1 or stop < start or step <= 0:
        raise ValueError('Use c Start > 1, Stop ≥ Start and Step > 0.')
    max_points = _MAX_SCAN_GRID_CELLS//energy_points
    if stop-start >= max_points*step:
        raise ValueError('Scan grid exceeds two million cells; increase the energy or c step.')
    intervals, remainder = divmod(stop-start,step)
    tail = include_stop and remainder > 0
    count = int(intervals)+1
    if count+tail > max_points:
        raise ValueError('Scan grid exceeds two million cells; increase the energy or c step.')
    values = [float(start+index*step) for index in range(count)]
    if tail:
        values.append(float(stop))
    if round(values[0],9)<=1 or any(round(a,9)>=round(b,9) for a,b in zip(values,values[1:])):
        raise ValueError('Choose c values distinct at the scan precision of 1e-9.')
    return values

def resolve_rml_path(value):
    candidate = Path(str(value)).expanduser()
    if candidate.is_dir():
        matches = sorted(p for p in candidate.iterdir() if p.is_file() and p.suffix.lower()=='.rml')
        if len(matches)==1:
            return matches[0].resolve()
        if not matches:
            raise FileNotFoundError(f'No RML file found in folder: {candidate}')
        names=', '.join(path.name for path in matches[:8])
        raise ValueError(f'Several RML files are present. Select one file: {names}')
    if not candidate.is_file():
        raise FileNotFoundError(f'RML file not found: {candidate}')
    return candidate.resolve()

def validate_config(raw, require_files=False):
    if not isinstance(raw,dict): raise ValueError('Configuration must be a JSON object.')
    # Versions 0.100..0.103 stored one count per method and an optional source
    # override. Adopt the old active method's count once, then save only the
    # unified key. An explicit new key always wins, including when the old keys
    # are present in a configuration merged by an older caller.
    raw=dict(raw)
    if 'max_ray_processes' in raw and raw['max_ray_processes'] is None:
        raw['max_ray_processes'] = 0
    legacy_counts=('precision_number_rays','survey_number_rays')
    if 'rays_per_point' not in raw and any(key in raw for key in legacy_counts):
        method=str(raw.get('mode',DEFAULT_CONFIG['mode']))
        active='survey_number_rays' if method=='SURVEY' else 'precision_number_rays'
        legacy_default=300000 if method=='SURVEY' else 5000000
        raw['rays_per_point']=raw.get(active,legacy_default)
    # Legacy preferences sometimes marked optional detector calibration as mandatory.
    for key in (*legacy_counts,'source_mode','require_diode_files'):
        raw.pop(key,None)
    # Older saved configs may still carry these now-obsolete approximations.
    raw.pop('source_profile_mode',None)
    raw.pop('source_profile_points',None)
    if raw.get('diode_dir') is None:
        raw['diode_dir']=''
    if raw.get('undulator_sync') == REMOVED_BLUE_80:
        raw['undulator_sync'] = ON_AXIS
    unknown=set(raw)-_CONFIG_KEYS
    if unknown: raise ValueError('Unknown configuration parameters: '+', '.join(sorted(unknown)))
    cfg={}
    for row in PARAMETER_SCHEMA:
        key=row['key']; value=raw.get(key,row['default']); kind=row['kind']
        try:
            if kind=='bool':
                if isinstance(value,str):
                    if value.lower() not in ('true','false','1','0','yes','no'): raise ValueError('Expected true or false.')
                    value=value.lower() in ('true','1','yes')
                elif not isinstance(value,bool): raise ValueError('Expected a boolean.')
            elif kind=='optional_float':
                if value is None or str(value).strip().lower() in ('','none','off'):
                    value=None
                else:
                    value=float(value)
                    if not math.isfinite(value): raise ValueError('Must be finite or empty.')
            elif kind in ('int_list','float_list'): value=_as_sequence(value,int if kind=='int_list' else float)
            elif kind in ('float','int'):
                if key == 'undulator_offset_ev' and isinstance(value, str):
                    value = value.replace(',', '.')
                number=float(value)
                if not math.isfinite(number): raise ValueError('Must be finite.')
                if kind=='int' and number!=int(number): raise ValueError('Must be an integer.')
                value=int(number) if kind=='int' else number
            else: value=str(value).strip()
            if 'choices' in row and value not in row['choices']: raise ValueError('Choose '+', '.join(row['choices']))
        except (TypeError,ValueError,OverflowError) as error:
            if key == 'undulator_offset_ev' and raw.get('undulator_sync', ON_AXIS) != CUSTOM:
                cfg[key] = row['default']
                continue
            raise ValueError(f"{row['label']}: {error}") from error
        cfg[key]=value
    if cfg['undulator_sync'] == CUSTOM:
        cfg['undulator_offset_ev'] = custom_offset(cfg['undulator_offset_ev'])
    positive=('energy_min_ev','energy_max_ev','energy_step_ev','rays_per_point','source_selection_max_queries','survey_max_ray_points','survey_batch_size','survey_convergence_patience','survey_target_log10_error','checkpoint_interval','startup_timeout_s','command_timeout_s','export_timeout_s','trace_timeout_s','quit_timeout_s','flux_map_decades_below_max','adaptive_target_error_pct','adaptive_min_rays','adaptive_max_rays','adaptive_max_passes','adaptive_metric_tolerance_pct','adaptive_max_point_time_s','ml_bragg_wing_span_c','ml_bragg_wing_step_c')
    nonnegative=('undulator_flux_range_decades','harmonic_overlap_points_per_side','survey_initial_ray_points','survey_validation_points','survey_min_adaptive_rounds','survey_rbf_smoothing','max_ray_processes','ray_threads_per_worker','max_jobs_per_ray_process','max_retries_per_point','ray_start_stagger_s')
    for key in positive:
        if cfg[key]<=0: raise ValueError(f'{_CONFIG_LABELS[key]} must be positive.')
    if cfg['ml_bragg_wing_step_c']<1.e-9:
        raise ValueError('ML flank spacing Δc must be at least 1e-9 to distinguish the trace points.')
    if cfg['grating_line_density_l_mm'] is not None and cfg['grating_line_density_l_mm']<=0:
        raise ValueError('Grating line density must be positive or empty (RML value).')
    if cfg['exit_slit_height_mm'] is not None and cfg['exit_slit_height_mm']<0:
        raise ValueError('Exit slit height must be nonnegative or empty (RML value).')
    for key in ('front_width_mm', 'front_height_mm'):
        if cfg[key] is not None and cfg[key]<0:
            raise ValueError(f'{_CONFIG_LABELS[key]} must be nonnegative or empty (RML value).')
    if cfg['exit_slit_element'].strip().lower() in ('auto','automatic'):
        cfg['exit_slit_element']=''
    for key in nonnegative:
        if cfg[key] is not None and cfg[key]<0: raise ValueError(f'{_CONFIG_LABELS[key]} must be nonnegative.')
    if cfg['adaptive_min_rays']>cfg['adaptive_max_rays']:
        raise ValueError('Minimum adaptive rays must not exceed maximum rays per point.')
    if cfg['adaptive_rays'] and not cfg['adaptive_min_rays']<=cfg['rays_per_point']<=cfg['adaptive_max_rays']:
        raise ValueError('Initial rays per point must lie between the adaptive minimum and maximum.')
    if cfg['ray_threads_per_worker']>256:
        raise ValueError('RAY thread limit / worker must be between 0 and 256.')
    if cfg['adaptive_max_passes']>8:
        raise ValueError('Maximum adaptive passes must not exceed 8.')
    if cfg['adaptive_target_error_pct']>100 or cfg['adaptive_metric_tolerance_pct']>100:
        raise ValueError('Adaptive percentage targets must be at most 100%.')
    if cfg['survey_rbf_neighbors']<3: raise ValueError('RBF neighbours must be at least 3.')
    if cfg['energy_max_ev']<cfg['energy_min_ev']: raise ValueError('Maximum energy must be >= minimum energy.')
    if min(cfg['c_values'])<=1: raise ValueError('Every c value must be >1.')
    if min(cfg['harmonics'])<1: raise ValueError('Harmonic indices must be positive.')
    if not cfg['output_dir']: raise ValueError('Choose a results directory.')
    intervals=(cfg['energy_max_ev']-cfg['energy_min_ev'])/cfg['energy_step_ev']+1e-12
    if intervals>=_MAX_SCAN_GRID_CELLS//len(cfg['c_values']):
        raise ValueError('Scan grid exceeds two million cells; increase the energy step or reduce c values.')
    if require_files:
        cfg['rml_path'] = str(resolve_rml_path(cfg['rml_path']))
        cfg['ray_executable']=str(resolve_rayui_executable(cfg['ray_executable']))
        for key,label in (('rml_path','RML file'),('ray_executable','RAY background executable')):
            if not cfg[key] or not Path(cfg[key]).expanduser().is_file(): raise FileNotFoundError(f'{label} not found: {cfg[key]}')
        if cfg['mode']=='SURVEY':
            try:
                from scipy.interpolate import RBFInterpolator
            except ImportError as error:
                raise ImportError('SURVEY needs SciPy. Install scipy or choose PRECISION.') from error
    return cfg

def save_config(path, config):
    cfg=validate_config(config)
    _atomic_json(Path(path), {'application':SCRIPT_VERSION,'schema':1,'config':cfg})
    return str(Path(path).resolve())

def load_config(path):
    document=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(document,dict):
        raise ValueError('Configuration must be a JSON object.')
    return validate_config(document.get('config',document))
