"""Command-line and Spyder entry point for the Beamline Workbench."""

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from beamline_core.workbench_engine import (
    _SCAN_INTERNAL,
    _SCAN_RAY,
    RayBackgroundClient,
    RayUIError,
    ScanCancelled,
    _cli_json_safe,
    _worker_event,
    native_rayui_parameter_api,
    rayui_launch_spec,
    run_calculation_worker,
    run_heatload_worker,
    run_optimizer_worker,
    run_scan,
    run_sideview_trace_worker,
    run_source_trace_worker,
    scan_preflight,
)

from beamline_core import workbench_engine as _engine
from beamline_core.configuration import (
    DEFAULT_CONFIG,
    load_config,
    resolve_rml_path,
    validate_config,
)
from beamline_core.results import save_result
from beamline_core.rml import attach_result_rml, inspect_rml
from beamline_core.version import SCRIPT_VERSION


def __getattr__(name):
    """Retain the source import surface for scripts and notebooks."""
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return getattr(_engine, name)
    except AttributeError:
        from beamline_core import workbench_gui

        return getattr(workbench_gui, name)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='BEAMLINE Workbench – RML-based RAY scans with a desktop interface.')
    parser.add_argument('--version', action='version', version=SCRIPT_VERSION)
    parser.add_argument('--worker', metavar='REQUEST_JSON', help=argparse.SUPPRESS)
    parser.add_argument('--pgm-worker', metavar='REQUEST_JSON', help=argparse.SUPPRESS)
    parser.add_argument('--sideview-trace', nargs=2, metavar=('REQUEST_JSON','OUTPUT_JSON'),
                        help='Trace one beam diagnostic and export its compact SideView data')
    parser.add_argument('--source-trace',nargs=2,metavar=('REQUEST_JSON','OUTPUT_NPZ'),
                        help='Calculate detailed source radiation from RML parameters (RAY is not required)')
    parser.add_argument('--heatload',nargs=2,metavar=('REQUEST_JSON','OUTPUT_NPZ'),
                        help='Calculate broadband per-optic Heatload from RML geometry')
    parser.add_argument('--optimizer',nargs=2,metavar=('REQUEST_JSON','OUTPUT_JSON'),
                        help='Run a bounded exact-RAY operating-point optimization')
    parser.add_argument('--config', metavar='JSON', help='Load saved scan settings')
    parser.add_argument('--rml', metavar='RML', help='RAY beamline file (.rml)')
    parser.add_argument('--ray', metavar='LAUNCHER', help='Windows: rayui-background.exe; Linux: rayui-background or native rayui.sh / rayui (-b)')
    parser.add_argument('--output', metavar='DIR', help='Results and cache folder')
    parser.add_argument('--engine', choices=('rayui','internal','raypyng'), default='rayui',
                        help='Tracing backend for --headless; GUI defaults are unchanged')
    parser.add_argument('--headless', action='store_true', help='Run the scan without the desktop interface')
    parser.add_argument('--inspect', metavar='RML', help='Print all RML parameters as JSON; no RAY installation needed')
    primary = parser.add_mutually_exclusive_group()
    primary.add_argument('--plan', choices=('rayui','internal','raypyng'),
                         help='Print scan workload and compatible cache positions without tracing')
    primary.add_argument('--check-ray', metavar='LAUNCHER',
                         help='Check the RAY-UI launcher and report its background transport')
    parser.add_argument('--open', dest='result_path', metavar='NPZ', help='Open a saved result bundle in the interface')
    args = parser.parse_args(argv)
    if args.pgm_worker:
        from beamline_core.mono_design_engine import run_worker
        return run_worker(args.pgm_worker)
    if args.source_trace:
        return run_source_trace_worker(*args.source_trace)
    if args.heatload:
        return run_heatload_worker(*args.heatload)
    if args.optimizer:
        return run_optimizer_worker(*args.optimizer)
    if args.sideview_trace:
        return run_sideview_trace_worker(*args.sideview_trace)
    if args.worker:
        return run_calculation_worker(args.worker)
    try:
        if args.check_ray:
            config = load_config(args.config) if args.config else dict(DEFAULT_CONFIG)
            if args.output:
                config['output_dir'] = args.output
            launch = rayui_launch_spec(args.check_ray,config)
            launcher = launch['executable']
            if sys.platform.startswith('linux') and launcher.name not in ('rayui-background','rayui-background.exe'):
                transport = 'native parameters/results' if native_rayui_parameter_api(launch) else 'RML/CSV fallback'
            else:
                with RayBackgroundClient(launcher) as client:
                    # The help listing has no usual "help success" terminator.
                    client._command_keyword = 'help'
                    client._command_started = client._last_heartbeat = time.monotonic()
                    client._write('help')
                    deadline = client._command_started+10.
                    while not client._next_line(deadline).lstrip().startswith('load '):
                        pass
                transport = 'dedicated background client'
            print(json.dumps(dict(launcher=str(launcher), command=launch['command'],
                                  transport=transport),ensure_ascii=False,indent=2))
            return 0
        if args.inspect:
            print(json.dumps(_cli_json_safe(inspect_rml(Path(args.inspect))), ensure_ascii=False, indent=2))
            return 0
        config = load_config(args.config) if args.config else dict(DEFAULT_CONFIG)
    except (OSError, ValueError, RayUIError, ET.ParseError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    for option, key in ((args.rml, 'rml_path'), (args.ray, 'ray_executable'), (args.output, 'output_dir')):
        if option is not None:
            config[key] = option
    if args.plan:
        try:
            from .api import plan_scan
            print(json.dumps(plan_scan(config,engine=args.plan),ensure_ascii=False,indent=2))
            return 0
        except (OSError, ValueError, RuntimeError, ImportError, ET.ParseError) as error:
            print(f'Error: {error}',file=sys.stderr)
            return 1
    if args.headless:
        try:
            config = validate_config(config, require_files=args.engine != 'internal')
            input_path = resolve_rml_path(config['rml_path'])
            input_rml = input_path.read_bytes()
            from .api import run_scan as public_run_scan
            bundle = public_run_scan(config, event_callback=_worker_event, engine=args.engine)
            attach_result_rml(bundle['metadata'],input_path,input_rml)
            path = save_result(bundle, config['output_dir'])
            print(f'Result: {path}')
            return 0
        except (KeyboardInterrupt, ScanCancelled):
            print('Calculation cancelled; completed exact points remain cached.', file=sys.stderr)
            return 130
        except Exception as error:
            print(f'Error: {error}', file=sys.stderr)
            return 1
    try:
        from beamline_core.paths import prepare_examples
        prepare_examples()
        from beamline_core.workbench_gui import launch_gui

        launch_gui(initial_config=config if any((args.config,args.rml,args.ray,args.output)) else None, result_path=args.result_path)
    except Exception as error:
        print(f'Could not start the interface: {error}', file=sys.stderr)
        print('The desktop interface requires Tk and a graphical desktop. Use --help for command-line options.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
