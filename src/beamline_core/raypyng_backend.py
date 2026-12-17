"""RayPyNG transport with Workbench scheduling and verified process ownership."""
import json
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import threading
import time

from . import workbench_engine as engine
from .tracing import RAYPYNG_VERSION, require_raypyng


class RayPyNGClient(engine._RayBackgroundProtocolClient):
    _xml_backend = False
    native_weight_scale = None

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return self
        require_raypyng()
        if getattr(sys,'frozen',False):
            raise RuntimeError('RayPyNG requires the Python package installation; use the direct backend in the portable desktop build.')
        launch = engine.rayui_launch_spec(self.executable, engine._CONFIG)
        self.executable = launch['executable']
        self._lines = queue.Queue()
        self.process = engine.launch_external_tracer(
            [sys.executable, '-u', '-m', 'beamline_core.raypyng_worker', str(self.executable),
             json.dumps(dict(command=launch['command'],cwd=launch['cwd']))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0, env=launch['env'],
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if sys.platform=='win32' else 0)
        self._remember_owned_processes()
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        try:
            self._receive('startup', engine.STARTUP_TIMEOUT_S)
        except BaseException:
            self.close()
            raise
        with engine._ADAPTIVE_LOCK:
            engine._RAYUI_TRANSPORT_MODES.add(f'RayPyNG {RAYPYNG_VERSION} parameter/results API')
        return self

    def _receive(self, method, timeout):
        self._command_keyword = method
        self._command_started = self._last_heartbeat = time.monotonic()
        self._command_sequence += 1
        deadline = self._command_started + timeout
        while True:
            self._remember_owned_processes()
            engine._check_cancelled()
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise engine.CalculationCancelled('RayPyNG processing stopped.')
            now = time.monotonic()
            if now >= deadline:
                raise self._timeout_error()
            if now-self._last_heartbeat >= 2:
                self._status('waiting')
            try:
                line = self._lines.get(timeout=min(.1,deadline-now))
            except queue.Empty:
                continue
            if line is None:
                raise engine.RayUIProcessClosedError('RayPyNG worker closed: '+'\n'.join(self._tail))
            if not line.startswith('WORKBENCH_RPC '):
                continue
            response = json.loads(line[len('WORKBENCH_RPC '):])
            if not response['ok']:
                raise engine.RayUIError('RayPyNG '+method+': '+response['error']+'\n'+response.get('traceback',''))
            self.command_seconds[method] = time.monotonic()-self._command_started
            return response.get('value')

    def _rpc(self, method, args, timeout=None):
        self._write(json.dumps(dict(method=method,args=args)))
        return self._receive(method, engine.COMMAND_TIMEOUT_S if timeout is None else timeout)

    def command(self, keyword, arguments='', timeout_s=None):
        # Workbench quotes paths with forward slashes even on Windows.
        args = shlex.split(arguments)
        if keyword == 'trace':
            args = []
        value = self._rpc(keyword,args,timeout_s)
        if keyword == 'export':
            return ['export path: '+args[2]]
        return [value] if isinstance(value,str) else []

    def single_reply_command(self, keyword, arguments='', timeout_s=None):
        lines = self.command(keyword,arguments,engine.EXPORT_TIMEOUT_S if keyword=='export' else timeout_s)
        return lines[0] if lines else ''

    def supports_raw_tables(self, source):
        return False  # The release's portable CSV export is the comparison baseline.
