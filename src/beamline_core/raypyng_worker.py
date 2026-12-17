"""Private JSON RPC process isolating blocking calls in RayPyNG 2.0.0a4."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys
import traceback


def _csv(values):
    output = io.StringIO()
    csv.writer(output, lineterminator='').writerow(values)
    return output.getvalue()


def main():
    output = sys.stdout
    runner = None
    def reply(**value):
        output.write('WORKBENCH_RPC '+json.dumps(value)+'\n')
        output.flush()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from .tracing import require_raypyng
            require_raypyng()
            from raypyng.runner import RayUIRunner, RayUIAPI
            path = Path(sys.argv[1])
            runner = RayUIRunner(ray_path=str(path.parent), ray_binary=path.name,
                                 background=path.name.lower() not in ('rayui-background','rayui-background.exe'),
                                 hide=sys.platform=='win32')
            if len(sys.argv)>2:
                launch=json.loads(sys.argv[2])
                # The pinned runner has no command/cwd injection API. Preserve
                # Workbench's Linux ELF/library isolation and xvfb launch exactly.
                runner._full_path=launch['command'][0]
                runner._options=launch['command'][1:]
                runner._hide=[]
                os.chdir(launch['cwd'])
            runner=runner.run()
            api = RayUIAPI(runner)
            # Delimit startup and reject old XML-only installations before scanning.
            api.getconfig('*')
            exports = api.export_items()
            if not any('RawRaysOutgoing' in item for item in exports):
                raise RuntimeError('RAY-UI must support the parameter/results API and RawRaysOutgoing exports; use engine="rayui" for legacy installations.')
        reply(ok=True, value=exports)
        for line in sys.stdin:
            if line.strip() == 'quit':
                with contextlib.redirect_stdout(sys.stderr):
                    api.quit()
                break
            request = json.loads(line)
            method, args = request['method'], request.get('args', [])
            if method == 'quit':
                break
            with contextlib.redirect_stdout(sys.stderr):
                if method not in ('load','save','trace','getparam','setparam','results','export'):
                    raise ValueError('Unsupported adapter operation: '+method)
                value = getattr(api,method)(*args)
                if value is False:
                    raise RuntimeError('RAY-UI rejected '+method)
                if method in ('getparam','setparam','results'):
                    value = _csv(value)
            reply(ok=True, value=value)
    except BaseException as error:
        reply(ok=False, error=str(error), traceback=traceback.format_exc())
        return 1
    finally:
        if runner is not None:
            runner.kill()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
