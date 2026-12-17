"""Compatibility launcher for source checkouts and Spyder."""
from pathlib import Path
import sys

_source = Path(__file__).resolve().parent / 'src'
if _source.is_dir():
    sys.path.insert(0, str(_source))

if __name__ == '__main__':
    import multiprocessing
    from beamline_workbench import main
    multiprocessing.freeze_support()
    raise SystemExit(main())
else:
    # Present the real package to imports and importlib.resources in checkouts.
    from importlib.util import spec_from_file_location
    _init = _source / 'beamline_workbench' / '__init__.py'
    __spec__ = spec_from_file_location(__name__, _init,
                                     submodule_search_locations=[str(_init.parent)])
    __loader__ = __spec__.loader
    __file__ = str(_init)
    __path__ = [str(_init.parent)]
    exec(compile(_init.read_bytes(), str(_init), 'exec'))
