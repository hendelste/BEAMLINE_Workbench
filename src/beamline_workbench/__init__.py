"""BEAMLINE Workbench application and supported calculation API."""
from beamline_core.version import APP_VERSION as __version__

__all__ = ["__version__", "main"]


def main(argv=None):
    from .cli import main as cli_main
    return cli_main(argv)


def __getattr__(name):
    # Preserve the historical launcher import surface, loaded only on demand.
    if name.startswith('__'):
        raise AttributeError(name)
    from importlib import import_module
    if name in ('api', 'cli'):
        return import_module('.' + name, __name__)
    cli = import_module('.cli', __name__)
    return getattr(cli, name)
