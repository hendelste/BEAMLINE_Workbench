"""Module entry point, also used by calculation subprocesses."""
import multiprocessing
from . import main

if __name__ == '__main__':
    multiprocessing.freeze_support()
    raise SystemExit(main())
