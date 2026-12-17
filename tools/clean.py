"""Remove regenerable project artifacts, preserving environments and user results.

Run from any directory with ``python /path/to/checkout/tools/clean.py``.
The current editable installation's src/*.egg-info metadata is preserved;
reinstalling is not required after cleanup.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def clean():
    targets = [ROOT / name for name in ('build', 'dist', '.pytest_cache', '__pycache__')]
    for name in ('src', 'tests', 'benchmarks', 'tools'):
        targets.extend((ROOT / name).rglob('__pycache__'))
    for path in sorted(set(targets)):
        if path.is_symlink():
            # Never follow an unexpected directory link outside the checkout.
            continue
        if path.is_dir():
            shutil.rmtree(path)
            print('Removed', path.relative_to(ROOT))


if __name__ == '__main__':
    clean()
