"""Write settings and metadata atomically."""
import json
import os
import tempfile
from pathlib import Path


def _atomic_json(path, payload):
    _atomic_bytes(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True).encode('utf-8'))


def _atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode='wb', dir=path.parent,
                                         prefix='.'+path.name+'.', suffix='.tmp', delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
