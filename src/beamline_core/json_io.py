"""Write settings and metadata atomically."""
import json
import os
import tempfile
from pathlib import Path


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.'+path.name+'.', suffix='.tmp', delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
