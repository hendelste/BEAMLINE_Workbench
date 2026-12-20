"""Reuse deterministic radiation before beamline-specific gap and aperture diagnostics."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

from .source_physics import calculate_source_radiation, source_radiation_parameters
from .version import SCRIPT_VERSION


def detailed_source(document, **options):
    from .workbench_engine import load_source_result, save_source_result, _json_native

    directory = options.get("tuning_cache_directory")
    if not directory:
        return calculate_source_radiation(document, **options)
    params = source_radiation_parameters(document, options.get("current_mA"))
    physical = {k: v for k, v in options.items()
                if k not in ("cancel_file", "event_callback", "tuning_cache_directory")}
    identity = (SCRIPT_VERSION, "radiation-v1", params, physical)
    key = hashlib.sha256(json.dumps(_json_native(identity), sort_keys=True).encode()).hexdigest()
    path = Path(directory) / f"radiation_{key}.npz"
    if path.is_file():
        try:
            result = load_source_result(path)
            meta = result["metadata"]
            if meta.get("radiation_key") == key:
                meta.update(rml_document=document, rml_sha256=document["rml_sha256"],
                            radiation_cache_hit=True, seconds=0.)
                return result
        except (OSError, KeyError, TypeError, BadZipFile, ValueError, EOFError):
            pass
    result = calculate_source_radiation(document, **options)
    result["metadata"].update(radiation_key=key, radiation_cache_hit=False)
    temporary = path.with_suffix("." + uuid4().hex)
    try:
        # Never persist downstream optics, gap tuning or harmonic contributions here.
        meta = dict(result["metadata"], rml_document={}, rml_sha256=None)
        save_source_result(dict(result, metadata=meta), temporary)
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        temporary.with_name(temporary.name + ".tmp").unlink(missing_ok=True)
    return result
