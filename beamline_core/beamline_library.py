"""User-defined groups of complete RML input files."""

import json
import os
from pathlib import Path

from .json_io import _atomic_json


def rml_path_key(path):
    return os.path.normcase(str(Path(path).expanduser().resolve()))


def load_beamline_library(path):
    try:
        groups = json.loads(path.read_text(encoding='utf-8'))['groups']
        return validate_beamline_library(groups)
    except FileNotFoundError:
        return {}


def validate_beamline_library(groups):
    cleaned = {}
    group_names = set()
    for group, variants in groups.items():
        name = group.strip()
        if not name or name.casefold() in group_names or not variants:
            raise ValueError('Enter a unique beamline name and add at least one RML.')
        group_names.add(name.casefold())
        cleaned[name] = {}
        labels, paths = set(), set()
        for label, path in variants.items():
            label = label.strip()
            file = Path(path).expanduser().resolve()
            key = rml_path_key(file)
            if not label or label.casefold() in labels or key in paths:
                raise ValueError('Each variant needs its own name and RML file.')
            if file.suffix.lower() not in ('.rml', '.xml'):
                raise ValueError(f'{file.name} must be an RML or XML file.')
            cleaned[name][label] = str(file)
            labels.add(label.casefold())
            paths.add(key)
    return cleaned


def save_beamline_library(path, groups):
    groups = validate_beamline_library(groups)
    _atomic_json(path, {'groups': groups})
    return groups


def find_beamline_variant(groups, path, preferred=''):
    if not path:
        return '', ''
    key = rml_path_key(path)
    for group in dict.fromkeys((preferred, *groups)):
        for label, rml in groups.get(group, {}).items():
            if rml_path_key(rml) == key:
                return group, label
    return '', ''
