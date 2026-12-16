"""Workbench contamination films stored as portable RML comments."""

import json
import math
import xml.etree.ElementTree as ET

from .atomic_scattering import ATOMIC_INDEX


MATERIALS = {
    'C': ('Carbon (C)', 2.0),
    # Reference densities from the CXRO table of common materials.
    'H2O': ('Water (H₂O)', 1.0),
    'SiO2': ('Silica (SiO₂)', 2.20),
    'Al2O3': ('Alumina (Al₂O₃)', 3.97),
    **{symbol: (f'{name} ({symbol})', ATOMIC_INDEX[symbol][2]) for symbol, name in (
        ('Al', 'Aluminium'), ('Si', 'Silicon'), ('Cr', 'Chromium'), ('Fe', 'Iron'),
        ('Ni', 'Nickel'), ('Cu', 'Copper'),
    )},
}
DEFAULT = dict(enabled=False, material='C', density=MATERIALS['C'][1], thickness_nm=0.)
_PREFIX = ' Beamline Workbench contamination: '


def settings(enabled, material, density, thickness_nm):
    if not isinstance(enabled, bool):
        raise ValueError('Choose whether the contamination film is enabled.')
    if material not in MATERIALS:
        raise ValueError('Choose a supported contamination material.')
    def number(label, raw, *, allow_zero=False):
        try:
            value = float(str(raw).replace(',', '.'))
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0. or (value == 0. and not allow_zero):
            qualifier = 'non-negative' if allow_zero else 'positive'
            raise ValueError(f'Contamination {label} requires a finite {qualifier} value.')
        return value

    return dict(enabled=enabled, material=material,
                density=number('density', density),
                thickness_nm=number('thickness', thickness_nm, allow_zero=True))


def _comment(element):
    return next((child for child in element
                 if child.tag is ET.Comment and (child.text or '').startswith(_PREFIX)), None)


def read(element):
    comment = _comment(element)
    if comment is None:
        return None
    try:
        return settings(**json.loads(comment.text[len(_PREFIX):]))
    except (TypeError, ValueError) as error:
        raise ValueError(f'{element.get("name", "Optic")}: invalid Workbench contamination settings.') from error


def write(element, film):
    film = settings(**film)
    comment = _comment(element)
    if film == DEFAULT:
        if comment is not None:
            element.remove(comment)
        return
    body = _PREFIX + json.dumps(film) + ' '
    if comment is None:
        element.append(ET.Comment(body))
    else:
        comment.text = body


def active(film):
    return bool(film and film['enabled'] and film['thickness_nm'] > 0.)
