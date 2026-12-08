"""Write rectangular data tables for spreadsheet and Origin import."""

import csv
import json
import math
import os
import tempfile
from contextlib import contextmanager
from numbers import Real
from pathlib import Path

import numpy as np


_TABLE_FORMATS = {
    'origin': (',', '.', 'utf-8-sig'),
    'excel': (';', ',', 'utf-8-sig'),
    'legacy-scan': (';', '.', 'utf-8-sig'),
    'ascii-origin': ('\t', '.', 'ascii'),
    'ascii-excel': ('\t', ',', 'ascii'),
}
_ASCII_SYMBOLS = str.maketrans({
    '°': 'deg', 'µ': 'u', 'μ': 'u', '²': '^2', '³': '^3',
    'α': 'alpha', 'β': 'beta', 'Δ': 'Delta', 'σ': 'sigma', 'ρ': 'rho',
    'θ': 'theta', 'ₚ': 'p', '·': ' * ', '×': 'x', '→': '->',
    '−': '-', '–': '-', '—': '-', '′': "'", '√': 'sqrt',
    '„': '"', '“': '"', '”': '"', '\u00a0': ' ', '\u202f': ' ',
    '\t': r'\t', '\r': r'\r', '\n': r'\n',
})


def _ascii_cell(value):
    if not isinstance(value, str) or value.isascii() and not any(char in value for char in '\t\r\n'):
        return value
    return value.translate(_ASCII_SYMBOLS).encode('ascii', 'backslashreplace').decode('ascii')


def _csv_cell(value, decimal, excel):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Real) and not isinstance(value, (int, bool)):
        if not math.isfinite(value):
            return ''
        number = str(value)
        # Excel stores up to 15 significant digits in a numeric cell.
        if excel and len(number.partition('e')[0].lstrip('-').replace('.', '')) > 15:
            number = format(value, '.15g')
        return number.replace('.', decimal)
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if excel and isinstance(value, str) and (
            value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n'))):
        return "'" + value
    return value


@contextmanager
def csv_table(path, header, *, profile=None):
    """Write a single header and replace the destination when complete."""
    path = Path(path)
    if profile is None:
        profile = 'ascii-origin' if path.suffix.lower()=='.txt' else 'origin'
    delimiter, decimal, encoding = _TABLE_FORMATS[profile]
    ascii_text = encoding == 'ascii'
    excel = profile.endswith('excel')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    columns = len(header)
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding=encoding, newline='', dir=path.parent,
                                         prefix='.table_', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle, delimiter=delimiter)
            writer.writerow([_ascii_cell(name) for name in header] if ascii_text else header)

            def write_row(row):
                cells = [_csv_cell(value, decimal, excel) for value in row]
                if len(cells) != columns:
                    raise ValueError(f'Table row has {len(cells)} values for {columns} columns.')
                if ascii_text:
                    cells = [_ascii_cell(value) for value in cells]
                writer.writerow(cells)

            yield write_row
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
