"""Write rectangular numeric CSV tables for spreadsheet and Origin import."""

import csv
import json
import math
import os
import tempfile
from contextlib import contextmanager
from numbers import Real
from pathlib import Path

import numpy as np


_CSV_SEPARATORS = {'origin': (',', '.'), 'excel': (';', ',')}


def _csv_cell(value, decimal, excel):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Real) and not isinstance(value, (int, bool)):
        return str(value).replace('.', decimal) if math.isfinite(value) else ''
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if excel and isinstance(value, str) and (
            value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n'))):
        return "'" + value
    return value


@contextmanager
def csv_table(path, header, *, profile='origin'):
    """Write UTF-8 with a single header. Replace the destination when complete."""
    delimiter, decimal = _CSV_SEPARATORS[profile]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    columns = len(header)
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=path.parent,
                                         prefix='.csv_', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle, delimiter=delimiter)
            writer.writerow(header)

            def write_row(row):
                cells = [_csv_cell(value, decimal, profile=='excel') for value in row]
                if len(cells) != columns:
                    raise ValueError(f'CSV row has {len(cells)} values for {columns} columns.')
                writer.writerow(cells)

            yield write_row
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
