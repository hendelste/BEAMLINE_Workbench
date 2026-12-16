"""Optional local PTB Au and CXRO/Soufli Pt tables for optical comparisons."""

import hashlib
import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from beamline_core.atomic_scattering import ATOMIC_INDEX, atomic_scattering_table


DATA_DIRECTORY_ENV = 'BEAMLINE_OPTICAL_DATA_DIR'
REFERENCE_LABEL = 'Bundled Henke / CXRO'
TRIAL_LABEL = 'PTB Au (37.6–248.0 eV) · CXRO/Soufli Pt (25–778 eV)'


@lru_cache(maxsize=4)
def _read_trial_data(directory):
    # PTB: https://www.ocdb.ptb.de/download (Saadeh et al., OE.595748).
    # CXRO: https://henke.lbl.gov/optical_constants/sf/pt.nff (Soufli et al., 1.5067366).
    root = Path(directory)
    au_bytes = (root / 'Au_nk.txt').read_bytes()
    pt_bytes = (root / 'pt.nff').read_bytes()
    au = np.loadtxt(io.StringIO(au_bytes.decode('latin-1')), usecols=(0, 1, 2))
    pt = np.loadtxt(io.BytesIO(pt_bytes))

    # PTB tabulates wavelength in nm, 1-delta and beta, for a gold film.
    # Convert at the reference Au density so the tracer still applies the RML density.
    wavelength = 10. * au[:, 0]
    energy = 12398.419843320026 / wavelength
    _, mass, density, _ = ATOMIC_INDEX['Au']
    factor = 2.8179403262e-5 / (2. * np.pi) * wavelength**2 * density * 6.02214076e-1 / mass
    gold = np.column_stack((energy, (1. - au[:, 1]) / factor, au[:, 2] / factor))
    # Restrict Pt to the experimental part of the composite CXRO table.
    platinum = pt[(pt[:, 0] >= 25.) & (pt[:, 0] <= 778.)]
    tables = {}
    for symbol, data in (('Au', gold), ('Pt', platinum)):
        order = np.argsort(data[:, 0])
        data = data[order]
        if (len(data) < 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0.)
                or np.any(data[:, 2] < 0.)):
            raise ValueError(f'Invalid experimental optical constants for {symbol} in {root}.')
        baseline = atomic_scattering_table(symbol)
        lo, hi = data[0, 0], data[-1, 0]
        # Connect the measured range to the nearest bundled nodes on either side.
        keep = (baseline[0] < lo) | (baseline[0] > hi)
        merged = np.concatenate((baseline[:, keep].T, data))
        tables[symbol] = merged[np.argsort(merged[:, 0])].T
    fingerprint = hashlib.sha256(au_bytes + b'\0' + pt_bytes).hexdigest()
    return tables, 'ptb-au-soufli-pt-v1-' + fingerprint


def dataset_identity():
    directory = os.environ.get(DATA_DIRECTORY_ENV)
    return _read_trial_data(directory)[1] if directory else None


def dataset_label():
    return TRIAL_LABEL if dataset_identity() else REFERENCE_LABEL


def optical_scattering_table(symbol):
    directory = os.environ.get(DATA_DIRECTORY_ENV)
    if directory and symbol in ('Au', 'Pt'):
        return _read_trial_data(directory)[0][symbol]
    return atomic_scattering_table(symbol)
