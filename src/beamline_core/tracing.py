"""Backend-neutral trace data. Lengths are mm; energies eV; frames are explicit."""
from dataclasses import dataclass, field
from pathlib import Path
import sys
from importlib.metadata import version, PackageNotFoundError
import numpy as np

RAYPYNG_VERSION = '2.0.0a4'


def require_raypyng():
    if sys.version_info < (3, 12):
        raise RuntimeError('The raypyng backend requires Python 3.12+; the base Workbench supports Python 3.10+.')
    try:
        installed = version('raypyng')
    except PackageNotFoundError as error:
        raise RuntimeError('Install the optional backend with: python -m pip install "beamline-workbench[raypyng]"') from error
    if installed != RAYPYNG_VERSION:
        raise RuntimeError(f'This adapter requires raypyng=={RAYPYNG_VERSION}; found {installed}.')
    return installed


def backend_identity(engine):
    from ._version import APP_VERSION
    return dict(id=engine, version=RAYPYNG_VERSION if engine == 'raypyng' else APP_VERSION)


def validate_harmonic(source_type, harmonic):
    """Harmonic selection describes an undulator, never a dipole source."""
    if harmonic is None:
        return
    if not isinstance(harmonic,int) or isinstance(harmonic,bool) or harmonic < 1:
        raise ValueError('harmonic must be a positive integer or None.')
    if 'undulator' not in source_type.lower():
        raise ValueError(f'Harmonic selection requires an undulator source; this RML uses {source_type}.')


@dataclass(frozen=True)
class TraceRequest:
    rml_path: Path
    energy_ev: float
    ray_count: int
    observation_planes: tuple[str, ...]
    harmonic: int | None = None
    bandwidth_ev: float | None = None
    seed: int | None = None
    replicate: int = 0
    parameters: dict = field(default_factory=dict)
    optics: dict = field(default_factory=dict)

    def __post_init__(self):
        if not np.isfinite(self.energy_ev) or self.energy_ev <= 0 or not isinstance(self.ray_count,int) or isinstance(self.ray_count,bool) or self.ray_count < 1:
            raise ValueError('Positive energy and ray count required.')
        if not isinstance(self.replicate,int) or self.replicate < 0:
            raise ValueError('replicate must be a nonnegative integer.')
        if not self.observation_planes:
            raise ValueError('At least one observation plane is required.')


@dataclass
class TraceResult:
    positions_mm: np.ndarray
    directions: np.ndarray | None
    energies_ev: np.ndarray
    statistical_weights: np.ndarray
    emitted_count: int
    frame: str
    backend: dict
    timings: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    photon_weights_per_s: np.ndarray | None = None
    source_flux_per_s: float | None = None

    def __post_init__(self):
        self.positions_mm = np.asarray(self.positions_mm, dtype=float)
        self.energies_ev = np.asarray(self.energies_ev, dtype=float)
        self.statistical_weights = np.asarray(self.statistical_weights, dtype=float)
        n = len(self.energies_ev)
        for array, shape in ((self.positions_mm,(n,2)),
                             (self.energies_ev,(n,)),(self.statistical_weights,(n,))):
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError('Malformed ray array: wrong shape or nonfinite values.')
        if np.any(self.energies_ev <= 0) or np.any(self.statistical_weights < 0):
            raise ValueError('Invalid ray direction, energy, or statistical weight.')
        if self.directions is not None:
            self.directions = np.asarray(self.directions,dtype=float)
            if self.directions.shape != (n,3) or not np.isfinite(self.directions).all():
                raise ValueError('Malformed ray directions.')
            norms = np.linalg.norm(self.directions,axis=1)
            if np.any(norms == 0):
                raise ValueError('Zero ray direction.')
            self.directions = self.directions / norms[:,None]
        if self.emitted_count < n or not self.frame:
            raise ValueError('Invalid emitted count or missing coordinate frame.')
        if self.source_flux_per_s is not None and (not np.isfinite(self.source_flux_per_s) or self.source_flux_per_s < 0):
            raise ValueError('Invalid absolute source flux.')
        if self.photon_weights_per_s is not None:
            self.photon_weights_per_s = np.asarray(self.photon_weights_per_s,dtype=float)
            if (self.photon_weights_per_s.shape != (n,) or not np.isfinite(self.photon_weights_per_s).all()
                    or np.any(self.photon_weights_per_s < 0)):
                raise ValueError('Invalid absolute photon weights.')

    @property
    def surviving_count(self):
        return len(self.energies_ev)
