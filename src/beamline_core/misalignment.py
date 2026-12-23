"""Local optical response at one operating point, with finite apertures."""

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .widths import _point_width


FIELDS = ('translationXerror', 'translationYerror', 'translationZerror',
          'rotationXerror', 'rotationYerror', 'rotationZerror', 'slopeErrorSag', 'slopeErrorMer')
# Editor and model units are mm, mrad and arcsec, respectively.
ARCSEC = math.pi / 648000.
OPTIC_STEPS = np.array([.001] * 6 + [.1, .1])
FWHM_PER_SIGMA = math.sqrt(8. * math.log(2.))
LIMITING_PLANES = ('aperture', 'slit')


def transform_pose(origin, basis, offsets):
    """Apply local rigid-body increments about the stored optic pole."""
    rotation = Rotation.from_euler('zyx', offsets[..., 3:6][..., ::-1] * .001).as_matrix()
    return origin + offsets[..., :3] @ basis.T, basis @ rotation


def stencil(energy, element_count):
    steps = np.r_[np.full(3, .01), np.full(3, 1.e-6), energy * 1.e-5,
                  np.tile(OPTIC_STEPS, element_count)]
    diagonal = np.diag(steps)
    return steps, np.vstack((np.zeros(len(steps)), diagonal, -diagonal))


def sensitivity(values, steps):
    count = len(steps)
    return (values[1:count+1] - values[count+1:]).T / (2. * steps)


def quadratic_stencil(scales):
    """Four symmetric probes per pair, including the diagonal Taylor terms."""
    first, second = np.triu_indices(len(scales))
    steps = np.diag(scales)
    a, b = .5*steps[first], .5*steps[second]
    return first, second, np.vstack((a+b, a-b, -a+b, -a-b))


def quadratic_coefficients(values, first, second):
    plus, plus_minus, minus_plus, minus = np.split(values, 4, axis=0)
    # Diagonals store half of the second derivative, and cross terms store
    # the full mixed derivative. The evaluation uses scaled inputs.
    terms = plus - plus_minus - minus_plus + minus
    terms[first == second] *= .5
    return terms


def metrics(x, y, energies, weights, energy, *, dispersive, footprint=False, incident=None):
    """Use the same Gaussian-equivalent widths for the preview and point trace."""
    flux = float(weights.sum())
    effective = flux**2 / float(weights @ weights) if flux > 0. else 0.
    result = dict(spot_x=math.nan, spot_y=math.nan, resolution=math.nan, flux=flux,
                  effective=effective, center_x=math.nan, center_y=math.nan)
    if footprint:
        result['footprint'] = np.column_stack((x, y, weights))
    if incident is not None:
        result['incident_footprint'] = incident
    # Keep the original display and metrics. The alternate readout uses
    # the same weighted histogram and sample threshold as Trace point.
    width = _point_width(energies, weights, effective=effective) if dispersive else math.nan
    result['histogram'] = dict(spot_x=1000.*_point_width(x, weights, pad_empty_edges=True, effective=effective),
                               spot_y=1000.*_point_width(y, weights, pad_empty_edges=True, effective=effective),
                               resolution=energy/width if width > 0 else math.nan)
    if effective < 25.:
        return result
    values = np.column_stack((x, y, energies))
    center = np.average(values, axis=0, weights=weights)
    fwhm = FWHM_PER_SIGMA * np.sqrt(np.average((values - center)**2, axis=0, weights=weights))
    result.update(spot_x=1000.*fwhm[0], spot_y=1000.*fwhm[1],
                  resolution=energy/fwhm[2] if dispersive and fwhm[2] > 0. else math.nan,
                  center_x=1000.*center[0], center_y=1000.*center[1])
    return result


@dataclass
class PlaneResponse:
    element: dict
    positions: np.ndarray
    coefficients: np.ndarray


@dataclass
class ToroidCorrection:
    index: int
    phase: np.ndarray
    phase_coefficients: np.ndarray
    scales: np.ndarray
    first: np.ndarray
    second: np.ndarray
    plane_terms: list
    reference_slopes: np.ndarray

    def products(self, indices, geometry, slope_changes, errors):
        phase = displaced(self.phase[indices], self.phase_coefficients, geometry, slope_changes, errors, indices=indices)
        pose = np.broadcast_to(geometry[self.index], (len(indices), 6))
        slope = errors[self.index, indices]*self.reference_slopes
        for index, change in slope_changes:
            if index == self.index:
                slope += errors[index, indices]*change
        inputs = np.column_stack((phase, pose, slope)) / self.scales
        return inputs[:, self.first]*inputs[:, self.second]


def displaced(positions, coefficients, geometry, slope_changes, errors, *, indices=None):
    values = positions + np.einsum('doi,oi->d', coefficients[:, :, :6], geometry)
    for index, change in slope_changes:
        draws = errors[index] if indices is None else errors[index, indices]
        values += np.einsum('ni,di->nd', draws*change, coefficients[:, index, 6:])
    return values


@dataclass
class Preview:
    planes: list
    errors: np.ndarray
    spreads: np.ndarray
    energy: float
    spectrum: np.ndarray
    weights: np.ndarray
    dispersive: bool
    reference: dict
    toroid: ToroidCorrection | None = None
    reference_footprint: np.ndarray | None = None
    reference_incident: np.ndarray | None = None

    @property
    def description(self):
        return 'quadratic final toroid' if self.toroid is not None else 'linearized geometry'

    def evaluate(self, changes, accept, *, footprint=False):
        # Each plane sees the same source samples and the same slope draws.
        # Only the acceptance of the perturbed footprints is recomputed.
        accepted = np.ones(len(self.weights), dtype=bool)
        geometry = changes[:, :6]
        slope_changes = [(index, change) for index, change in enumerate(changes[:, 6:]) if np.any(change)]
        toroid = self.toroid
        incident = None
        target = self.planes[-1]
        for i, plane in enumerate(self.planes):
            xy = displaced(plane.positions, plane.coefficients, geometry, slope_changes, self.errors)
            if toroid is not None and i >= toroid.index:
                if i == toroid.index:
                    active = np.flatnonzero(accepted)
                    products = toroid.products(active, geometry, slope_changes, self.errors)
                xy[active] += np.einsum('ni,id->nd', products, toroid.plane_terms[i-toroid.index])
            if footprint and plane is target and plane.element['kind'] in LIMITING_PLANES:
                incident = np.column_stack((xy[accepted], self.weights[accepted]))
            accepted &= accept(plane.element, xy[:, 0], xy[:, 1])
        return metrics(*xy[accepted].T, self.spectrum[accepted], self.weights[accepted], self.energy,
                       dispersive=self.dispersive, footprint=footprint, incident=incident)


@dataclass
class RayFrame:
    origin: np.ndarray
    chief: np.ndarray
    transverse: np.ndarray

    def at(self, point):
        return RayFrame(self.origin + ((point-self.origin) @ self.chief)*self.chief,
                        self.chief, self.transverse)

    def project(self, position, direction):
        local = position-self.origin
        distance = -(local @ self.chief)/(direction @ self.chief)
        return np.column_stack(((local+distance[:, None]*direction) @ self.transverse,
                                direction @ self.transverse))

    def rays(self, phase):
        direction = phase[:, 2:]
        axial = np.sqrt(1.-np.sum(direction**2, axis=1))
        return (self.origin + phase[:, :2] @ self.transverse.T,
                direction @ self.transverse.T + axial[:, None]*self.chief)


@dataclass
class OpticalResponse:
    element: dict
    drift: float
    scales: np.ndarray
    center: np.ndarray
    linear: np.ndarray
    first: np.ndarray
    second: np.ndarray
    quadratic: np.ndarray
    changes_direction: bool

    def apply(self, phase, energy_offset, pose, kick):
        # omitting identically zero knobs also avoids expanding the large
        # entrance sample into products that must evaluate to zero.
        enabled = np.r_[np.ones(4, dtype=bool), pose != 0., np.any(kick, axis=0),
                        self.element['kind'] == 'grating']
        terms = enabled[self.first] & enabled[self.second]
        first, second = self.first[terms], self.second[terms]
        linear, quadratic = self.linear[enabled], self.quadratic[terms]
        result = np.empty((len(phase), 6))
        for start in range(0, len(phase), 4096):
            block = slice(start, start+4096)
            state = phase[block]
            position, direction = state[:, :2], state[:, 2:]
            axial = np.sqrt(np.maximum(1.e-20, 1.-np.sum(direction**2, axis=1)))
            position = position + self.drift*direction/axial[:, None]
            inputs = np.column_stack((position, direction, np.broadcast_to(pose, (len(state), 6)),
                                      kick[block], energy_offset[block])) / self.scales
            mapped = (self.center + np.einsum('ni,id->nd', inputs[:, enabled], linear) +
                      np.einsum('ni,id->nd', inputs[:, first]*inputs[:, second], quadratic))
            if self.changes_direction:
                result[block] = mapped
            else:
                result[block, :2] = mapped
                result[block, 2:4] = position
                result[block, 4:] = direction
        return result


@dataclass
class ComposedPreview:
    planes: list
    source_phase: np.ndarray
    errors: np.ndarray
    spreads: np.ndarray
    energy: float
    spectrum: np.ndarray
    weights: np.ndarray
    dispersive: bool
    reference: dict
    prefix: list = field(default_factory=list)
    reference_footprint: np.ndarray | None = None
    reference_incident: np.ndarray | None = None

    description = 'quadratic mirrors and gratings'

    def prepare_reference(self, accept):
        changes = np.zeros((len(self.planes), 8))
        self.prefix = []
        entry = (np.arange(len(self.weights)), self.source_phase)
        self.reference = self._transport(changes, accept, 0, entry, save_prefix=True, footprint=True)
        self.reference_footprint = self.reference.pop('footprint')
        self.reference_incident = self.reference.pop('incident_footprint', None)

    def evaluate(self, changes, accept, *, footprint=False):
        modified = np.flatnonzero(np.any(changes, axis=1))
        if not len(modified) or modified[0] >= len(self.prefix):
            if not footprint:
                return self.reference
            result = dict(self.reference, footprint=self.reference_footprint)
            if self.reference_incident is not None:
                result['incident_footprint'] = self.reference_incident
            return result
        first = int(modified[0])
        return self._transport(changes, accept, first, self.prefix[first], footprint=footprint)

    def _transport(self, changes, accept, first, entry, *, save_prefix=False, footprint=False):
        # An edit leaves the incident state at the first changed station intact.
        # From there, compose the local maps in beamline order.
        active, phase = entry
        xy = np.empty((0, 2))
        target = self.planes[-1]
        incident = np.empty((0, 3)) if footprint and target.element['kind'] in LIMITING_PLANES else None
        for i in range(first, len(self.planes)):
            if not len(active):
                break
            if save_prefix:
                self.prefix.append((active, phase))
            step = self.planes[i]
            kick = self.errors[i, active]*(self.spreads[i] + changes[i, 6:])
            projected = step.apply(phase, self.spectrum[active]-self.energy, changes[i, :6], kick)
            if incident is not None and step is target:
                incident = np.column_stack((projected[:, :2], self.weights[active]))
            keep = accept(step.element, projected[:, 0], projected[:, 1])
            active = active[keep]
            xy = projected[keep, :2]
            phase = projected[keep, 2:6]
        return metrics(*xy.T, self.spectrum[active], self.weights[active], self.energy,
                       dispersive=self.dispersive, footprint=footprint, incident=incident)
