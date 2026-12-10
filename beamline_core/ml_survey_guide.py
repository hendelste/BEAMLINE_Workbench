"""Use stored component efficiencies as a prior for a multilayer PGM survey."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks


class MLSurveyGuide:
    def __init__(self, path, energy, c, mirror, grating):
        self.path = Path(path)
        self.energy = energy
        self.c = c
        self._reflectivity = self._interpolator(mirror)
        self._efficiency = self._interpolator(grating)
        optical = mirror * grating
        self._optical = self._interpolator(optical)
        self.peak = np.max(np.where(np.isfinite(optical), optical, 0.), axis=0)
        self.ridge = c[np.argmax(np.where(np.isfinite(optical),optical,-np.inf),axis=0)]

    def _interpolator(self, values):
        return RegularGridInterpolator((self.c, self.energy), values, bounds_error=False, fill_value=np.nan)

    def optical(self, energy, c):
        return self._optical((np.asarray(c, dtype=float), np.asarray(energy, dtype=float)))

    def baseline(self, energy, c):
        # A low floor keeps the residual well conditioned at multilayer minima.
        maximum = np.interp(energy, self.energy, self.peak)
        optical = self.optical(energy, c)
        return np.log10(np.maximum(np.where(np.isfinite(optical), optical, maximum), maximum * 1.e-4).clip(1.e-12))

    def relative_c(self, energy, c):
        return np.log(np.asarray(c)/np.interp(energy,self.energy,self.ridge))

    def components(self, energy, c):
        coords = np.meshgrid(c, energy, indexing='ij')
        return tuple(field(tuple(coords)) * 100. for field in (self._efficiency, self._reflectivity))

    def samples(self, energy, c_lo, c_hi):
        """Return a ridge point, half-power flanks and prominent secondary peaks."""
        axis = np.r_[c_lo, self.c[(self.c > c_lo) & (self.c < c_hi)], c_hi]
        optical = np.nan_to_num(self.optical(energy, axis), nan=0.)
        peak = int(np.argmax(optical))
        height = optical[peak]
        if height <= 0.:
            return None, []
        left = np.flatnonzero(optical[:peak] < .5 * height)
        right = np.flatnonzero(optical[peak+1:] < .5 * height)
        rows = [left[-1] if len(left) else 0, peak + 1 + right[0] if len(right) else len(axis)-1]
        peaks, _ = find_peaks(optical, prominence=.05*height)
        for index in peaks[np.argsort(-optical[peaks])[:3]]:
            if index != peak:
                rows.append(index)
        return float(axis[peak]), [float(axis[index]) for index in dict.fromkeys(rows)]

    def track(self, energies, c_lo, c_hi):
        centres = [self.samples(e, c_lo, c_hi)[0] for e in energies]
        return dict(model='MonoDesign component efficiencies', energy_eV=list(energies), c=centres,
                    throughput_unpolarized=[None if c is None else float(self.optical(e,c))
                                               for e,c in zip(energies,centres)])


def load_ml_survey_guide(paths, rml_hash, density, order, energy, c):
    """Match the RML and settings and require coverage of the full requested domain."""
    for path in dict.fromkeys(map(Path,paths)):
        try:
            summary = json.loads((path/'result.json').read_text(encoding='utf-8'))
            grid = summary.get('design_grid') or {}
            if not (grid.get('grating_sampling') or (summary.get('energy_map') or {}).get('adaptive_grid')):
                continue
            if ((summary.get('rml') or {}).get('rml_sha256') != rml_hash
                    or summary['parameters']['groove_density_l_mm'] != density
                    or summary['parameters']['diffraction_order'] != order):
                continue
            with np.load(path/'results.npz',allow_pickle=False) as data:
                e,cs = data['energies'],data['c_values']
                mirror,grating = data['opt__mirror_reflectivity'],data['opt__grating_efficiency']
            if (len(e)<2 or len(cs)<2 or np.any(np.diff(e)<=0) or np.any(np.diff(cs)<=0)
                    or e[0]>energy[0] or e[-1]<energy[-1] or cs[0]>c[0] or cs[-1]<c[-1]
                    or mirror.shape!=(len(cs),len(e)) or mirror.shape!=grating.shape
                    or not np.any((mirror*grating)>0.,axis=0).all()):
                continue
            return MLSurveyGuide(path,e,cs,mirror,grating)
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return None
