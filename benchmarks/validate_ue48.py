"""Compare the internal 0.1% source band to independent UE48 aperture calculations.

Reference values in ph/s from the 17 December 2026 benchmark at 300 mA,
H3 on-axis, 10 m. SRW 4.2.1 CalcElecFieldSR and BRILL URAD_PHASE
(MicScheer/BRILL 9713c74) use Gaussian beam convolution. The SRW order
fraction is from CalcStokesUR H3 / H1–9, not the phase-order estimator.
"""
import csv
from pathlib import Path

from beamline_core import workbench_engine as engine
from beamline_core.source_physics import _sr_tune, source_radiation_parameters


def main():
    directory = Path(__file__).parent
    document = engine.inspect_rml(directory.parent / 'files/rml/Section_12/UE48-PGM-CAT.rml')
    source = source_radiation_parameters(document)
    with (directory / 'ue48_au1.csv').open(encoding='ascii') as handle:
        for row in csv.DictReader(handle):
            ref = {key: float(value) for key, value in row.items()}
            energy = ref['energy_eV']
            cfg = dict(front_width_mm=ref['AU1_X_mm'], front_height_mm=ref['AU1_Y_mm'])
            k = _sr_tune(source, energy, 3)['k']
            data = engine.harmonic_contributions(document, cfg, energy, 3, k)
            total = data['accepted_ph_s']
            share = dict(data['orders'])[3] / total
            srw = total/ref['SRW_wave'] - 1
            brill = total/ref['BRILL_GH'] - 1
            difference = share - ref['SRW_H3']/ref['SRW_H1-9']
            print(f"{energy:g} eV, {ref['AU1_X_mm']:g} × {ref['AU1_Y_mm']:g} mm, "
                  f"{total:.5g} ph/s, SRW {srw:+.2%}, BRILL {brill:+.2%}, "
                  f"H3 {share:.2%} ({100*difference:+.2f} pp)")
            if max(abs(srw), abs(brill)) > .05 or abs(difference) > .03:
                raise RuntimeError('Check aperture geometry, gap and order assignment.')


if __name__ == '__main__':
    main()
