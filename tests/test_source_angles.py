import unittest
from pathlib import Path

import numpy as np

from beamline_core import workbench_engine as engine
from beamline_core.source_angles import angle_data, angle_figure


class AngularMapsTest(unittest.TestCase):
    def test_reference_electron_keeps_axis_minimum(self):
        from beamline_core.source_angles import electron_view
        path = Path(__file__).resolve().parents[1] / 'files/rml/Section_12/U17-DCM-CAT.rml'
        doc = engine.inspect_rml(path)
        k = engine._sr_tune(engine.source_radiation_parameters(doc), 3000, 4)['k']
        maps = {}
        info = engine.harmonic_contributions(doc, {}, 3000, 4, k, samples=65536,
                                             angle_maps=maps, single_electron=True, half_angle_mrad=.15)
        result = {'ideal_'+key: value for key, value in maps.items()}
        result['metadata'] = {'ideal_harmonic_contributions': info}
        self.assertIs(electron_view(result, False), result)
        ideal = electron_view(result, True)
        edges, density, stats, _ = angle_data(ideal, 4)
        mid = len(density)//2
        self.assertTrue(info['single_electron'])
        self.assertLess(density[mid,mid], .05*density.max())
        self.assertGreater(stats[1], 0.)
        self.assertGreater(np.max(density[mid-4:mid+5,mid+10:mid+30]), 0.)

    def test_cat_fixed_gap_and_retuned_order(self):
        path = Path(__file__).resolve().parents[1] / 'files/rml/Section_12/U17-DCM-CAT.rml'
        doc = engine.inspect_rml(path)
        result = {'metadata': {}}
        fractions = []
        for h, prefix, key in [(3, '', 'harmonic_contributions'), (4, 'alt_', 'angle_comparison')]:
            k = engine._sr_tune(engine.source_radiation_parameters(doc), 3000, h)['k']
            maps = {}
            info = engine.harmonic_contributions(doc, {}, 3000, h, k, samples=32768, angle_maps=maps)
            result['metadata'][key] = info
            result.update({prefix+name: value for name, value in maps.items()})
            np.testing.assert_allclose(np.max(abs(maps['angle_outline']), axis=0), [275,80], rtol=1e-6)
            self.assertTrue(np.all(maps['angle_flux'][:,1] <= maps['angle_flux'][:,0]))
            np.testing.assert_allclose(maps['angle_stats'][:,1].sum(), info['accepted_ph_s'])
            edges, density, stats, effective = angle_data(maps, 4, True)
            self.assertGreater(effective, 10)
            np.testing.assert_allclose(density.sum() * ((edges[1]-edges[0])/1000)**2, stats[1])
            fractions.append(stats[1]/stats[0])
        self.assertAlmostEqual(fractions[0], .408, delta=.08)
        self.assertGreater(fractions[1], .9)
        fig = angle_figure(result, 'H4', compare=True)
        self.assertEqual(len(fig.axes), 3)
        self.assertIs(fig.axes[0].collections[0].norm, fig.axes[1].collections[0].norm)
