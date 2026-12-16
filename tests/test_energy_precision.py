import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from matplotlib.container import ErrorbarContainer

from beamline_core import energy_precision
from beamline_core.csv_plot import export_plot_csv
from beamline_core.thermal_scan import ENERGY_DELTA_VIEW, create_transient_figure, transient_views
from beamline_core.workbench_engine import _adaptive_transient_centroids


class EnergyPrecisionTests(unittest.TestCase):
    def test_centroid_sums_use_photon_weights_and_keep_empty_groups(self):
        hits = np.asarray([[0,0,100.,2.],[0,0,100.001,3.],[0,0,103.,99.],[0,0,99.998,4.]])
        sums = energy_precision.centroid_sums(hits,np.asarray([0,0,1,2]),100.,4)
        np.testing.assert_allclose(sums,[[5.,3.],[0.,0.],[4.,-8.],[0.,0.]],atol=1.e-10)

    def test_common_sampling_noise_cancels_in_the_paired_shift(self):
        cold = np.column_stack(([1.,2.,3.,4.],[-5.,0.,6.,12.]))
        warm = cold.copy()
        warm[:,1] += 3.*warm[:,0]
        precision = energy_precision.centroid_precision(warm,cold)
        self.assertAlmostEqual(precision['delta_meV'],3.)
        self.assertAlmostEqual(precision['delta_ci_meV'],0.)
        self.assertGreater(precision['offset_ci_meV'],2.)
        cold[1:] = 0.
        precision = energy_precision.centroid_precision(warm,cold)
        self.assertIsNone(precision['delta_ci_meV'])
        self.assertFalse(energy_precision.resolved(precision,2.))

    def test_refinement_stops_at_target_or_budget_and_preserves_other_metrics(self):
        for scatter,expected_batches,met in ((0.,1,True),(1.,2,True),(20.,2,False)):
            with self.subTest(scatter=scatter):
                prepared = []

                def trace(shift,*,initial):
                    offsets = np.array([-1.,1.,-1.,1.])*scatter if initial else np.zeros(4)
                    return dict(flux=42.),np.column_stack((np.ones(4),offsets+shift))

                result = _adaptive_transient_centroids(100.,2.,dict(cold=0.,steady=3.,transient=2.),
                                                      trace,prepared.append,looks=(1,2))
                self.assertEqual(prepared,list(range(1,expected_batches)))
                for values in result.values():
                    self.assertEqual(values['energy_sampling_batches'],expected_batches)
                    self.assertEqual(values['energy_precision_resolved'],met)
                    self.assertEqual(values['flux'],42.)
                self.assertAlmostEqual(result['transient']['energy_delta_vs_cold_meV'],2.)
                self.assertAlmostEqual(result['transient']['energy_delta_ci_meV'],0.)

    def test_offsets_and_paired_shifts_plot_and_export_their_own_intervals(self):
        settings = dict(mode='full',harmonic=1,cff=2.25,temperature=20.,rate_eV_s=1.,hold_s=0.,
                        energy_precision_meV=2.)
        rows = []
        for i,energy in enumerate((700.,800.)):
            cold = dict(energy_centroid_eV=energy-.010,energy_centroid_ci_meV=5.,energy_precision_target_meV=2.)
            warm = dict(cold,energy_centroid_eV=energy-.012,energy_delta_ci_meV=.5,energy_delta_vs_cold_meV=-2.)
            rows.append(dict(energy_eV=energy,time_s=i,harmonic=7,leg='Forward',
                             metrics={'Without Heatload':cold,'Steady':warm,'Transient':warm}))
        result = dict(settings=settings,rows=rows,mirror='M2',conductivity_W_mK=150.)
        self.assertIn(ENERGY_DELTA_VIEW,transient_views(result))
        for view,halfwidth,curve_count in (('Energy offset',5.,3),(ENERGY_DELTA_VIEW,.5,2)):
            with self.subTest(view=view), tempfile.TemporaryDirectory() as output:
                figure = create_transient_figure(result,view)
                axis = figure.axes[0]
                bars = [container for container in axis.containers if isinstance(container,ErrorbarContainer)]
                self.assertEqual(len(bars),curve_count)
                self.assertAlmostEqual(np.diff(bars[0].lines[2][0].get_segments()[0][:,1]).item(),2.*halfwidth)
                self.assertEqual(len(axis.collections[1].get_offsets()),2 if halfwidth>2. else 0)
                path = Path(output)/'plot.csv'
                export_plot_csv(figure,path)
                with path.open(encoding='utf-8-sig',newline='') as stream:
                    record = next(csv.DictReader(stream))
                self.assertEqual(record['Harmonic'],'7')
                intervals = [float(value) for key,value in record.items() if '95% CI half-width' in key]
                self.assertEqual(intervals,[halfwidth]*curve_count)
                if view==ENERGY_DELTA_VIEW:
                    self.assertEqual(float(record['Energy shift [meV] · Steady minus cold']),-2.)

        legacy_rows = [dict(row,metrics={name:{'energy_centroid_eV':case['energy_centroid_eV']}
                                       for name,case in row['metrics'].items()}) for row in rows]
        legacy_settings = settings.copy()
        legacy_settings.pop('energy_precision_meV')
        axis = create_transient_figure(dict(result,rows=legacy_rows,settings=legacy_settings),ENERGY_DELTA_VIEW).axes[0]
        np.testing.assert_allclose(axis.lines[1].get_ydata(),[-2.,-2.],atol=1.e-9)
        self.assertFalse(axis.containers)
