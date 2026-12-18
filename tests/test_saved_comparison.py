"""Saved-file comparisons, including a legacy trace with a single footprint per plane."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np

from beamline_core.photon_balance import balance_rows
from beamline_core.photon_flow import stations, draw_sankey
from beamline_core import saved_comparison as ab


def stream(rate, stage, observation, **streams):
    data = dict(target=observation.partition(' ')[0], observation=observation,
                metrics={'Internal': dict(beamline_flux=rate, source_flux=100., spot_hor_um=22.)})
    if stage:
        data.update(stream=stage, streams=streams)
    return data


def trace(legacy):
    source, stop, optic, screen = ('Source emission', 'Through the opening',
                                    'Incident on the optical surface', 'At the observation plane')
    if legacy:
        items = [stream(100.,None,source), stream(75.,None,stop), stream(70.,None,optic)]
    else:
        items = [stream(100.,'outgoing',source),
                 stream(75.,'outgoing',stop, incoming=stream(100.,None,''), blocked=stream(25.,None,'')),
                 stream(70.,'incoming',optic, absorbed=stream(10.,None,''), outgoing=stream(15.,None,''))]
    return dict(stream(15.,None,screen), experiment_element=3,
                element_footprints={str(i):row for i,row in enumerate(items)})


def run(legacy):
    grid = dict(energies=np.array([1.,2.,3.]), c_values=np.array([2.25]), harmonic=np.array([1,1,3]),
                allowed_mask=np.array([[True,True,True]]), exact_mask=np.array([[True,True,True]]),
                fields=dict(beamline_flux=np.array([[0.,2.,4.]])))
    return ab.Run(Path('A.npz' if legacy else 'B.npz'), 'Scan', {'experiment_point': trace(legacy)}, grid)


class PhotonFlowTests(unittest.TestCase):
    def test_loss_branches_belong_to_the_correct_station(self):
        from matplotlib.colors import to_rgb
        from matplotlib.patches import PathPatch
        from beamline_core.photon_flow import COLOURS, compare_stations, draw_comparison

        rows = balance_rows(trace(False))
        pairs = compare_stations(rows, rows)
        for start in (0, 1):
            single = draw_sankey(Figure(), stations(rows), 'Trace', start)
            both = draw_comparison(Figure(), pairs, ('A', 'B'), start)
            for ax, count in ((single, 1), (both, 2)):
                y = next(t.get_position()[1] for t in ax.texts if t.get_text().startswith('3  Incident'))
                for kind in ('Other', 'Absorbed', 'Before'):
                    paths = [p.get_path().vertices[:,1] for p in ax.patches
                             if isinstance(p, PathPatch) and p.get_facecolor()[:3] == to_rgb(COLOURS[kind])]
                    self.assertEqual(len(paths), count)
                    for ys in paths:
                        if kind == 'Before':
                            self.assertLess(ys.max(), y)
                        else:
                            self.assertLess(abs(ys.min()-y), .1)
                            self.assertLess(ys.max(), y+.5)

    def test_closed_flow(self):
        rows = balance_rows(trace(False))
        flow = stations(rows)
        self.assertEqual(flow[2].losses, (('Before',5.), ('Absorbed',10.), ('Other',45.)))
        for prev, cur in zip(flow, flow[1:]):
            self.assertEqual(prev.delivered, cur.delivered+sum(v for _,v in cur.losses))
        fig = Figure()
        for start in range(len(rows)-1):
            ax = draw_sankey(fig, flow, 'Test', start)
            self.assertEqual(len(fig.axes), 1)
            self.assertIn('15.000%', [t.get_text() for t in ax.texts])
            self.assertTrue(any('unselected grating orders' in t.get_text() for t in ax.texts))

    def test_legacy_loss_not_absorption(self):
        flow = stations(balance_rows(trace(True)))
        self.assertEqual(flow[1].losses, (('Unresolved',25.),))
        self.assertEqual(flow[-1].losses, (('Unresolved',55.),))

    def test_missing_and_inconsistent_streams(self):
        bad = trace(False)
        bad['metrics']['Internal']['beamline_flux'] = 20.
        with self.assertRaises(ValueError):
            stations(balance_rows(bad))
        del bad['element_footprints']['1']
        with self.assertRaises(ValueError):
            stations(balance_rows(bad))
        with self.assertRaises(ValueError):
            stations([])

    def test_closed_aperture(self):
        point = trace(False)
        point.update(experiment_element=2)
        point['metrics']['Internal']['beamline_flux'] = 0.
        aperture = point['element_footprints']['1']
        aperture['metrics']['Internal']['beamline_flux'] = 0.
        aperture['streams']['blocked']['metrics']['Internal']['beamline_flux'] = 100.
        flow = stations(balance_rows(point))
        self.assertEqual(flow[-1].delivered, 0.)
        with self.assertRaises(ValueError):
            draw_sankey(Figure(), flow, 'test', 1)


class ComparisonTests(unittest.TestCase):
    def test_no_incoming_outgoing_mix(self):
        a,b = run(False),run(True)
        with patch('beamline_core.workbench_engine._internal_transport',side_effect=AssertionError):
            rows = ab.elements(a,b,'recorded','ph/s')
            self.assertEqual(len(rows),4)
            self.assertTrue(all(r.delta==0 for r in rows))
            self.assertEqual((rows[2].a, rows[2].b, rows[2].note), (70.,70.,'incoming'))
            out = ab.elements(a,b,'outgoing_ph_s','ph/s')
            self.assertIsNone(out[-1].b)
            self.assertIsNone(out[-1].relative)
            self.assertEqual(out[-1].a,15.)

    def test_different_labels_and_axes(self):
        a,b = run(False),run(True)
        item = a.point['element_footprints']['2']
        item['local_vertical'] = 'Z'
        for point in (a.point,b.point):
            point['element_footprints']['2']['metrics']['Internal']['spot_ver_um'] = 28.
        self.assertFalse(any(row.delta is not None for row in ab.elements(a,b,'fwhm_vertical_um','µm')))
        item['target'] = 'Different'
        self.assertEqual(len(ab.elements(a,b,'recorded','ph/s')),5)

    def test_intersection_only_with_provenance(self):
        a,b = run(False),run(True)
        b.grid.update(energies=np.array([1.,2.,4.]), harmonic=np.array([1,3,3]))
        b.grid['fields']['beamline_flux'][0] = [3.,3.,5.]
        b.grid['exact_mask'][0,1] = False
        rows = ab.curve(a,b,'beamline_flux','ph/s',0,0)
        self.assertEqual([r.delta for r in rows], [3.,1.,None,None])
        self.assertEqual(rows[1].note,'H1 / H3*')
        self.assertIsNone(rows[0].relative)
        self.assertEqual(rows[1].relative,50.)
        rev = ab.curve(b,a,'beamline_flux','ph/s',0,0)
        self.assertAlmostEqual(rev[1].relative, -100/3)
        b.grid['allowed_mask'][0,1] = False
        self.assertIsNone(ab.curve(a,b,'beamline_flux','ph/s',0,0)[1].delta)

    def test_mixed_types_and_incompatible_axes(self):
        a,b = run(False),run(True)
        b.meta['scan_axis'] = 'energy'
        with self.assertRaises(ValueError):
            ab.metrics(a,b)
        b.kind = 'Cooling'
        with self.assertRaises(ValueError):
            ab.metrics(a,b)
        self.assertIsNone(ab.Pair('Temperature','°C',20.,30.).relative)

    def test_export_preserves_missing_values_and_input(self):
        a,b = run(False),run(True)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'diff.csv'
            rows = ab.curve(a,b,'beamline_flux','ph/s',0,0)
            ab.export_csv(p,a,b,'Flux',rows)
            with p.open(encoding='utf-8-sig',newline='') as fp:
                data = list(csv.reader(fp))
            self.assertIn(['1','ph/s','0.0','0.0','0.0','','H1 / H1'],data)
            with self.assertRaises(ValueError):
                ab.export_csv(a.path,a,b,'Flux',rows)
            bad = Path(folder)/'bad.npz'
            np.savez(bad, metadata=np.array([object()]))
            with self.assertRaises(ValueError):
                ab.read_run(bad)


class PairedSankeyTests(unittest.TestCase):
    @staticmethod
    def point(legacy=False):
        result = run(legacy)
        result.grid['energies'] = np.array([650.])
        result.grid['harmonic'] = np.array([3])
        for key in ('allowed_mask', 'exact_mask'):
            result.grid[key] = result.grid[key][:, :1]
        result.grid['fields']['beamline_flux'] = np.array([[15.]])
        return result

    def test_change_in_path_and_local_transmission(self):
        a, b = self.point(), self.point()
        optic = b.point['element_footprints']['2']
        optic['metrics']['Internal']['beamline_flux'] = 60.
        optic['streams']['outgoing']['metrics']['Internal']['beamline_flux'] = 30.
        b.point['metrics']['Internal']['beamline_flux'] = 30.
        rows = ab.sankey_pairs(a, b)
        self.assertAlmostEqual(rows[2].local_pp, 50-100*15/70)
        self.assertAlmostEqual(rows[2].path_pp, 100*(60-70)/75)
        self.assertEqual(rows[2].flux_percent, 100.)
        self.assertEqual(rows[3].flux_percent, 100.)
        self.assertIsNone(rows[3].local_pp)
        self.assertEqual(rows[3].path_pp, 0.)
        reverse = ab.sankey_pairs(b, a)[2]
        self.assertAlmostEqual(rows[2].local_pp, -reverse.local_pp)
        self.assertEqual(reverse.flux_percent, -50.)

    def test_same_transmission_different_illumination(self):
        a, b = self.point(), self.point()
        def scale(item):
            item['metrics']['Internal']['beamline_flux'] *= 2
            for sub in item.get('streams', {}).values():
                scale(sub)
        scale(b.point)
        for item in b.point['element_footprints'].values():
            scale(item)
        rows = ab.sankey_pairs(a, b)
        self.assertTrue(all(r.flux_percent == 100. for r in rows))
        self.assertEqual([r.local_pp for r in rows], [None, 0., 0., None])
        self.assertEqual([r.path_pp for r in rows], [None, 0., 0., 0.])

    def test_legacy_observations_and_conservation(self):
        for mixed in (True, False):
            a, b = self.point(mixed), self.point(not mixed)
            rows = ab.sankey_pairs(a, b)
            self.assertEqual([r.a.delivered for r in rows], [100.,75.,70.,15.])
            self.assertEqual(rows[2].plane, 'in')
            self.assertTrue(all(r.local_pp is None and r.flux_percent == 0. for r in rows))
            for prev, cur in zip(rows, rows[1:]):
                for x, y in ((prev.a, cur.a), (prev.b, cur.b)):
                    self.assertEqual(x.delivered, y.delivered+sum(v for _,v in y.losses))
            self.assertEqual(rows[3].a.losses, (('Unresolved',55.),))
            self.assertEqual(rows[3].b.losses, rows[3].a.losses)

    def test_zero_reference_and_shared_width(self):
        from beamline_core.photon_flow import draw_comparison
        a, b = self.point(), self.point()
        a.point['element_footprints']['2']['streams']['outgoing']['metrics']['Internal']['beamline_flux'] = 0.
        a.point['metrics']['Internal']['beamline_flux'] = 0.
        rows = ab.sankey_pairs(a,b)
        self.assertIsNone(rows[2].flux_percent)
        self.assertIsNone(rows[3].path_pp)
        fig = Figure(figsize=(12,6))
        for start in range(3):
            ax = draw_comparison(fig, rows, ('A','B'), start)
            labels = [t.get_text() for t in ax.texts]
            self.assertIn('+21.43', labels)
            self.assertIn('—', labels)
            self.assertEqual(len(fig.axes), 1)
        self.assertTrue(any('15 ph/s' in label for label in labels))

    def test_unsupported_pairs(self):
        a, b = self.point(), self.point()
        with self.assertRaises(ValueError):
            ab.sankey_pairs(a, run(False))
        b.meta['source_band'] = 'another band'
        with self.assertRaisesRegex(ValueError, 'bandwidths'):
            ab.sankey_pairs(a, b)
        del b.meta['source_band']
        a.meta['beamline'] = {'components':[dict(type='source')]}
        b.meta['beamline'] = {'components':[dict(type='mirror')]}
        with self.assertRaisesRegex(ValueError, 'types'):
            ab.sankey_pairs(a, b)
        b.point['element_footprints']['1']['target'] = 'Other'
        with self.assertRaisesRegex(ValueError, 'Station 2'):
            ab.sankey_pairs(a, b)
