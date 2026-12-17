import csv
from pathlib import Path
import tempfile
import unittest

from beamline_core.photon_balance import balance_rows, export_balance


def record(value, stream='incoming', **extra):
    return dict(target='test', stream=stream, streams=extra,
                metrics={'Internal': dict(beamline_flux=value, source_flux=100.)})


class PhotonBalanceTests(unittest.TestCase):
    def setUp(self):
        self.point = dict(record(12.), energy=650., harmonic=3, cff=2.25, experiment_element=4,
                          element_footprints={
                              '2': record(75., absorbed=record(20.), outgoing=record(15.)),
                              '0': record(100., 'outgoing'),
                              '1': record(80., 'outgoing', incoming=record(100.), blocked=record(20.)),
                              '3': dict(record(12.), observation='At the observation plane')})

    def test_selected_channel_and_geometrical_loss_are_separate(self):
        source, slit, optic, screen, target = balance_rows(self.point)
        self.assertEqual(source.cumulative_percent, 100.)
        self.assertEqual(slit.blocked_ph_s, 20.)
        self.assertEqual(slit.other_ph_s, 0.)
        self.assertEqual((optic.before_ph_s, optic.loss, optic.absorbed_ph_s, optic.other_ph_s),
                         (5., 60., 20., 40.))
        self.assertEqual((optic.local_percent, optic.cumulative_percent), (20., 15.))
        self.assertIsNone(screen.outgoing_ph_s)
        self.assertEqual(screen.before_ph_s, 3.)
        self.assertEqual((target.before_ph_s, target.cumulative_percent), (0., 12.))

    def test_missing_and_zero_data(self):
        self.assertEqual(balance_rows({}), [])
        items = self.point['element_footprints']
        del items['1']
        del items['2']['streams']['absorbed']
        optic = balance_rows(self.point)[1]
        self.assertIsNone(optic.before_ph_s)
        self.assertIsNone(optic.other_ph_s)
        items['2'] = record(0., outgoing=record(0.))
        self.assertIsNone(balance_rows(self.point)[1].local_percent)
        items['2']['metrics'] = {'different engine': {}}
        self.assertEqual(balance_rows(self.point), [])

    def test_export_and_no_downstream_double_count(self):
        self.point['element_footprints']['6'] = record(8.)
        rows = balance_rows(self.point)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/'budget.csv'
            export_balance(out, self.point, rows)
            with out.open(encoding='utf-8-sig', newline='') as file:
                saved = list(csv.DictReader(file))
        self.assertEqual(len(saved), 5)
        self.assertEqual(saved[0]['incoming_ph_s'], '')
        self.assertEqual(float(saved[2]['other_ph_s']), 40.)
        self.assertEqual(float(saved[-1]['energy_eV']), 650.)
