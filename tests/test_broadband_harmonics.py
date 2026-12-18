import unittest

import numpy as np

from beamline_core import workbench_engine as engine


class BroadbandHarmonics(unittest.TestCase):
    def test_order_and_harmonic_remain_independent(self):
        x = np.arange(6.)
        energy = np.array([100., 110., 130., 170., 180., 190.])
        h = np.array([0, 3, 4, 3, 4, 4])
        orders = np.array([-1, 1, 1, -1, -1, 1])
        packets = engine._HeatPackets(
            np.zeros((6, 3)), np.zeros((6, 3)), energy, x+1, np.zeros((6, 3)),
            np.zeros((6, 3)), np.zeros(6, int), np.arange(6), orders, h)
        parts = [packets.subset(slice(0, 2)), packets.subset(slice(2, 6))]
        packets = engine._HeatPackets.concatenate(parts)
        edges = np.linspace(95, 205, 12)
        stream = engine._broadband_stream(dict(kind='imageplane'), packets, x, x,
                                           (edges, edges), 1, 1)
        for order in [None, -1, 1]:
            for harmonic in [0, 3, 4, 8]:
                part = engine._harmonic_stream(stream, harmonic)
                keep = h == harmonic
                if order is not None:
                    keep &= orders == order
                for key, w in [('W', x+1), ('ph', (x+1)/(energy*engine._SR_E))]:
                    for prefix in ['map_', 'rep_', 'full_', 'detail_']:
                        value = engine._broadband_select(part, prefix+key, order)
                        np.testing.assert_allclose(value.sum(), w[keep].sum())
                    np.testing.assert_allclose(engine._broadband_select(part, 'detail_'+key+'2', order).sum(),
                                               np.square(w[keep]).sum())

    def test_common_smoothing_preserves_total(self):
        edges = np.geomspace(100., 1000., 101)
        a = np.arange(100.)**2
        b = a[::-1]*.03
        total = a+b
        def curve(component):
            return engine._broadband_smooth_spectrum(
                edges, total, total, 'Photon flux', True, component=component)
        x, y = curve(None)
        np.testing.assert_array_equal(x, curve(a)[0])
        np.testing.assert_allclose(y, curve(a)[1]+curve(b)[1])
