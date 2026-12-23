"""Regression checks for quantitative plot annotations and exports."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from beamline_core.csv_plot import export_plot_csv
from beamline_core.mirror_response import peak_width
from beamline_core.scan_display import harmonic_fraction, sampled_flux_errors, spectral_layers


class PlotPresentation(unittest.TestCase):
    def test_width_brackets_only_main_peak(self):
        y = np.array([0., 8., 0., 10., 0.])
        self.assertEqual(peak_width(np.arange(5), y), (3, (2.5, 3.5)))
        self.assertIsNone(peak_width(np.arange(4), y[:-1])[1])

    def test_share_and_empty_bin(self):
        raw = np.array([[1., 0.], [3., 0.]])
        values, edges = spectral_layers(raw, True)
        np.testing.assert_array_equal(values, [[25, 0], [75, 0]])
        np.testing.assert_array_equal(edges[-1], [100, 0])
        self.assertEqual(harmonic_fraction(1, 200, 8), "<1%")
        self.assertEqual(harmonic_fraction(0, 0, 0), "no flux")

    def test_errors_only_for_matching_traces(self):
        rows = [dict(energy_eV=i, cff=c, flux_relative_error=.25, beamline_flux=20.)
                for i, c in enumerate([2, 2, 3, 2])]
        section = dict(energies=np.arange(4), c_value=2, exact_mask=[True, False, True, True],
                       fields={"beamline_flux": [20, 20, 20, 21]})
        indices, errors = sampled_flux_errors(dict(metadata={}, exact_values=rows), section)
        self.assertEqual(indices, [0])
        np.testing.assert_array_equal(errors, [5])

    def test_export_stacked_component(self):
        fig = Figure()
        ax = fig.subplots()
        patch = ax.stairs([7., 8.], [0., 1., 2.], baseline=[5., 5.], fill=True, label="H4")
        patch._workbench_component = np.array([2., 3.])
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "spectrum.txt"
            export_plot_csv(fig, dest, profile="ascii-origin")
            np.testing.assert_array_equal(np.loadtxt(dest, skiprows=1)[:, 1], [2, 3])
