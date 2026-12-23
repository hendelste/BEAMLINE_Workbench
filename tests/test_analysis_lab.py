import unittest

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from beamline_core.analysis_plots import diff, draw, integrate, matched, visibility
from beamline_core.science import enclosed, jackknife, pareto, profile
from beamline_core.studies import perturb


def bundle(extent, values, flux=10):
    fp = dict(extent=extent, density={"Internal": values})
    return dict(
        metadata=dict(
            experiment_point=dict(footprint=fp),
            scan_axis="energy",
            config=dict(rml_path="example.rml"),
        ),
        exact_values=[dict(beamline_flux=flux, energy_eV=700, harmonic=3)],
    )


class AnalysisTests(unittest.TestCase):
    def test_partial_cells(self):
        z = np.ones((4, 2)) * 20
        self.assertAlmostEqual(
            integrate(z, [-2, 2, -1, 1], [-1.3, 1.3, -0.25, 0.25]), 26
        )
        self.assertEqual(integrate(z, [-2, 2, -1, 1], [9, 12, -0.25, 0.25]), 0)

    def test_signed_conservative_difference(self):
        a = bundle([-1, 1, 0, 2], [[2, 1], [0, 2]])
        b = bundle([0, 2, 1, 4], [[3]])
        z, ext, _ = diff(a, b)
        self.assertAlmostEqual(integrate(z, ext, ext), 13)
        np.testing.assert_allclose(diff(a, a)[0], 0)

    def test_coordinate_matching(self):
        a = bundle([], [], 0)
        b = bundle([], [], 5)
        self.assertEqual(matched(a, b, "beamline_flux")[0][-2:], [5, None])
        b["exact_values"][0]["harmonic"] = 5
        with self.assertRaises(ValueError):
            matched(a, b, "beamline_flux")

    def test_model_only(self):
        for _, theta, v in visibility(np.ones((8, 8)), [0, 1, 0, 1], 1000):
            self.assertEqual(theta[0], 0)
            self.assertEqual(v[0], 1)
            self.assertAlmostEqual(v[16], 0)
            self.assertTrue(np.all(v <= 1))

    def test_dominance(self):
        rows = [
            dict(spot_hor_um=x, spot_ver_um=1, beamline_flux=f, resolving_power=r)
            for x, f, r in [(1, 10, 5), (2, 9, 5), (2, 11, 7), (1, 10, 6), (0, 10, 100)]
        ]
        self.assertEqual(set(pareto(rows)), {2, 3})
        self.assertEqual(pareto([]), [])

    def test_enclosed(self):
        x = np.array([100, 2, 1, 0])
        self.assertEqual(enclosed(x, np.array([0.1, 0.2, 0.4, 0.3]))["50"], [0.0, 1.0])
        self.assertEqual(profile(np.ones(9), np.ones(9)), {})

    def test_width_error(self):
        x = np.random.default_rng(42).standard_normal(40000)
        p = profile(x, np.ones_like(x))
        self.assertAlmostEqual(p["width"], 2.355, delta=0.2)
        self.assertGreater(jackknife(x, np.ones_like(x), np.arange(len(x)) % 4), 0)
        self.assertIsNone(jackknife(x, np.ones_like(x), np.zeros_like(x)))

    def test_sensitivity_does_not_modify_original_dimensions(self):
        d = {"opening_height_mm": 1}
        geom = [dict(kind="slit", dimensions=d)]
        perturb(geom, {}, ("Half slit height", None))
        self.assertEqual(geom[0]["dimensions"]["opening_height_mm"], 0.5)
        self.assertEqual(d["opening_height_mm"], 1)

    def test_views_render_and_export(self):
        b = bundle([0, 1, 0, 1], [[1.0, 2.0], [3.0, 5.0]])
        for v in [
            "Footprint",
            "Difference",
            "Coherence model",
            "Scan difference",
            "Energy curves",
            "Energy map",
        ]:
            with self.subTest(view=v):
                fig = Figure(layout="constrained")
                canvas = FigureCanvasAgg(fig)
                data, _ = draw(fig, [b, b], v, "beamline_flux")
                self.assertGreater(len(data), 1)
                canvas.draw()
