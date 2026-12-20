"""Regression tests for passive monitors, fixed optics and source reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beamline_core import workbench_engine as engine
from beamline_core.scan_display import surface_coordinates, missing_metric
from beamline_core.source_cache import detailed_source


class FixedOpticsTest(unittest.TestCase):
    def test_worker_guard_distinguishes_edits_and_path_changes(self):
        from types import SimpleNamespace
        from beamline_core.workbench_gui import _scan_input_changed, _scan_input_identity
        doc = {"rml_sha256": "a"}
        app = SimpleNamespace(variables={"rml_path": SimpleNamespace(get=lambda: "one.rml")},
                              _scan_rml_document=lambda: doc)
        app._scan_started_with = _scan_input_identity(app)
        self.assertFalse(_scan_input_changed(app))
        doc["rml_sha256"] = "b"
        self.assertTrue(_scan_input_changed(app))
        doc["rml_sha256"] = "a"
        app.variables["rml_path"].get = lambda: "two.rml"
        self.assertTrue(_scan_input_changed(app))

    def test_inclined_sample_after_monitor(self):
        upstream = np.array([[x, 0., -10.] for x in (-1., 0., 1.)])
        direction = np.tile([0., 0., 1.], (3, 1))
        screen = dict(kind="imageplane", origin=np.zeros(3), basis=np.eye(3),
                      dimensions=dict(width_mm=None, height_mm=None), parameters={})
        ids, hits, *_ = engine._heat_intersections(screen, upstream, direction)
        np.testing.assert_allclose(hits[:, 2], 0.)
        # A mirror tilted about y intersects one ray before the monitor.
        a = 2**-.5
        sample = dict(screen, kind="mirror", name="Sample",
                      basis=np.array([[0., a, a], [1., 0., 0.], [0., -a, a]]),
                      dimensions=dict(width_mm=20., length_mm=20.))
        origin = engine._transport_origin(screen, upstream, ids, hits)
        actual = engine._heat_intersections(sample, origin, direction)
        np.testing.assert_array_equal(actual[0], [0, 1, 2])
        self.assertEqual(len(engine._heat_intersections(sample, hits, direction)[0]), 2)
        np.testing.assert_array_equal(engine._transport_origin(sample, origin, ids, hits), hits)

    def test_workload_no_grating(self):
        path = Path(__file__).resolve().parents[1] / "files/rml/Section_12/PINK-3000-wave.rml"
        doc = engine.inspect_rml(path)
        plan = engine.estimate_scan_work(dict(rml_path=str(path), energy_min_ev=3000.,
                energy_max_ev=3002., energy_step_ev=2., c_values=[1.5, 2.5, 4.]), doc)
        self.assertEqual(plan["grid_points"], 2)
        self.assertIn("Fixed optics", plan["explanation"])

    def test_log_projection(self):
        np.testing.assert_allclose(surface_coordinates([1., 10., 100.], "log"), [0., 1., 2.])
        np.testing.assert_equal(surface_coordinates([1., 2.], "linear"), [1., 2.])

    def test_reason_for_missing_width(self):
        bundle = dict(metadata={}, fields={}, exact_values=[dict(effective_sample_size=20.)])
        self.assertIn("effective rays", missing_metric(bundle, "spot_ver_um"))
        bundle["metadata"]["resolution_note"] = "Source window"
        self.assertEqual(missing_metric(bundle, "resolving_power"), "Source window")

    def test_source_cache_separates_energy_and_restores_document(self):
        path = Path(__file__).resolve().parents[1] / "files/rml"
        doc = engine.inspect_rml(next(path.rglob("ENERGIZE_SH.rml")))
        with TemporaryDirectory() as tmp:
            options = dict(energy_ev=800., harmonic=None, grid_size=121, tuning_cache_directory=tmp)
            first = detailed_source(doc, **options)
            second = detailed_source(dict(doc, rml_sha256="changed"), **options)
            self.assertTrue(second["metadata"]["radiation_cache_hit"])
            self.assertEqual(second["metadata"]["rml_sha256"], "changed")
            np.testing.assert_array_equal(first["density"], second["density"])
            third = detailed_source(doc, **dict(options, energy_ev=802.))
            self.assertFalse(third["metadata"]["radiation_cache_hit"])

    def test_surface_rms_and_mirror_selection(self):
        from beamline_core.mirror_response import repeated_mirrors, specular_fraction
        path = Path(__file__).resolve().parents[1] / "files/rml"
        doc = engine.inspect_rml(next(path.rglob("PINK-3000-wave.rml")))
        mirror, = repeated_mirrors(doc)
        self.assertEqual(mirror["name"], "Cylinder")
        self.assertAlmostEqual(engine._ml_surface_rms_nm(mirror), .3)
        self.assertEqual(specular_fraction(3000, .035, 0), 1.)
        self.assertAlmostEqual(specular_fraction(3000, np.sin(np.deg2rad(2)), .3), .90362, places=4)

    def test_exact_width_status(self):
        from beamline_core.scan_display import width_status
        data = {"spot_ver_um": np.array([[np.nan]]), "resolving_power": np.array([[np.nan]])}
        reason = width_status({"resolution_note": "fixed"}, data, {"effective_sample_size": 24}, 0, 0)
        self.assertIn("E/dE not applicable", reason)
        self.assertIn("Y unavailable - low effective", reason)
