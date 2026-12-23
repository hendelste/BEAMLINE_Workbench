"""Paired internal traces for sensitivity analysis. No mutation of the input RML."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .misalignment import transform_pose


def perturb(geometry, options, case):
    mode, offsets = case
    if mode == "Single electron":
        options["single_electron"] = True
    for i, element in enumerate(geometry):
        if mode == "Half slit height" and element["kind"] == "slit":
            d = element["dimensions"]
            element["dimensions"] = dict(
                d, opening_height_mm=0.5 * d["opening_height_mm"]
            )
        if element["kind"] not in ("mirror", "grating", "crystal"):
            continue
        if mode == "Ideal slopes":
            element["parameters"] = dict(
                element["parameters"], slopeError={"text": "1"}
            )
        if offsets is not None:
            element["origin"], element["basis"] = transform_pose(
                element["origin"], element["basis"], offsets[i]
            )


def trials(bundle, count, sigma, shift, cancel):
    from . import workbench_engine as e
    from .configuration import validate_config

    meta = bundle["metadata"]
    if len(bundle["exact_values"]) != 1:
        raise ValueError("Load a single working point as A.")
    r = bundle["exact_values"][0]
    cfg = meta["config"]
    doc = e.inspect_rml(Path(cfg["rml_path"]))
    if doc["rml_sha256"] != meta["beamline"]["rml_sha256"]:
        raise ValueError("RML has changed since this trace.")
    if not (0 <= count <= 500 and 0 <= sigma <= 1000 and 0 <= shift <= 1000):
        raise ValueError("Use 0–500 draws and standard deviations from 0 to 1000.")
    target, _ = e._experiment_point(doc)
    c = r["cff"] if meta["scan_axis"] == "energy_c" else None
    rng = np.random.default_rng(905)
    with TemporaryDirectory() as work:
        options = validate_config(
            dict(
                cfg,
                output_dir=work,
                adaptive_rays=False,
                rays_per_point=r.get("actual_number_rays") or cfg["rays_per_point"],
            )
        )
        cases = ["Baseline", "Ideal slopes", "Half slit height", "Single electron"]
        for index, name in enumerate(cases + ["Tolerance"] * count):
            cancel()
            offsets = None
            if name == "Tolerance":
                offsets = rng.normal(size=(len(doc["components"]) + 2, 6)) * [
                    0,
                    shift * 0.001,
                    0,
                    sigma * 0.001,
                    0,
                    0,
                ]
            args = dict(options, _study=(name, offsets))
            _, metrics, stats = e._internal_sample_passes(
                doc, args, r["energy_eV"], c, r.get("harmonic"), target, cancel
            )
            yield [
                index,
                name,
                stats["actual_number_rays"],
                *[
                    metrics.get(k)
                    for k in (
                        "beamline_flux",
                        "resolving_power",
                        "spot_hor_um",
                        "spot_ver_um",
                        "centroid_x_um",
                        "centroid_y_um",
                    )
                ],
                stats.get("flux_relative_error"),
            ]
