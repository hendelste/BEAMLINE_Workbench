"""
SX700 / Plane Grating Monochromator
Arbeitsbereich E gegen c + Seitenansicht

Adapted from PGM Workbench 0.170 by jjm.

pgm_workbench 0.170: interactive cross sections and disabled Touchdiff display
- echte SX700-artige Offsetgeometrie
- einfallender Strahl hat festen vertikalen Offset b
- Strahltreffer wandert auf dem Vorspiegel mit E und c
- zentraler Strahl trifft über den Scan praktisch die Gitterdrehachse
- Footprints werden mit drei Randstrahlen geometrisch berechnet
- Spiegel- und Gitterlänge sowie Winkelgrenzen werden geprüft

Koordinaten:
------------
Gitterdrehachse O = (0, 0)
x: Strahlrichtung / tangential
y: vertikal

Der einfallende Zentralstrahl läuft horizontal bei:
    y = -beam_offset_mm

Die Spiegel-Rotationsachse C liegt bei:
    x = mirror_axis_dx_mm
    y = mirror_grating_axis_dy_mm

Für die klassische SX700-Offsetgeometrie wird der Abstand der
Spiegeloberfläche von ihrer Rotationsachse standardmäßig auf den
Strahlversatz gesetzt:
    surface_axis_offset ~= |b|

und typischerweise:
    |b| ~= surface_axis_offset ~= 2*v

Bei b = 20 mm und v = 10 mm ist diese Bedingung erfüllt.

Winkelkonvention:
-----------------
alpha : Einfallswinkel am Gitter gegen die Gitternormale, alpha > 0
beta  : Beugungswinkel am Gitter gegen die Gitternormale, beta < 0
c  = cos(beta) / cos(alpha)

Gittergleichung:
    m * lambda * N = sin(alpha) + sin(beta)

Spiegel:
    Theta = (alpha - beta) / 2          Winkel gegen Spiegelnormale
    theta_g = 90 deg - Theta            grazing angle gegen Spiegeloberfläche

Der reflektierte Zentralstrahl läuft anschließend nahezu durch O=(0,0).
"""

import os
import sys
if {"--worker", "--pgm-worker"}.intersection(sys.argv) or os.environ.get("SX700_POOL_WORKER") == "1":
    os.environ["MPLBACKEND"] = "Agg"
    # One BLAS thread per numerical process avoids nested oversubscription.
    for _thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_thread_variable] = "1"

from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, Normalize, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, MaxNLocator, AutoMinorLocator
from pathlib import Path
import hashlib
import urllib.request
import urllib.error
import ssl
import subprocess
import warnings
import time


from beamline_core.version import SCRIPT_VERSION as BEAMLINE_VERSION
from beamline_core.file_dialogs import ask_save_file
from beamline_core.rml import attach_result_rml
from beamline_core.runtime import CalculationCancelled, workbench_command

SCRIPT_VERSION = BEAMLINE_VERSION + " · MonoDesign PGM"
HC_EV_NM = 1239.8419843320026


# =====================================================================
# USER PARAMETERS -- EDIT ONLY THIS BLOCK
# =====================================================================
#
# All geometry, optical, RCWA, scan and example-state parameters that are
# intended to be changed by the user are defined here exactly once.
#
# The SX700Parameters dataclass below reads its defaults directly from this
# dictionary. The main program therefore only uses:
#
#     p = SX700Parameters()
#
# Do not duplicate parameter values elsewhere in the script.
#
USER_PARAMETERS = {
    # -----------------------------------------------------------------
    # Geometry
    # -----------------------------------------------------------------
    "mirror_length_mm": 600.0,
    "grating_length_mm": 150.0,
    "optic_dx_mm": 350.0,
    "beam_offset_mm": 20.0,
    "mirror_grating_axis_dy_mm": 10.0,
    "mirror_axis_dx_mm": 0.0,
    "mirror_surface_axis_offset_mm": None,
    "mirror_downstream_edge_offset_mm": None,  # GUI always derives x - Lm/2
    # GUI/config modes; the numerical kernel receives resolved numeric offsets.
    "mirror_grating_axis_dy_auto": True,
    "mirror_axis_dx_auto": True,
    "mirror_surface_axis_offset_auto": True,
    "theta_min_deg": 68.0,
    "theta_max_deg": 90.0,
    "beta_min_deg": 68.0,
    "beta_max_deg": 90.0,
    "beam_height_mm": 1.0,
    "groove_density_l_mm": 1200,
    "diffraction_order": 1,
    "edge_margin_mm": 2.0,
    "crit_distance": 6.35,

    # -----------------------------------------------------------------
    # MIRROR
    # -----------------------------------------------------------------
    "mirror_model": "simple",  # simple / multilayer
    # SIMPLE mirror stack: up to 3 finite layers, top -> bottom. Use None for unused layers.
    "mirror_simple_material3": "B4C",
    "mirror_simple_thickness3_nm": 4.0,
    "mirror_simple_material2": "Cr",
    "mirror_simple_thickness2_nm": 6.0,
    "mirror_simple_material1": "Ir",
    "mirror_simple_thickness1_nm": 30.0,
    "mirror_substrate": "Si",
    "mirror_ml_material1": "Cr",
    "mirror_ml_material2": "C",
    "mirror_ml_thickness1_nm": 2.0,
    "mirror_ml_thickness2_nm": 2.8,
    "mirror_ml_periods": 60,
    "mirror_density_g_cm3": None,
    "mirror_rms_roughness_nm": 0.0,
    # B4C compound density [g/cm^3]. User can change this for the actual film.
    "b4c_density_g_cm3": 2.52,

    # -----------------------------------------------------------------
    # GRATING
    # -----------------------------------------------------------------
    "grating_profile": "blazed",  # laminar / blazed
    "grating_model": "simple",    # simple / multilayer
    "grating_simple_finite": True,  # False: semi-infinite coating approximation
    "grating_coating": "Au",
    "grating_layer1_thickness_nm": 30.0,
    "grating_substrate": "Si",
    "grating_ml_material1": "Cr",
    "grating_ml_material2": "C",
    "grating_ml_thickness1_nm": 2,
    "grating_ml_thickness2_nm": 2.8,
    "grating_ml_periods": 40,
    "grating_density_g_cm3": None,
    "grating_rms_roughness_nm": 0.0,
    "grating_groove_depth_nm": 15.0,
    "grating_valley_fraction": 0.65,
    "grating_blaze_angle_deg": 0.9, #1.37,
    "grating_antiblaze_angle_deg": 3.25,
    "grating_blaze_direction": +1,
    "rcwa_blaze_slices": 12,
    "polarization": "s",

    # -----------------------------------------------------------------
    # RCWA
    # -----------------------------------------------------------------
    # 0 = Auto; positive integer = manually selected RCWA processes.
    "rcwa_processes": 0,
    "rcwa_auto_max_processes": 8,
    "rcwa_harmonics": 9,
    "rcwa_energy_nodes": 20,
    "rcwa_c_nodes": 10,
    "rcwa_max_henke_nodes": 90,
    "rcwa_conformal_x_samples": 512,
    "rcwa_conformal_z_slices": 192,
    "rcwa_include_henke_nodes": True,
    "rcwa_use_cache": True,
    "rcwa_convergence_check": True,
    "rcwa_progress": True,

    # Adaptive RCWA sampling: the expensive RCWA is concentrated where the
    # efficiency map changes rapidly. The final plot still uses n_energy x n_c.
    "rcwa_adaptive_sampling": True,
    "rcwa_adaptive_initial_energy_nodes": 30,
    "rcwa_adaptive_initial_c_nodes": 20,
    "rcwa_adaptive_iterations": 3,
    "rcwa_adaptive_refine_fraction": 0.35,

    "henke_cache_dir": None,
    "henke_allow_download": True,

    # -----------------------------------------------------------------
    # Scan
    # -----------------------------------------------------------------
    "energy_min_eV": 100.0,
    "energy_max_eV": 2000.0,
    "c_min": 1.5,
    "c_max": 10.0,
    "n_energy": 501,
    "n_c": 450,

    # Side-view example
    "example_energy_eV": 1000.0,
    "example_c": 2.25,
}

@dataclass
class SX700Parameters:
    """
    SX700 parameter container.

    IMPORTANT:
    Numeric/string defaults are sourced from USER_PARAMETERS above.
    Change USER_PARAMETERS, not the field declarations below.
    """

    # Geometry
    mirror_length_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_length_mm"]
    )
    grating_length_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_length_mm"]
    )
    optic_dx_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["optic_dx_mm"]
    )

    beam_offset_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["beam_offset_mm"]
    )
    mirror_grating_axis_dy_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_grating_axis_dy_mm"]
    )
    mirror_axis_dx_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_axis_dx_mm"]
    )

    mirror_surface_axis_offset_mm: float | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_surface_axis_offset_mm"]
    )
    mirror_downstream_edge_offset_mm: float | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_downstream_edge_offset_mm"]
    )

    theta_min_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["theta_min_deg"]
    )
    theta_max_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["theta_max_deg"]
    )
    beta_min_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["beta_min_deg"]
    )
    beta_max_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["beta_max_deg"]
    )

    beam_height_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["beam_height_mm"]
    )
    groove_density_l_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["groove_density_l_mm"]
    )
    diffraction_order: int = field(
        default_factory=lambda: USER_PARAMETERS["diffraction_order"]
    )

    # Optical / multilayer properties
    mirror_model: str = field(
        default_factory=lambda: USER_PARAMETERS["mirror_model"]
    )
    mirror_simple_material1: str | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_material1"]
    )
    mirror_simple_thickness1_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_thickness1_nm"]
    )
    mirror_simple_material2: str | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_material2"]
    )
    mirror_simple_thickness2_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_thickness2_nm"]
    )
    mirror_simple_material3: str | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_material3"]
    )
    mirror_simple_thickness3_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_simple_thickness3_nm"]
    )
    mirror_substrate: str = field(
        default_factory=lambda: USER_PARAMETERS["mirror_substrate"]
    )
    mirror_ml_material1: str = field(
        default_factory=lambda: USER_PARAMETERS["mirror_ml_material1"]
    )
    mirror_ml_material2: str = field(
        default_factory=lambda: USER_PARAMETERS["mirror_ml_material2"]
    )
    mirror_ml_thickness1_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_ml_thickness1_nm"]
    )
    mirror_ml_thickness2_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_ml_thickness2_nm"]
    )
    mirror_ml_periods: int = field(
        default_factory=lambda: USER_PARAMETERS["mirror_ml_periods"]
    )
    grating_simple_finite: bool = field(
        default_factory=lambda: USER_PARAMETERS["grating_simple_finite"]
    )
    grating_coating: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_coating"]
    )
    grating_layer1_thickness_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_layer1_thickness_nm"]
    )
    grating_substrate: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_substrate"]
    )
    grating_model: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_model"]
    )
    grating_ml_material1: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_ml_material1"]
    )
    grating_ml_material2: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_ml_material2"]
    )
    grating_ml_thickness1_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_ml_thickness1_nm"]
    )
    grating_ml_thickness2_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_ml_thickness2_nm"]
    )
    grating_ml_periods: int = field(
        default_factory=lambda: USER_PARAMETERS["grating_ml_periods"]
    )

    mirror_density_g_cm3: float | None = field(
        default_factory=lambda: USER_PARAMETERS["mirror_density_g_cm3"]
    )
    grating_density_g_cm3: float | None = field(
        default_factory=lambda: USER_PARAMETERS["grating_density_g_cm3"]
    )

    mirror_rms_roughness_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["mirror_rms_roughness_nm"]
    )
    b4c_density_g_cm3: float = field(
        default_factory=lambda: USER_PARAMETERS["b4c_density_g_cm3"]
    )
    grating_rms_roughness_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_rms_roughness_nm"]
    )

    grating_profile: str = field(
        default_factory=lambda: USER_PARAMETERS["grating_profile"]
    )
    grating_groove_depth_nm: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_groove_depth_nm"]
    )
    grating_valley_fraction: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_valley_fraction"]
    )
    grating_blaze_angle_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_blaze_angle_deg"]
    )
    grating_blaze_direction: int = field(
        default_factory=lambda: USER_PARAMETERS["grating_blaze_direction"]
    )
    rcwa_blaze_slices: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_blaze_slices"]
    )
    grating_antiblaze_angle_deg: float = field(
        default_factory=lambda: USER_PARAMETERS["grating_antiblaze_angle_deg"]
    )

    rcwa_conformal_x_samples: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_conformal_x_samples"]
    )
    rcwa_conformal_z_slices: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_conformal_z_slices"]
    )

    polarization: str = field(
        default_factory=lambda: USER_PARAMETERS["polarization"]
    )

    # RCWA
    rcwa_processes: int = field(default_factory=lambda: USER_PARAMETERS["rcwa_processes"])
    rcwa_auto_max_processes: int = field(default_factory=lambda: USER_PARAMETERS["rcwa_auto_max_processes"])
    rcwa_harmonics: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_harmonics"]
    )
    rcwa_energy_nodes: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_energy_nodes"]
    )
    rcwa_c_nodes: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_c_nodes"]
    )
    rcwa_max_henke_nodes: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_max_henke_nodes"]
    )
    rcwa_include_henke_nodes: bool = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_include_henke_nodes"]
    )
    rcwa_use_cache: bool = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_use_cache"]
    )
    rcwa_convergence_check: bool = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_convergence_check"]
    )
    rcwa_progress: bool = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_progress"]
    )
    rcwa_adaptive_sampling: bool = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_adaptive_sampling"]
    )
    rcwa_adaptive_initial_energy_nodes: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_adaptive_initial_energy_nodes"]
    )
    rcwa_adaptive_initial_c_nodes: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_adaptive_initial_c_nodes"]
    )
    rcwa_adaptive_iterations: int = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_adaptive_iterations"]
    )
    rcwa_adaptive_refine_fraction: float = field(
        default_factory=lambda: USER_PARAMETERS["rcwa_adaptive_refine_fraction"]
    )
    # Henke cache
    henke_cache_dir: str | None = field(
        default_factory=lambda: USER_PARAMETERS["henke_cache_dir"]
    )
    henke_allow_download: bool = field(
        default_factory=lambda: USER_PARAMETERS["henke_allow_download"]
    )

    # Scan
    energy_min_eV: float = field(
        default_factory=lambda: USER_PARAMETERS["energy_min_eV"]
    )
    energy_max_eV: float = field(
        default_factory=lambda: USER_PARAMETERS["energy_max_eV"]
    )
    c_min: float = field(
        default_factory=lambda: USER_PARAMETERS["c_min"]
    )
    c_max: float = field(
        default_factory=lambda: USER_PARAMETERS["c_max"]
    )
    n_energy: int = field(
        default_factory=lambda: USER_PARAMETERS["n_energy"]
    )
    n_c: int = field(
        default_factory=lambda: USER_PARAMETERS["n_c"]
    )

    edge_margin_mm: float = field(
        default_factory=lambda: USER_PARAMETERS["edge_margin_mm"]
    )
    crit_distance: float = field(
        default_factory=lambda: USER_PARAMETERS["crit_distance"]
    )

    @property
    def normalized_mirror_model(self):
        model = str(self.mirror_model).strip().lower()
        aliases = {
            "simple": "simple",
            "single": "simple",
            "single_layer": "simple",
            "multilayer": "multilayer",
            "multi": "multilayer",
        }
        if model not in aliases:
            raise ValueError("mirror_model must be 'simple' or 'multilayer'.")
        return aliases[model]

    @property
    def normalized_grating_model(self):
        model = str(self.grating_model).strip().lower()
        aliases = {
            "simple": "simple",
            "single": "simple",
            "single_layer": "simple",
            "multilayer": "multilayer",
            "multi": "multilayer",
        }
        if model not in aliases:
            raise ValueError("grating_model must be 'simple' or 'multilayer'.")
        if model == "multilayer" and self.normalized_grating_profile != "blazed":
            raise ValueError(
                "grating_model='multilayer' is implemented only for blazed gratings."
            )
        return aliases[model]

    @property
    def touch_diff_deg(self):
        """
        Representative actual surface-angle difference at crit_distance.

        The exact mechanical criterion remains the minimum distance between
        the finite mirror and grating segments. Since d=crit_distance is
        generally a contour in (E, c), there is not necessarily one unique
        angle. This property returns the median actual surface-angle
        difference |Theta - |beta|| along that contour.
        """
        return calculate_touch_diff_deg(self)


    @property
    def grating_period_nm(self):
        return 1.0e6 / float(self.groove_density_l_mm)

    @property
    def grating_blaze_depth_nm(self):
        tb = np.tan(np.deg2rad(float(self.grating_blaze_angle_deg)))
        if self.normalized_grating_model == "multilayer":
            ta = np.tan(np.deg2rad(float(self.grating_antiblaze_angle_deg)))
            return self.grating_period_nm * tb * ta / (tb + ta)
        return self.grating_period_nm * tb

    @property
    def normalized_grating_profile(self):
        profile = str(self.grating_profile).strip().lower()
        aliases = {
            "lamellar": "laminar",
            "laminar": "laminar",
            "blaze": "blazed",
            "blazed": "blazed",
            "sawtooth": "blazed",
            "saw-tooth": "blazed",
        }
        if profile not in aliases:
            raise ValueError(
                "grating_profile muss 'laminar' oder 'blazed' sein."
            )
        return aliases[profile]

    @property
    def c_offset_mm(self):
        if self.mirror_surface_axis_offset_mm is None:
            return float(self.beam_offset_mm)
        return float(self.mirror_surface_axis_offset_mm)

    @property
    def a_offset_mm(self):
        if self.mirror_downstream_edge_offset_mm is not None:
            return float(self.mirror_downstream_edge_offset_mm)

        # Für die nahezu horizontale Spiegeloberfläche ist dies die
        # natürliche Zuordnung eines center-to-center-Abstands.
        return float(self.optic_dx_mm - 0.5 * self.mirror_length_mm)


def wavelength_mm(energy_eV):
    return (HC_EV_NM / energy_eV) * 1e-6


def solve_alpha_beta(energy_eV, c, p: SX700Parameters, *, zero_order_theta=None):
    """Return the design convention alpha > 0, beta < 0 (normal angles)."""
    from beamline_core.pgm import grating_grazing_angles

    energy = np.asarray(energy_eV,dtype=float)
    with np.errstate(divide='ignore',invalid='ignore'):
        term = np.where(energy>0,p.diffraction_order*wavelength_mm(energy)*p.groove_density_l_mm,np.nan)
    grazing_in,grazing_out = grating_grazing_angles(term,c)
    alpha,beta = np.pi/2.-grazing_in,grazing_out-np.pi/2.
    if zero_order_theta is not None:
        # Parallel reflecting surfaces preserve the horizontal output for m = 0.
        at_zero_order = np.asarray(c)==1.
        alpha = np.where(at_zero_order,zero_order_theta,alpha)
        beta = np.where(at_zero_order,-zero_order_theta,beta)
    return alpha,beta


def _cross2(ax, ay, bx, by):
    return ax * by - ay * bx


def _mirror_geometry_from_theta(theta, p: SX700Parameters):
    """
    2D-SX700-Geometrie des Vorspiegels.

    D = downstream-Ende der optischen Spiegelfläche.
    u = Einheitsvektor von D Richtung upstream entlang der Spiegeloberfläche.

    Die Form entspricht der üblichen externen SX700-Rotationsachse mit
    den Offsets a, c, h, v.
    """
    a = p.a_offset_mm
    c = p.c_offset_mm
    h = p.mirror_axis_dx_mm
    v = p.mirror_grating_axis_dy_mm

    st = np.sin(theta)
    ct = np.cos(theta)

    with np.errstate(divide="ignore", invalid="ignore"):
        cot_theta = ct / st

        Dx = -((a - c * cot_theta) * st) + h
        Dy = -(c / st + (a - c * cot_theta) * ct) + v

    ux = -st
    uy = -ct

    return Dx, Dy, ux, uy



def _point_to_segment_distance_2d(px, py, ax, ay, bx, by):
    """
    Minimal Euclidean distance from point P to finite line segment A-B.

    All coordinates may be NumPy arrays of identical/broadcastable shape.
    """
    vx = bx - ax
    vy = by - ay
    wx = px - ax
    wy = py - ay

    vv = vx * vx + vy * vy

    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * vx + wy * vy) / vv

    t = np.clip(t, 0.0, 1.0)

    qx = ax + t * vx
    qy = ay + t * vy

    return np.hypot(px - qx, py - qy)


def _segment_to_segment_distance_2d(ax, ay, bx, by,
                                    cx, cy, dx, dy):
    """
    Minimal Euclidean distance between finite 2D segments A-B and C-D.

    The result is exactly zero if the two segments intersect.
    """
    d1 = _point_to_segment_distance_2d(ax, ay, cx, cy, dx, dy)
    d2 = _point_to_segment_distance_2d(bx, by, cx, cy, dx, dy)
    d3 = _point_to_segment_distance_2d(cx, cy, ax, ay, bx, by)
    d4 = _point_to_segment_distance_2d(dx, dy, ax, ay, bx, by)

    distance = np.minimum(
        np.minimum(d1, d2),
        np.minimum(d3, d4),
    )

    # Explicit finite-segment intersection test.
    rx = bx - ax
    ry = by - ay
    sx = dx - cx
    sy = dy - cy

    qpx = cx - ax
    qpy = cy - ay

    denominator = _cross2(rx, ry, sx, sy)
    eps = 1e-14

    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross2(qpx, qpy, sx, sy) / denominator
        u = _cross2(qpx, qpy, rx, ry) / denominator

    intersects = (
        (np.abs(denominator) > eps)
        & (t >= 0.0)
        & (t <= 1.0)
        & (u >= 0.0)
        & (u <= 1.0)
    )

    distance = np.where(intersects, 0.0, distance)

    finite_geometry = (
        np.isfinite(ax) & np.isfinite(ay)
        & np.isfinite(bx) & np.isfinite(by)
        & np.isfinite(cx) & np.isfinite(cy)
        & np.isfinite(dx) & np.isfinite(dy)
    )

    return np.where(finite_geometry, distance, np.nan)



def _clearance_and_angle(energy_eV, c, p):
    """Clearance and actual surface-angle difference without allocating ray maps."""
    alpha, beta = solve_alpha_beta(energy_eV,c,p)
    theta = (alpha-beta)/2
    dx,dy,ux,uy = _mirror_geometry_from_theta(theta,p)
    gx,gy = -np.sin(beta),np.cos(beta)
    half = p.grating_length_mm/2
    distance = _segment_to_segment_distance_2d(dx,dy,
        dx+p.mirror_length_mm*ux,dy+p.mirror_length_mm*uy,
        -half*gx,-half*gy,half*gx,half*gy)
    return distance,np.abs(np.degrees(theta)-np.abs(np.degrees(beta)))


def calculate_touch_diff_details(p):
    """Representative clearance-boundary angle, with exact bracketed roots.

    Touchdiff = abs(Theta - abs(beta)), NOT abs(Theta-beta_signed).
    A clearance limit is a contour, not generally a unique angle. We sample
    c uniformly, bracket crossings over the current energy range, then refine
    each crossing by bisection. The median and range describe that contour.
    Only geometry is evaluated, independent of optical data/plot resolution.
    No crossing returns NaN, never a fabricated constant. Mechanical angle
    limits do not trim the diagnostic contour (same convention as map hatching).
    """
    empty = {"value_deg":float("nan"),"min_deg":float("nan"),"max_deg":float("nan"),
             "crossings":0,"max_residual_mm":float("nan"),"status":"No clearance boundary in scan"}
    numbers = (p.energy_min_eV,p.energy_max_eV,p.c_min,p.c_max,p.crit_distance,
               p.mirror_length_mm,p.grating_length_mm,p.a_offset_mm,p.c_offset_mm,
               p.mirror_axis_dx_mm,p.mirror_grating_axis_dy_mm,p.groove_density_l_mm,p.diffraction_order)
    if not np.all(np.isfinite(numbers)) or p.energy_min_eV <= 0 or p.energy_max_eV <= p.energy_min_eV or p.c_min <= 1 or p.c_max <= p.c_min:
        return {**empty,"status":"Invalid geometry or scan range"}
    if p.crit_distance <= 0:
        return {**empty,"status":"Zero clearance has no unique angle (contact/overlap)"}
    energies = np.unique(np.r_[np.linspace(p.energy_min_eV,p.energy_max_eV,129),
                              np.geomspace(p.energy_min_eV,p.energy_max_eV,129)])
    cs = np.linspace(p.c_min,p.c_max,129)
    distances,_ = _clearance_and_angle(energies[None,:],cs[:,None],p)
    f = distances-p.crit_distance
    left,right = f[:,:-1],f[:,1:]
    finite = np.isfinite(left)&np.isfinite(right)
    crossing = finite & (((left < 0)&(right > 0))|((left > 0)&(right < 0))|
                         ((left == 0)&(right != 0))|((right == 0)&(left != 0)))
    rows,cols = np.where(crossing)
    if not len(rows):
        return empty
    lo,hi = energies[cols].copy(),energies[cols+1].copy()
    cc = cs[rows]
    flo = f[rows,cols].copy()
    # Preserve exact endpoint roots rather than replacing them by an interior point.
    exact_lo = flo == 0
    exact_hi = f[rows,cols+1] == 0
    hi[exact_lo] = lo[exact_lo]
    lo[exact_hi] = hi[exact_hi]
    for _ in range(35):
        mid = (lo+hi)/2
        fm = _clearance_and_angle(mid,cc,p)[0]-p.crit_distance
        same = (fm > 0) == (flo > 0)
        same &= fm != 0
        lo = np.where(same,mid,lo)
        flo = np.where(same,fm,flo)
        hi = np.where(~same,mid,hi)
    roots = (lo+hi)/2
    distance,angle = _clearance_and_angle(roots,cc,p)
    good = np.isfinite(angle)&(np.abs(distance-p.crit_distance)<1e-6)
    if not np.any(good):
        return empty
    angle = angle[good]
    return {"value_deg":float(np.median(angle)),"min_deg":float(np.min(angle)),
            "max_deg":float(np.max(angle)),"crossings":int(len(angle)),
            "max_residual_mm":float(np.max(np.abs(distance[good]-p.crit_distance))),
            "status":"Median angle at the clearance boundary in the current scan"}


def calculate_touch_diff_deg(p: SX700Parameters):
    """Median abs(Theta-abs(beta)) on the critical-clearance contour, in deg."""
    return calculate_touch_diff_details(p)["value_deg"]


def geometry_arrays(energies, c_values, p: SX700Parameters, *, zero_order_theta=None):
    """
    Vollständig vektorisierte Berechnung des E-c-Arbeitsbereichs.
    """
    E, C = np.meshgrid(energies, c_values)

    alpha, beta = solve_alpha_beta(E, C, p, zero_order_theta=zero_order_theta)
    optical = np.isfinite(alpha) & np.isfinite(beta)

    theta = 0.5 * (alpha - beta)
    theta_g = np.pi / 2.0 - theta

    Dx, Dy, umx, umy = _mirror_geometry_from_theta(theta, p)

    # Drei parallele Strahlen: unterer Rand, Mitte, oberer Rand.
    y_center = -p.beam_offset_mm
    ys = np.array([
        y_center - 0.5 * p.beam_height_mm,
        y_center,
        y_center + 0.5 * p.beam_height_mm,
    ])

    mirror_s = []
    mirror_x = []
    grating_s = []
    grating_x = []
    grating_y = []
    forward_to_grating = []
    t_to_grating = []

    # Reflektierte Richtung; für horizontalen Eingang:
    # delta = 180° - 2*Theta = 2*theta_g
    delta = np.pi - 2.0 * theta
    rdx = np.cos(delta)
    rdy = np.sin(delta)

    # Gitteroberfläche durch O=(0,0)
    ugx = -np.sin(beta)
    ugy = np.cos(beta)

    # -------------------------------------------------------------
    # Minimaler mechanischer Abstand Spiegel <-> Gitter
    #
    # Es wird der exakte minimale euklidische Abstand zwischen den
    # beiden ENDLICHEN 2D-Segmenten der optischen Oberflächen berechnet.
    # Halter, Substratdicken usw. sind hier nicht enthalten.
    # -------------------------------------------------------------
    mirror_down_x = Dx
    mirror_down_y = Dy
    mirror_up_x = Dx + p.mirror_length_mm * umx
    mirror_up_y = Dy + p.mirror_length_mm * umy

    grating_half = 0.5 * p.grating_length_mm
    grating_1_x = -grating_half * ugx
    grating_1_y = -grating_half * ugy
    grating_2_x = +grating_half * ugx
    grating_2_y = +grating_half * ugy

    mirror_grating_distance_mm = _segment_to_segment_distance_2d(
        mirror_down_x,
        mirror_down_y,
        mirror_up_x,
        mirror_up_y,
        grating_1_x,
        grating_1_y,
        grating_2_x,
        grating_2_y,
    )

    distance_critical = (
        optical
        & np.isfinite(mirror_grating_distance_mm)
        & (mirror_grating_distance_mm < float(p.crit_distance))
    )
    distance_ok = (
        optical
        & np.isfinite(mirror_grating_distance_mm)
        & ~distance_critical
    )

    den_rg = _cross2(rdx, rdy, ugx, ugy)

    for y_ray in ys:
        with np.errstate(divide="ignore", invalid="ignore"):
            s_m = (y_ray - Dy) / umy
            x_m = Dx + s_m * umx

            # Schnitt reflektierter Strahl mit Gittergerade.
            # p + t*r = s_g*u_g
            cross_p_ug = _cross2(x_m, y_ray, ugx, ugy)
            t_rg = -cross_p_ug / den_rg

            x_g = x_m + t_rg * rdx
            y_g = y_ray + t_rg * rdy

            # Koordinate entlang der Gitteroberfläche, bezogen auf Drehachse O.
            s_g = x_g * ugx + y_g * ugy

        mirror_s.append(s_m)
        mirror_x.append(x_m)
        grating_s.append(s_g)
        grating_x.append(x_g)
        grating_y.append(y_g)
        forward_to_grating.append(t_rg > 0)
        t_to_grating.append(t_rg)

    mirror_s = np.stack(mirror_s, axis=0)
    mirror_x = np.stack(mirror_x, axis=0)
    grating_s = np.stack(grating_s, axis=0)
    grating_x = np.stack(grating_x, axis=0)
    grating_y = np.stack(grating_y, axis=0)
    forward_to_grating = np.stack(forward_to_grating, axis=0)
    t_to_grating = np.stack(t_to_grating, axis=0)

    # -------------------------------------------------------------
    # Geometrischer Durchlassgrad der vertikalen Strahlhöhe
    #
    # Die Abbildungen
    #   y_Strahl -> Position auf Spiegel,
    #   y_Strahl -> Position auf Gitter
    # sind in dieser 2D-Geometrie linear.
    #
    # Deshalb kann der durchgelassene Anteil der Strahlhöhe exakt als
    # Schnitt mehrerer zulässiger y-Intervalle berechnet werden.
    #
    # throughput_fraction = 1.0  -> 100 % der Strahlhöhe passieren
    # throughput_fraction = 0.0  -> 0 % passieren
    #
    # Das ist ein GEOMETRISCHER Anteil der vertikalen Strahlhöhe.
    # Bei einem nicht-uniformen Intensitätsprofil (z.B. Gauß) ist dies
    # nicht automatisch identisch mit dem übertragenen Photonenfluss.
    # -------------------------------------------------------------

    m_min = p.edge_margin_mm
    m_max = p.mirror_length_mm - p.edge_margin_mm
    g_half = 0.5 * p.grating_length_mm - p.edge_margin_mm

    # Bisherige boolesche Prüfungen bleiben für Diagnose/Rückwärtskompatibilität.
    mirror_ok = (
        np.all(mirror_s >= m_min, axis=0)
        & np.all(mirror_s <= m_max, axis=0)
    )
    mirror_center_ok = (
        (mirror_s[1] >= m_min)
        & (mirror_s[1] <= m_max)
    )

    grating_ok = np.all(np.abs(grating_s) <= g_half, axis=0)
    grating_center_ok = np.abs(grating_s[1]) <= g_half

    sequence_ok = np.all(forward_to_grating, axis=0)
    sequence_center_ok = forward_to_grating[1]

    theta_deg = np.degrees(theta)
    beta_deg = np.degrees(beta)
    beta_abs_deg = np.abs(beta_deg)

    theta_min_ok = theta_deg >= p.theta_min_deg
    theta_max_ok = theta_deg <= p.theta_max_deg
    theta_ok = theta_min_ok & theta_max_ok

    beta_min_ok = beta_abs_deg >= p.beta_min_deg
    beta_max_ok = beta_abs_deg <= p.beta_max_deg
    beta_ok = beta_min_ok & beta_max_ok

    y_beam_low = y_center - 0.5 * p.beam_height_mm
    y_beam_high = y_center + 0.5 * p.beam_height_mm

    # Start: gesamte Strahlhöhe ist prinzipiell verfügbar.
    y_allowed_low = np.full_like(E, y_beam_low, dtype=float)
    y_allowed_high = np.full_like(E, y_beam_high, dtype=float)

    # ---- Spiegelintervall ----------------------------------------
    # s_m = (y - Dy) / umy
    # Die beiden Spiegelkanten entsprechen daher direkt zwei y-Grenzen.
    y_m1 = Dy + m_min * umy
    y_m2 = Dy + m_max * umy
    mirror_y_low = np.minimum(y_m1, y_m2)
    mirror_y_high = np.maximum(y_m1, y_m2)

    y_allowed_low = np.maximum(y_allowed_low, mirror_y_low)
    y_allowed_high = np.minimum(y_allowed_high, mirror_y_high)

    # ---- Gitterintervall -----------------------------------------
    # s_g(y) ist linear. Steigung aus unterem/oberem Randstrahl.
    if p.beam_height_mm > 0:
        slope_sg = (grating_s[2] - grating_s[0]) / p.beam_height_mm
    else:
        slope_sg = np.zeros_like(E)

    sg_center = grating_s[1]
    eps = 1e-14
    slope_nonzero = np.abs(slope_sg) > eps

    grating_y_low = np.full_like(E, -np.inf, dtype=float)
    grating_y_high = np.full_like(E, np.inf, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        yg1 = y_center + (-g_half - sg_center) / slope_sg
        yg2 = y_center + ( g_half - sg_center) / slope_sg

    grating_y_low[slope_nonzero] = np.minimum(yg1, yg2)[slope_nonzero]
    grating_y_high[slope_nonzero] = np.maximum(yg1, yg2)[slope_nonzero]

    # Falls s_g praktisch unabhängig von y ist, gilt entweder der ganze
    # Strahl oder gar nichts.
    sg_constant_outside = (~slope_nonzero) & (np.abs(sg_center) > g_half)
    grating_y_low[sg_constant_outside] = 1.0
    grating_y_high[sg_constant_outside] = 0.0

    y_allowed_low = np.maximum(y_allowed_low, grating_y_low)
    y_allowed_high = np.minimum(y_allowed_high, grating_y_high)

    # ---- Vorwärtsbedingung Spiegel -> Gitter ---------------------
    # Auch t_rg(y) ist linear; verlangt wird t_rg > 0.
    if p.beam_height_mm > 0:
        slope_t = (t_to_grating[2] - t_to_grating[0]) / p.beam_height_mm
    else:
        slope_t = np.zeros_like(E)

    t_center = t_to_grating[1]
    slope_t_nonzero = np.abs(slope_t) > eps

    seq_y_low = np.full_like(E, -np.inf, dtype=float)
    seq_y_high = np.full_like(E, np.inf, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        y_zero_t = y_center - t_center / slope_t

    # t(y) = t_center + slope_t * (y-y_center) > 0
    pos = slope_t > eps
    neg = slope_t < -eps
    seq_y_low[pos] = y_zero_t[pos]
    seq_y_high[neg] = y_zero_t[neg]

    t_constant_bad = (~slope_t_nonzero) & (t_center <= 0)
    seq_y_low[t_constant_bad] = 1.0
    seq_y_high[t_constant_bad] = 0.0

    y_allowed_low = np.maximum(y_allowed_low, seq_y_low)
    y_allowed_high = np.minimum(y_allowed_high, seq_y_high)

    # ---- Gesamter geometrischer Anteil ---------------------------
    if p.beam_height_mm > 0:
        transmitted_height = np.clip(
            y_allowed_high - y_allowed_low,
            0.0,
            p.beam_height_mm,
        )
        throughput_fraction = transmitted_height / p.beam_height_mm
        profile = getattr(p,'incident_profile',None)
        if profile is not None:
            low = np.interp(y_allowed_low-y_center,profile['y_mm'],profile['cdf'])
            high = np.interp(y_allowed_high-y_center,profile['y_mm'],profile['cdf'])
            throughput_fraction = np.clip(high-low,0.,1.)
    else:
        # Degenerierter Nullhöhen-Strahl: Zentralstrahl entscheidet.
        transmitted_height = np.zeros_like(E)
        throughput_fraction = (
            mirror_center_ok
            & grating_center_ok
            & sequence_center_ok
        ).astype(float)

    # Winkel-/Optiklösung gelten für den kompletten Strahlzustand.
    global_state_ok = optical & theta_ok & beta_ok

    throughput_fraction = np.where(
        global_state_ok,
        throughput_fraction,
        0.0,
    )

    throughput_percent = 100.0 * throughput_fraction

    # Für die Darstellung in 5-%-Stufen.
    throughput_percent_5 = 5.0 * np.round(throughput_percent / 5.0)
    throughput_percent_5 = np.clip(throughput_percent_5, 0.0, 100.0)

    # Bisherige Klassifikation bleibt zusätzlich verfügbar.
    center_ok = (
        optical
        & mirror_center_ok
        & grating_center_ok
        & sequence_center_ok
        & theta_ok
        & beta_ok
    )

    full_beam_ok = throughput_fraction >= (1.0 - 1e-12)
    partial_beam = (throughput_fraction > 0.0) & ~full_beam_ok
    center_outside = ~center_ok

    beam_class = np.zeros_like(E, dtype=np.uint8)
    beam_class[partial_beam] = 1
    beam_class[full_beam_ok] = 2

    # Rückwärtskompatibilität:
    valid = full_beam_ok

    return {
        "E": E,
        "C": C,
        "alpha": alpha,
        "beta": beta,
        "theta": theta,
        "theta_g": theta_g,
        "alpha_deg": np.degrees(alpha),
        "beta_deg": beta_deg,
        "beta_abs_deg": beta_abs_deg,
        "theta_deg": theta_deg,
        "theta_g_deg": np.degrees(theta_g),
        "mirror_s": mirror_s,
        "mirror_x": mirror_x,
        "grating_s": grating_s,
        "grating_x": grating_x,
        "grating_y": grating_y,
        "mirror_grating_distance_mm": mirror_grating_distance_mm,
        "distance_critical": distance_critical,
        "distance_ok": distance_ok,
        "mirror_ok": mirror_ok,
        "mirror_center_ok": mirror_center_ok,
        "grating_ok": grating_ok,
        "grating_center_ok": grating_center_ok,
        "sequence_ok": sequence_ok,
        "sequence_center_ok": sequence_center_ok,
        "theta_min_ok": theta_min_ok,
        "theta_max_ok": theta_max_ok,
        "theta_ok": theta_ok,
        "beta_min_ok": beta_min_ok,
        "beta_max_ok": beta_max_ok,
        "beta_ok": beta_ok,
        "optical": optical,
        "center_ok": center_ok,
        "full_beam_ok": full_beam_ok,
        "partial_beam": partial_beam,
        "center_outside": center_outside,
        "beam_class": beam_class,
        "transmitted_height_mm": transmitted_height,
        "throughput_fraction": throughput_fraction,
        "throughput_percent": throughput_percent,
        "throughput_percent_5": throughput_percent_5,
        "valid": valid,
    }



# =====================================================================
# Henke/CXRO optical constants + Fresnel mirror + 1D lamellar RCWA
# =====================================================================

HENKE_BASE_URL = "https://henke.lbl.gov/optical_constants/sf"

# Pure-element data needed to convert Henke f1/f2 to n = 1-delta+i*beta.
ELEMENT_DATA = {
    "Au": {"density_g_cm3": 19.32, "atomic_weight_g_mol": 196.96657},
    "Ir": {"density_g_cm3": 22.56, "atomic_weight_g_mol": 192.217},
    "Pt": {"density_g_cm3": 21.45, "atomic_weight_g_mol": 195.084},
    "W":  {"density_g_cm3": 19.25, "atomic_weight_g_mol": 183.84},
    "Si": {"density_g_cm3": 2.329, "atomic_weight_g_mol": 28.085},
    "Mo": {"density_g_cm3": 10.28, "atomic_weight_g_mol": 95.95},
    "C":  {"density_g_cm3": 2.267, "atomic_weight_g_mol": 12.011},
    "B":  {"density_g_cm3": 2.34, "atomic_weight_g_mol": 10.81},
    "Cr": {"density_g_cm3": 7.19, "atomic_weight_g_mol": 51.996},
    "Ni": {"density_g_cm3": 8.908, "atomic_weight_g_mol": 58.693},
    "Ru": {"density_g_cm3": 12.37, "atomic_weight_g_mol": 101.07},
    "Rh": {"density_g_cm3": 12.41, "atomic_weight_g_mol": 102.906},
}

AVOGADRO = 6.02214076e23
CLASSICAL_ELECTRON_RADIUS_CM = 2.8179403262e-13
_HENKE_MEMORY_CACHE = {}


def _default_cache_root():
    return Path(os.environ.get('BEAMLINE_MONODESIGN_CACHE',BASE_DIR/'results'/'monodesign_cache'))


def _henke_cache_path(element, p: SX700Parameters):
    if p.henke_cache_dir:
        cache_dir = Path(p.henke_cache_dir).expanduser()
    else:
        cache_dir = _default_cache_root() / "henke_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{element.lower()}.nff"



def _looks_like_henke_nff(raw):
    """Accept numeric CXRO tables, including comment-header files such as Cr."""
    if not raw or b"<html" in raw[:2048].lower() or b"<!doctype" in raw[:2048].lower():
        return False
    valid = 0
    for line in raw.decode("ascii", errors="ignore").splitlines():
        tokens = line.split()
        if len(tokens) < 3:
            continue
        try:
            energy, f1, f2 = map(float, tokens[:3])
        except ValueError:
            continue
        if energy > 0 and np.isfinite(energy) and np.isfinite(f1) and np.isfinite(f2) and f2 >= 0:
            valid += 1
    return valid >= 10



def _download_henke_urllib(url, timeout=30, context=None):
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "SX700-working-range/1.1",
            "Accept": "text/plain,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(
        request,
        timeout=timeout,
        context=context,
    ) as response:
        raw = response.read()

    if not _looks_like_henke_nff(raw):
        raise RuntimeError(
            "Serverantwort ist keine plausible Henke-.nff-Datei "
            "(möglicherweise Proxy-/Login-Seite)."
        )
    return raw


def _windows_trust_ssl_context():
    """
    SSLContext mit zusätzlichen Zertifikaten aus dem Windows-Zertifikatsspeicher.

    Das hilft insbesondere in Instituts-/Firmennetzen, wenn HTTPS durch einen
    lokalen Proxy inspiziert wird und dessen Root-CA zwar Windows/Browsern,
    aber nicht dem Python-OpenSSL-Kontext bekannt ist.
    """
    context = ssl.create_default_context()

    if sys.platform != "win32" or not hasattr(ssl, "enum_certificates"):
        return context

    pem_blocks = []

    for store_name in ("ROOT", "CA"):
        try:
            for cert_bytes, encoding_type, _ in ssl.enum_certificates(store_name):
                if encoding_type == "x509_asn":
                    try:
                        pem_blocks.append(
                            ssl.DER_cert_to_PEM_cert(cert_bytes)
                        )
                    except Exception:
                        pass
        except Exception:
            pass

    if pem_blocks:
        try:
            context.load_verify_locations(cadata="\n".join(pem_blocks))
        except Exception:
            # Default-Kontext bleibt trotzdem verwendbar.
            pass

    return context


def _download_henke_powershell(url, target_path, timeout=45):
    """
    Windows-Fallback über .NET/PowerShell.

    Verwendet Windows-Zertifikatsspeicher sowie die Standard-Anmeldedaten
    für einen eventuell konfigurierten Instituts-/Firmenproxy.
    """
    if sys.platform != "win32":
        raise RuntimeError("PowerShell-Fallback ist nur unter Windows verfügbar.")

    tmp_path = Path(str(target_path) + ".download.tmp")
    try:
        tmp_path.unlink(missing_ok=True)
    except TypeError:
        if tmp_path.exists():
            tmp_path.unlink()

    def ps_quote(value):
        return str(value).replace("'", "''")

    ps = (
        "$ErrorActionPreference='Stop'; "
        "$wc = New-Object System.Net.WebClient; "
        "$wc.UseDefaultCredentials = $true; "
        "if ($wc.Proxy -ne $null) { "
        "  $wc.Proxy.Credentials = "
        "    [System.Net.CredentialCache]::DefaultNetworkCredentials "
        "}; "
        "$wc.Headers['User-Agent'] = "
        "  'Mozilla/5.0 SX700-working-range/1.1'; "
        f"$wc.DownloadFile('{ps_quote(url)}','{ps_quote(tmp_path)}');"
    )

    completed = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy", "Bypass",
            "-Command", ps,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    if completed.returncode != 0:
        msg = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"PowerShell-Download fehlgeschlagen"
            + (f": {msg}" if msg else ".")
        )

    if not tmp_path.exists():
        raise RuntimeError("PowerShell meldete Erfolg, erzeugte aber keine Datei.")

    raw = tmp_path.read_bytes()
    try:
        tmp_path.unlink()
    except Exception:
        pass

    if not _looks_like_henke_nff(raw):
        raise RuntimeError(
            "PowerShell-Antwort ist keine plausible Henke-.nff-Datei "
            "(möglicherweise Proxy-/Login-Seite)."
        )

    return raw


def _download_henke_file(url, cache_path):
    """
    Robuster Download mit mehreren sicheren Strategien.

    Reihenfolge:
    1) normales urllib/Python-SSL
    2) urllib mit zusätzlichem Windows-Zertifikatsspeicher
    3) Windows PowerShell/.NET mit Default-Proxy-Credentials

    Es wird bewusst KEIN unverified SSL / CERT_NONE verwendet.
    """
    errors = []

    try:
        return _download_henke_urllib(url)
    except Exception as exc:
        errors.append(
            f"urllib/default: {type(exc).__name__}: {exc}"
        )

    if sys.platform == "win32":
        try:
            context = _windows_trust_ssl_context()
            return _download_henke_urllib(url, context=context)
        except Exception as exc:
            errors.append(
                f"urllib/Windows-Truststore: {type(exc).__name__}: {exc}"
            )

        try:
            return _download_henke_powershell(url, cache_path)
        except Exception as exc:
            errors.append(
                f"PowerShell/.NET: {type(exc).__name__}: {exc}"
            )

    raise RuntimeError(
        "Alle Downloadmethoden sind fehlgeschlagen:\n  - "
        + "\n  - ".join(errors)
    )


def load_henke_table(element, p: SX700Parameters):
    """
    Lädt die aktuelle Henke/CXRO-Datei Energy[eV], f1, f2.

    Die Datei wird lokal gecacht, damit weitere Läufe reproduzierbar und
    schnell sind. Wird eine bereits vorhandene Cache-Datei gefunden, wird
    NICHT erneut aus dem Netz geladen.
    """
    element = str(element).strip().capitalize()
    if not p.henke_cache_dir:
        # Use the same shipped scattering factors as the beamline tracers.
        from beamline_workbench_v0600 import _HEAT_ATOMIC_INDEX, _heat_atomic_table
        if element in _HEAT_ATOMIC_INDEX:
            return _heat_atomic_table(element)
    cache_path = _henke_cache_path(element, p)
    cache_key = str(cache_path.resolve())

    if cache_key in _HENKE_MEMORY_CACHE:
        return _HENKE_MEMORY_CACHE[cache_key]

    if not cache_path.exists():
        if not p.henke_allow_download:
            raise FileNotFoundError(
                f"Henke-Datei fehlt: {cache_path}\n"
                f"Download deaktiviert. Benötigte Datei: "
                f"{HENKE_BASE_URL}/{element.lower()}.nff"
            )

        url = f"{HENKE_BASE_URL}/{element.lower()}.nff"
        try:
            raw = _download_henke_file(url, cache_path)
            cache_path.write_bytes(raw)
            print(f"Henke/CXRO geladen und gecacht: {url}")
            print(f"Cache: {cache_path}")
        except Exception as exc:
            raise RuntimeError(
                f"Henke/CXRO-Daten für {element} konnten nicht geladen werden.\n"
                f"URL: {url}\n"
                f"Cache-Ziel: {cache_path}\n\n"
                f"Technische Ursache:\n{exc}\n\n"
                f"Der Link kann im Browser trotzdem funktionieren, wenn der Browser "
                f"den Windows-Zertifikatsspeicher oder eine authentifizierte "
                f"System-Proxyverbindung verwendet.\n"
                f"Alternativ kann die .nff-Datei manuell als {cache_path.name} "
                f"in den Cache-Ordner gelegt werden."
            ) from exc

    rows = []
    for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", ".").split()
        if len(parts) < 3:
            continue
        try:
            e, f1, f2 = map(float, parts[:3])
        except ValueError:
            continue
        # Henke kennzeichnet nicht verfügbare f1-Werte unterhalb bestimmter
        # Energien mit -9999. Diese Punkte dürfen nicht interpoliert werden.
        if f1 < -1000 or not np.isfinite(f1) or not np.isfinite(f2):
            continue
        rows.append((e, f1, f2))

    if len(rows) < 10:
        raise ValueError(f"Henke-Datei {cache_path} enthält zu wenige gültige Datenpunkte.")

    arr = np.asarray(rows, dtype=float)
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]

    # Exakt doppelte Energien können durch gerundete Edge-Stützstellen
    # vorkommen. Für np.interp behalten wir den jeweils letzten Wert.
    e = arr[:, 0]
    _, reverse_idx = np.unique(e[::-1], return_index=True)
    keep = np.sort(len(e) - 1 - reverse_idx)
    arr = arr[keep]

    result = (arr[:, 0], arr[:, 1], arr[:, 2])
    _HENKE_MEMORY_CACHE[cache_key] = result
    return result


def _element_properties(element, density_override=None):
    element = str(element).strip().capitalize()
    if element not in ELEMENT_DATA:
        raise ValueError(
            f"Für {element!r} fehlen Dichte/Atommasse in ELEMENT_DATA."
        )
    props = ELEMENT_DATA[element]
    density = (
        props["density_g_cm3"]
        if density_override is None
        else float(density_override)
    )
    return density, props["atomic_weight_g_mol"]


def henke_refractive_index(element, energy_eV, p: SX700Parameters,
                           density_g_cm3=None, table=None):
    """
    Komplexer Brechungsindex n = 1 - delta + i*beta aus Henke f1/f2.
    Reine Elemente, Massendichte in g/cm^3.
    """
    if _is_b4c(element):
        return _b4c_refractive_index(energy_eV, p, table=table)

    if table is None:
        table = load_henke_table(element, p)
    e_tab, f1_tab, f2_tab = table

    E = np.asarray(energy_eV, dtype=float)
    if np.nanmin(E) < e_tab[0] or np.nanmax(E) > e_tab[-1]:
        raise ValueError(
            f"Energie außerhalb Henke-Datenbereich für {element}: "
            f"{e_tab[0]:g} ... {e_tab[-1]:g} eV"
        )

    f1 = np.interp(E, e_tab, f1_tab)
    f2 = np.interp(E, e_tab, f2_tab)

    density, atomic_weight = _element_properties(element, density_g_cm3)
    number_density_cm3 = density / atomic_weight * AVOGADRO
    wavelength_cm = wavelength_mm(E) * 0.1  # mm -> cm

    prefactor = (
        CLASSICAL_ELECTRON_RADIUS_CM
        * wavelength_cm**2
        * number_density_cm3
        / (2.0 * np.pi)
    )

    delta = prefactor * f1
    beta_n = prefactor * f2
    return 1.0 - delta + 1j * beta_n


def _physical_sqrt(z):
    """Quadratwurzel mit physikalischem Zweig: Re>=0 bzw. Im>=0."""
    q = np.sqrt(np.asarray(z, dtype=complex))
    flip = (
        (np.imag(q) < -1e-13)
        | ((np.abs(np.imag(q)) <= 1e-13) & (np.real(q) < 0))
    )
    return np.where(flip, -q, q)


def fresnel_reflectivity_s(n_material, normal_angle_rad, wavelength_nm,
                           roughness_nm=0.0):
    """
    s/TE-Fresnel-Reflektivität Vakuum -> semi-infinites Material.

    normal_angle_rad ist der Winkel gegen die Flächennormale.
    Die CXRO-übliche grazing angle ist 90° - normal_angle.

    Rauheit: Nevot-Croce-Faktor auf der Fresnel-Amplitude.
    """
    n = np.asarray(n_material, dtype=complex)
    theta = np.asarray(normal_angle_rad, dtype=float)
    lam = np.asarray(wavelength_nm, dtype=float)

    kx = np.sin(theta)
    kz0 = np.cos(theta) + 0j
    kz1 = _physical_sqrt(n**2 - kx**2)

    r = (kz0 - kz1) / (kz0 + kz1)

    sigma = float(roughness_nm)
    if sigma > 0:
        k0 = 2.0 * np.pi / lam
        # Nevot-Croce amplitude factor exp(-2*kz0*kz1*sigma^2),
        # wobei die kz hier die dimensionslosen Normalanteile sind.
        r = r * np.exp(-2.0 * (k0**2) * kz0 * kz1 * sigma**2)

    return np.clip(np.abs(r)**2, 0.0, 1.0)


def _epsilon_convolution_binary(eps_land, eps_groove, land_fraction, orders):
    """Fourier-Konvolutionsmatrix eines zentrierten Rechteckprofils."""
    dm = orders[:, None] - orders[None, :]
    coeff = (
        (eps_land - eps_groove)
        * land_fraction
        * np.sinc(dm * land_fraction)
    ).astype(complex)
    coeff[dm == 0] += eps_groove
    return coeff


def _epsilon_convolution_from_x_profile(eps_x, orders):
    """Fourier convolution matrix for arbitrary periodic epsilon(x)."""
    eps_x = np.asarray(eps_x, dtype=complex)
    n = len(eps_x)
    if n < 32:
        raise ValueError("At least 32 x-samples are required.")

    coeff_fft = np.fft.fft(eps_x) / float(n)
    dm = np.asarray(orders[:, None] - orders[None, :], dtype=int)
    coeff = np.empty(dm.shape, dtype=complex)
    for delta in np.unique(dm):
        coeff[dm == delta] = coeff_fft[int(delta) % n]
    return coeff


def _epsilon_convolution_interval(eps_material, eps_vacuum, fraction,
                                  center_fraction, orders):
    """
    Fourier-Konvolutionsmatrix eines Materialintervalls innerhalb einer Periode.

    fraction        : Materialbreite / Periode
    center_fraction : Mittelpunkt des Materialintervalls / Periode

    Im Gegensatz zum zentrierten Lamellargitter ist die Phasenlage hier
    wesentlich. Dadurch kann die Orientierung eines Blaze-/Sägezahnprofils
    rigoros dargestellt werden.
    """
    fraction = float(fraction)
    if fraction <= 0.0:
        return np.eye(len(orders), dtype=complex) * complex(eps_vacuum)
    if fraction >= 1.0:
        return np.eye(len(orders), dtype=complex) * complex(eps_material)

    dm = orders[:, None] - orders[None, :]
    coeff = (
        (complex(eps_material) - complex(eps_vacuum))
        * fraction
        * np.sinc(dm * fraction)
        * np.exp(-2j * np.pi * dm * float(center_fraction))
    ).astype(complex)
    coeff[dm == 0] += complex(eps_vacuum)
    return coeff


def _blaze_surface_height_nm(x_nm, period_nm, blaze_angle_deg,
                             anti_blaze_angle_deg, blaze_direction=+1):
    """Periodic substrate height, measured UP from the profile valley.

    +1 has a long facet falling with x. With kx_inc = -sin(alpha), this
    orientation blazes the positive reflected diffraction orders, matching
    the Simple sawtooth solver. The short facet returns to the next ridge.
    """
    period = float(period_nm)
    blaze = float(blaze_angle_deg)
    anti = float(anti_blaze_angle_deg)
    if not (period > 0 and 0 <= blaze < 90 and 0 < anti < 90):
        raise ValueError("Need period > 0, 0 <= blaze < 90 and 0 < antiblaze < 90 deg.")
    if int(blaze_direction) not in (-1, 1):
        raise ValueError("blaze_direction must be +1 or -1.")
    x = np.mod(np.asarray(x_nm, dtype=float), period)
    if int(blaze_direction) < 0:
        x = period - x
    tb, ta = np.tan(np.deg2rad(blaze)), np.tan(np.deg2rad(anti))
    long_width = period * ta / (tb + ta)
    height = long_width * tb
    surface = np.where(x <= long_width, height - tb*x,
                       ta*(x-long_width))
    return np.clip(surface, 0.0, height), float(height)


def _conformal_blaze_epsilon_layers(
    period_nm, blaze_angle_deg, anti_blaze_angle_deg,
    material1_n, material2_n, substrate_n,
    thickness1_nm, thickness2_nm, periods, harmonics,
    x_samples=512, z_slices=240, blaze_direction=+1, return_inverse=False,
):
    """Finite conformal ML grating; layers returned VACUUM -> SUBSTRATE.

    Model: repeated VERTICAL offsets of the two-facet substrate profile.
    Thicknesses are measured along the nominal surface normal (z), not along
    each local facet normal. This is a translated-profile conformal model,
    not a deposition/morphology simulation.

    From substrate upward each period is material1, then material2; thus
    material2 is the top layer. The builder uses upward height internally,
    then REVERSES the slices for the downward-propagating RCWA solvers.
    The +order blaze orientation and full top surface span are used consistently.

    A uniform z mesh is augmented by interface extrema. This retains exact
    layer boundaries in the planar limit and prevents a thin film being lost
    entirely. The number of actual slices can exceed z_slices. Adjacent
    identical textures are merged without changing the represented structure.
    """
    period = float(period_nm)
    t1, t2 = float(thickness1_nm), float(thickness2_nm)
    count = int(periods)
    nx = int(x_samples)
    nz = max(32, int(z_slices))
    if period <= 0 or t1 <= 0 or t2 < 0 or count < 1:
        raise ValueError("Invalid ML thickness, period or bilayer count.")
    if nx < max(32, 4*int(harmonics)+1):
        raise ValueError("ML x samples must be >= max(32, 4*Fourier half-width+1).")
    xs = (np.arange(nx, dtype=float)+0.5)*period/nx
    surface, height = _blaze_surface_height_nm(
        xs, period, blaze_angle_deg, anti_blaze_angle_deg, blaze_direction)
    pitch = t1+t2
    total_height = count*pitch
    span = total_height+height
    offsets = np.unique(np.r_[np.arange(count+1)*pitch,
                              np.arange(count)*pitch+t1])
    edges = np.unique(np.round(np.r_[np.linspace(0.0, span, nz+1),
                                     offsets, offsets+height], 12))
    edges = edges[(edges >= 0) & (edges <= span+1e-10)]
    edges[0], edges[-1] = 0.0, span
    orders = np.arange(-int(harmonics), int(harmonics)+1)
    eps1, eps2, eps_sub = (complex(n)**2 for n in
                           (material1_n, material2_n, substrate_n))
    layers, thicknesses, inverse_layers = [], [], []
    # Traverse decreasing physical height: vacuum first, substrate last.
    for lower, upper in zip(edges[:-1][::-1], edges[1:][::-1]):
        dz = float(upper-lower)
        if dz <= 1e-12:
            continue
        rel = 0.5*(lower+upper)-surface
        eps_x = np.full(nx, eps_sub, dtype=complex)
        inside = (rel >= 0) & (rel < total_height)
        if np.any(inside):
            phase = np.mod(rel[inside], pitch)
            eps_x[inside] = np.where(phase < t1, eps1, eps2)
        eps_x[rel >= total_height] = 1.0+0j
        conv = _epsilon_convolution_from_x_profile(eps_x, orders)
        inverse_conv = _epsilon_convolution_from_x_profile(1.0/eps_x, orders) if return_inverse else None
        if layers and np.array_equal(conv, layers[-1]):
            thicknesses[-1] += dz
        else:
            layers.append(conv)
            if return_inverse:
                inverse_layers.append(inverse_conv)
            thicknesses.append(dz)
    return (layers, thicknesses, inverse_layers) if return_inverse else (layers, thicknesses)


def _batched_modal_layer_data(layer_eps_conv, kx, k0):
    """Batched modal eigendecomposition for all c points at one energy."""
    layer_eps_conv = np.asarray(layer_eps_conv, dtype=complex)
    kx = np.asarray(kx, dtype=float)
    n_c, n_orders = kx.shape
    a = np.broadcast_to(layer_eps_conv, (n_c, n_orders, n_orders)).copy()
    idx = np.arange(n_orders)
    a[:, idx, idx] -= (kx ** 2)
    eigvals, W = np.linalg.eig(a)
    q = _physical_sqrt(eigvals)
    V = W * q[:, None, :]
    return q, W, V


def _batched_interface_scattering(W_upper, V_upper, W_lower, V_lower):
    """Exact RCWA interface matching for all c points simultaneously."""
    n_c, n = W_upper.shape[:2]
    m = 2 * n
    M = np.empty((n_c, m, m), dtype=complex)
    B = np.empty((n_c, m, m), dtype=complex)
    M[:, :n, :n] = W_lower
    M[:, :n, n:] = -W_upper
    M[:, n:, :n] = V_lower
    M[:, n:, n:] = V_upper
    B[:, :n, :n] = W_upper
    B[:, :n, n:] = -W_lower
    B[:, n:, :n] = V_upper
    B[:, n:, n:] = V_lower
    X = np.linalg.solve(M, B)
    # X maps [a_upper, b_lower] -> [a_lower, b_upper], hence:
    # R_uu = upper output from upper input, T_ul = upper output from lower input,
    # T_lu = lower output from upper input, R_ll = lower output from lower input.
    return X[:, n:, :n], X[:, n:, n:], X[:, :n, :n], X[:, :n, n:]


def _batched_combine_lower_reflection(R_lower, W_upper, V_upper, W_lower, V_lower):
    """Combine a lower-stack reflection with one RCWA interface, batched in c."""
    R_uu, T_ul, T_lu, R_ll = _batched_interface_scattering(
        W_upper, V_upper, W_lower, V_lower
    )
    n_c, n, _ = R_lower.shape
    I = np.broadcast_to(np.eye(n, dtype=complex), (n_c, n, n))
    A = I - R_ll @ R_lower
    X = np.linalg.solve(A, T_lu)
    return R_uu + T_ul @ R_lower @ X


def _checked_reflected_efficiency(amplitudes, kz_vac, orders, diffraction_order):
    """Flux-normalized reflection; reject numerical failures instead of hiding them."""
    amplitudes = np.asarray(amplitudes, complex)
    kz_vac = np.asarray(kz_vac, complex)
    central = int(np.flatnonzero(np.asarray(orders) == 0)[0])
    incident = np.real(kz_vac[:, central])
    if np.any(incident <= 0) or not np.isfinite(amplitudes).all():
        raise ArithmeticError("Invalid incident flux or non-finite ML RCWA amplitudes.")
    propagating = (np.real(kz_vac) > 0) & (np.abs(np.imag(kz_vac)) <= 1e-8)
    eta = np.where(propagating, np.real(kz_vac)/incident[:, None]*np.abs(amplitudes)**2, 0.0)
    total = np.sum(eta, axis=1)
    if not np.isfinite(eta).all() or np.any(total > 1.0+1e-6):
        raise ArithmeticError(
            "ML RCWA violates passive reflected-power balance (sum R > 1 or NaN). "
            "Check optical constants and numerical resolution; values were not clipped to 100%.")
    target = np.flatnonzero(np.asarray(orders) == int(diffraction_order))
    return np.clip(eta[:, int(target[0])], 0.0, 1.0) if target.size else np.zeros(len(incident))


def rcwa_multilayer_te_efficiency_batched(
    wavelength_nm, period_nm, layer_eps_convs, layer_thicknesses_nm,
    n_substrate, alpha_rad_array, diffraction_order=1, harmonics=9,
):
    """
    Batched, stable 1-D TE RCWA for a complete conformal staircase.

    One energy is evaluated for all c nodes simultaneously. This gives the
    same modal/interface equations as the scalar stable solver, but replaces the
    Python loop over c by batched NumPy eigensolves and matrix solves.
    """
    alpha_rad_array = np.asarray(alpha_rad_array, dtype=float)
    n_c = alpha_rad_array.size
    if harmonics < abs(diffraction_order) + 1:
        raise ValueError("rcwa_harmonics too small for requested diffraction order.")
    if len(layer_eps_convs) != len(layer_thicknesses_nm) or not layer_eps_convs:
        raise ValueError("RCWA layers and thicknesses must match and be non-empty.")

    orders = np.arange(-harmonics, harmonics + 1, dtype=int)
    n_orders = len(orders)
    center = harmonics
    k0 = 2.0 * np.pi / float(wavelength_nm)
    grating_ratio = float(wavelength_nm) / float(period_nm)
    kx = -np.sin(alpha_rad_array)[:, None] + orders[None, :] * grating_ratio

    kz_vac = _physical_sqrt(1.0 - kx**2)
    kz_sub = _physical_sqrt(complex(n_substrate)**2 - kx**2)

    # Bottom boundary: last finite layer -> substrate.
    _, W_last, V_last = _batched_modal_layer_data(
        layer_eps_convs[-1], kx, k0
    )
    W_sub = np.broadcast_to(np.eye(n_orders, dtype=complex), (n_c, n_orders, n_orders))
    V_sub = np.zeros_like(W_sub)
    idx = np.arange(n_orders)
    V_sub[:, idx, idx] = kz_sub
    R_lower = _batched_interface_scattering(W_last, V_last, W_sub, V_sub)[0]

    # Add each layer upward. Diagonal phase propagation is done by elementwise
    # multiplication, avoiding explicit diagonal matrices.
    for j in range(len(layer_eps_convs) - 1, 0, -1):
        q_j, W_j, V_j = _batched_modal_layer_data(layer_eps_convs[j], kx, k0)
        P = np.exp(1j * q_j * k0 * float(layer_thicknesses_nm[j]))
        R_at_top = R_lower * P[:, :, None] * P[:, None, :]

        _, W_up, V_up = _batched_modal_layer_data(layer_eps_convs[j - 1], kx, k0)
        R_lower = _batched_combine_lower_reflection(
            R_at_top, W_up, V_up, W_j, V_j
        )

    q0, W0, V0 = _batched_modal_layer_data(layer_eps_convs[0], kx, k0)
    P0 = np.exp(1j * q0 * k0 * float(layer_thicknesses_nm[0]))
    R_bottom0 = R_lower * P0[:, :, None] * P0[:, None, :]

    W_vac = np.broadcast_to(np.eye(n_orders, dtype=complex), (n_c, n_orders, n_orders))
    V_vac = np.zeros_like(W_vac)
    V_vac[:, idx, idx] = kz_vac
    R_matrix = _batched_combine_lower_reflection(
        R_bottom0, W_vac, V_vac, W0, V0
    )

    incident = np.zeros((n_c, n_orders), dtype=complex)
    incident[:, center] = 1.0
    R = np.einsum('cij,cj->ci', R_matrix, incident)
    return _checked_reflected_efficiency(R, kz_vac, orders, diffraction_order)


def _rcwa_layer_transfer_te(eps_conv, Kx, k0, thickness_nm):
    """
    Zustandsmatrix einer homogenen RCWA-Tiefenschicht für TE.

    Zustandsvektor:
        [E ; H]
    mit H = (1/(i*k0)) dE/dz.

    Die Formulierung reproduziert für eine einzelne Binärschicht den
    bisherigen direkten Lamellar-Solver bis auf numerisches Rundungsrauschen.
    """
    A = eps_conv - Kx @ Kx
    eigvals, W = np.linalg.eig(A)
    q = _physical_sqrt(eigvals)
    V = W @ np.diag(q)

    phi = q * float(k0) * float(thickness_nm)
    C = np.diag(np.cos(phi))
    S = np.diag(np.sin(phi))

    try:
        Winv = np.linalg.inv(W)
    except np.linalg.LinAlgError:
        Winv = np.linalg.pinv(W, rcond=1e-12)
    try:
        Vinv = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        Vinv = np.linalg.pinv(V, rcond=1e-12)

    return np.block([
        [W @ C @ Winv,       1j * W @ S @ Vinv],
        [1j * V @ S @ Winv,       V @ C @ Vinv],
    ])


def _rcwa_layer_modal_data(eps_conv, Kx, k0):
    """Return q, W and V=W@diag(q) for one RCWA layer."""
    A = np.asarray(eps_conv, dtype=complex) - Kx @ Kx
    eigvals, W = np.linalg.eig(A)
    q = _physical_sqrt(eigvals)
    V = W @ np.diag(q)
    return q, W, V


def _rcwa_interface_scattering(W_upper, V_upper, W_lower, V_lower):
    """Exact modal scattering matrices at an RCWA layer interface.

    At the interface we impose continuity of the Fourier components of E and H:

        W_u(a_u + b_u) = W_l(a_l + b_l)
        V_u(a_u - b_u) = V_l(a_l - b_l)

    where a is the downward/forward modal amplitude and b is the upward/backward
    amplitude. This full modal matching is required when the two periodic media
    have different eigenvectors W; scalar/admittance-only matching is not valid
    for a general RCWA interface.
    """
    n = W_upper.shape[0]
    # Unknowns are [a_lower, b_upper]. Incoming amplitudes are [a_upper, b_lower].
    M = np.block([
        [W_lower, -W_upper],
        [V_lower,  V_upper],
    ])
    B = np.block([
        [W_upper, -W_lower],
        [V_upper,  V_lower],
    ])

    try:
        X = np.linalg.solve(M, B)
    except np.linalg.LinAlgError:
        X = np.linalg.lstsq(M, B, rcond=1e-12)[0]

    T_lu = X[:n, :n]
    R_ll = X[:n, n:]
    R_uu = X[n:, :n]
    T_ul = X[n:, n:]

    return R_uu, T_ul, T_lu, R_ll


def _rcwa_combine_lower_reflection(
    R_lower,
    W_upper, V_upper,
    W_lower, V_lower,
):
    """Combine a lower-stack reflection with one exact RCWA interface."""
    R_uu, T_ul, T_lu, R_ll = _rcwa_interface_scattering(
        W_upper, V_upper, W_lower, V_lower
    )
    n = R_lower.shape[0]
    I = np.eye(n, dtype=complex)
    A = I - R_ll @ R_lower

    try:
        X = np.linalg.solve(A, T_lu)
    except np.linalg.LinAlgError:
        X = np.linalg.lstsq(A, T_lu, rcond=1e-12)[0]

    return R_uu + T_ul @ R_lower @ X


def rcwa_multilayer_te_efficiency_stable(wavelength_nm, period_nm,
                                  layer_eps_convs, layer_thicknesses_nm,
                                  n_substrate, alpha_rad,
                                  diffraction_order=1, harmonics=9):
    """Stable 1D-TE RCWA for a stack of periodic staircase layers.

    Uses exact modal boundary matching and Redheffer-style reflection
    cascading, avoiding exponentially growing transfer matrices.
    """
    if harmonics < abs(diffraction_order) + 1:
        raise ValueError("rcwa_harmonics ist zu klein für die gewünschte Ordnung.")
    if len(layer_eps_convs) != len(layer_thicknesses_nm):
        raise ValueError("RCWA-Layer und Layerdicken passen nicht zusammen.")
    if len(layer_eps_convs) == 0:
        raise ValueError("Mindestens eine RCWA-Profilschicht ist erforderlich.")

    orders = np.arange(-harmonics, harmonics + 1, dtype=int)
    n_orders = len(orders)
    center = harmonics

    k0 = 2.0 * np.pi / float(wavelength_nm)
    grating_ratio = float(wavelength_nm) / float(period_nm)
    kx = -np.sin(float(alpha_rad)) + orders * grating_ratio
    Kx = np.diag(kx.astype(complex))

    kz_vac = _physical_sqrt(1.0 - kx**2)
    kz_sub = _physical_sqrt(complex(n_substrate)**2 - kx**2)

    W_vac = np.eye(n_orders, dtype=complex)
    V_vac = np.diag(kz_vac)
    W_sub = np.eye(n_orders, dtype=complex)
    V_sub = np.diag(kz_sub)

    # Bottom stack: start from the interface between the last periodic layer
    # and the semi-infinite substrate.
    _, W_last, V_last = _rcwa_layer_modal_data(
        layer_eps_convs[-1], Kx, k0
    )
    R_lower = _rcwa_interface_scattering(
        W_last, V_last, W_sub, V_sub
    )[0]

    # Add finite layers upward. R_lower is expressed in the basis of layer j.
    for j in range(len(layer_eps_convs) - 1, 0, -1):
        q_j, W_j, V_j = _rcwa_layer_modal_data(
            layer_eps_convs[j], Kx, k0
        )
        P_j = np.diag(
            np.exp(1j * q_j * k0 * float(layer_thicknesses_nm[j]))
        )
        R_at_top_j = P_j @ R_lower @ P_j

        _, W_up, V_up = _rcwa_layer_modal_data(
            layer_eps_convs[j - 1], Kx, k0
        )
        R_lower = _rcwa_combine_lower_reflection(
            R_at_top_j,
            W_up, V_up,
            W_j, V_j,
        )

    # Propagate through the topmost finite layer to its top interface.
    q0, W0, V0 = _rcwa_layer_modal_data(
        layer_eps_convs[0], Kx, k0
    )
    P0 = np.diag(
        np.exp(1j * q0 * k0 * float(layer_thicknesses_nm[0]))
    )
    R_bottom0 = P0 @ R_lower @ P0

    R_matrix = _rcwa_combine_lower_reflection(
        R_bottom0,
        W_vac, V_vac,
        W0, V0,
    )

    incident = np.zeros(n_orders, dtype=complex)
    incident[center] = 1.0
    R = R_matrix @ incident

    return float(_checked_reflected_efficiency(
        R[None, :], kz_vac[None, :], orders, diffraction_order)[0])


def rcwa_multilayer_te_efficiency(wavelength_nm, period_nm,
                                  layer_eps_convs, layer_thicknesses_nm,
                                  n_substrate, alpha_rad,
                                  diffraction_order=1, harmonics=9):
    """
    Rigorose 1D-TE-RCWA für einen Stapel von Profilscheiben.

    Das erlaubt beliebige 1D-Oberflächenprofile als Staircase-
    Approximation. Für Blaze wird die schräge Facette in dünne
    Tiefenscheiben zerlegt.

    Der Solver verwendet dieselbe SX700-Vorzeichenkonvention wie der
    Lamellar-Solver:
        m*lambda/d = sin(alpha) + sin(beta), beta < 0.
    """
    if harmonics < abs(diffraction_order) + 1:
        raise ValueError(
            "rcwa_harmonics ist zu klein für die gewünschte Ordnung."
        )
    if len(layer_eps_convs) != len(layer_thicknesses_nm):
        raise ValueError("RCWA-Layer und Layerdicken passen nicht zusammen.")
    if len(layer_eps_convs) == 0:
        raise ValueError("Mindestens eine RCWA-Profilschicht ist erforderlich.")

    orders = np.arange(-harmonics, harmonics + 1, dtype=int)
    n_orders = len(orders)
    center = harmonics

    k0 = 2.0 * np.pi / float(wavelength_nm)
    grating_ratio = float(wavelength_nm) / float(period_nm)
    kx = -np.sin(float(alpha_rad)) + orders * grating_ratio
    Kx = np.diag(kx.astype(complex))

    eps_sub = complex(n_substrate)**2
    kz_vac = _physical_sqrt(1.0 - kx**2)
    kz_sub = _physical_sqrt(eps_sub - kx**2)
    Kz_vac = np.diag(kz_vac)
    Kz_sub = np.diag(kz_sub)

    # Zustand von Profiloberseite -> Substrat.
    M_total = np.eye(2 * n_orders, dtype=complex)
    for eps_conv, thickness_nm in zip(
        layer_eps_convs, layer_thicknesses_nm
    ):
        M_layer = _rcwa_layer_transfer_te(
            np.asarray(eps_conv, dtype=complex),
            Kx,
            k0,
            thickness_nm,
        )
        M_total = M_layer @ M_total

    A = M_total[:n_orders, :n_orders]
    B = M_total[:n_orders, n_orders:]
    C = M_total[n_orders:, :n_orders]
    D = M_total[n_orders:, n_orders:]

    # Effektive Admittanz am oberen Rand des Reliefs aus der
    # semi-infiniten Substrat-Randbedingung H_bottom=Kz_sub*E_bottom.
    lhs = D - Kz_sub @ B
    rhs_y = Kz_sub @ A - C
    try:
        Y_top = np.linalg.solve(lhs, rhs_y)
    except np.linalg.LinAlgError:
        Y_top, *_ = np.linalg.lstsq(lhs, rhs_y, rcond=1e-12)

    incident = np.zeros(n_orders, dtype=complex)
    incident[center] = 1.0

    # Kz_vac (I-R) = Y_top (I+R)
    lhs_r = Kz_vac + Y_top
    rhs_r = (Kz_vac - Y_top) @ incident
    try:
        R = np.linalg.solve(lhs_r, rhs_r)
    except np.linalg.LinAlgError:
        R, *_ = np.linalg.lstsq(lhs_r, rhs_r, rcond=1e-12)

    idx_arr = np.where(orders == int(diffraction_order))[0]
    if len(idx_arr) != 1:
        return 0.0
    idx = int(idx_arr[0])

    kz_inc = float(np.real(kz_vac[center]))
    kz_out = kz_vac[idx]

    if (
        kz_inc <= 0
        or np.real(kz_out) <= 0
        or abs(np.imag(kz_out)) > 1e-8
    ):
        return 0.0

    efficiency = np.real(kz_out) / kz_inc * abs(R[idx])**2
    return float(np.clip(np.real(efficiency), 0.0, 1.0))

def rcwa_blazed_te_efficiency(wavelength_nm, period_nm, blaze_angle_deg,
                              n_material, alpha_rad,
                              diffraction_order=1, harmonics=9,
                              slices=12, blaze_direction=+1):
    """
    Rigorose 1D-TE-RCWA eines idealen Sägezahn-/Blaze-Reflexionsgitters.

    Geometrie:
      - eine lange Blaze-Facette pro Periode
      - periodischer steiler Rücksprung am Periodenrand
      - Profiltiefe h = d * tan(gamma)
      - Vakuum über dem Metall, semi-infinites Metall darunter

    Die schräge Oberfläche wird in 'slices' horizontale Tiefenscheiben
    zerlegt. In jeder Scheibe ist der Querschnitt binär; die Material-
    füllung wächst linear mit der Tiefe. Das ist eine rigorose RCWA des
    gestuften Profils; mit steigender Scheibenzahl konvergiert sie gegen
    das ideale Sägezahnprofil.

    blaze_direction:
      +1 -> Blaze in Richtung der positiven RCWA-Beugungsordnung
      -1 -> gespiegeltes Profil
    """
    if slices < 2:
        raise ValueError("rcwa_blaze_slices muss mindestens 2 sein.")
    if float(blaze_angle_deg) <= 0.0:
        raise ValueError("grating_blaze_angle_deg muss > 0 sein.")
    if int(blaze_direction) not in (-1, +1):
        raise ValueError("grating_blaze_direction muss +1 oder -1 sein.")

    depth_nm = (
        float(period_nm)
        * np.tan(np.deg2rad(float(blaze_angle_deg)))
    )
    if depth_nm <= 0.0:
        return 0.0

    orders = np.arange(-harmonics, harmonics + 1, dtype=int)
    eps_material = complex(n_material)**2
    eps_vacuum = 1.0 + 0j

    layer_eps_convs = []
    layer_thicknesses = []
    dz = depth_nm / int(slices)

    # z läuft von der höchsten Ridge-Spitze nach unten.
    # Beim idealen Sägezahn wächst der Materialanteil linear 0 -> 1.
    for j in range(int(slices)):
        fraction = (j + 0.5) / float(slices)

        if int(blaze_direction) > 0:
            # Materialintervall [0, fraction*d]
            center_fraction = 0.5 * fraction
        else:
            # Gespiegeltes Profil: [(1-fraction)*d, d]
            center_fraction = 1.0 - 0.5 * fraction

        eps_conv = _epsilon_convolution_interval(
            eps_material,
            eps_vacuum,
            fraction,
            center_fraction,
            orders,
        )
        layer_eps_convs.append(eps_conv)
        layer_thicknesses.append(dz)

    return rcwa_multilayer_te_efficiency(
        wavelength_nm,
        period_nm,
        layer_eps_convs,
        layer_thicknesses,
        n_material,
        alpha_rad,
        diffraction_order=diffraction_order,
        harmonics=harmonics,
    )


def rcwa_lamellar_te_efficiency(wavelength_nm, period_nm, depth_nm,
                                 valley_fraction, n_material,
                                 alpha_rad, diffraction_order=1,
                                 harmonics=9):
    """
    Rigorose 1D-RCWA für ein laminares Reflexionsgitter, s/TE-Polarisation.

    Modell:
      - Vakuum oberhalb des Gitters
      - rechteckige Rille mit Tiefe depth_nm
      - Land aus Beschichtungsmaterial, Rille mit Vakuum gefüllt
      - darunter semi-infinites Substrat aus demselben Material

    Die Vorzeichenkonvention ist an die SX700-Gleichung angepasst:
        m*lambda/d = sin(alpha) + sin(beta), beta < 0
    Daher wird der einfallende tangentiale k-Vektor als -sin(alpha)
    angesetzt; RCWA-Ordnung +m entspricht der gewünschten Beugungsordnung.
    """
    if harmonics < abs(diffraction_order) + 1:
        raise ValueError("rcwa_harmonics ist zu klein für die gewünschte Ordnung.")
    if not (0.0 < valley_fraction < 1.0):
        raise ValueError("grating_valley_fraction muss zwischen 0 und 1 liegen.")

    land_fraction = 1.0 - float(valley_fraction)
    orders = np.arange(-harmonics, harmonics + 1, dtype=int)
    n_orders = len(orders)
    center = harmonics

    k0 = 2.0 * np.pi / float(wavelength_nm)
    grating_ratio = float(wavelength_nm) / float(period_nm)
    kx = -np.sin(float(alpha_rad)) + orders * grating_ratio

    Kx = np.diag(kx.astype(complex))
    eps_material = complex(n_material)**2
    eps_conv = _epsilon_convolution_binary(
        eps_material,
        1.0 + 0j,
        land_fraction,
        orders,
    )

    # TE-Wellengleichung: d2E/dz2 + k0^2 (eps - Kx^2) E = 0
    A = eps_conv - Kx @ Kx
    eigvals, W = np.linalg.eig(A)
    q = _physical_sqrt(eigvals)
    Q = np.diag(q)
    V = W @ Q

    phase = q * k0 * float(depth_nm)
    Xp = np.diag(np.exp(1j * phase))
    Xm = np.diag(np.exp(-1j * phase))

    kz_vac = _physical_sqrt(1.0 - kx**2)
    kz_sub = _physical_sqrt(eps_material - kx**2)
    Kz_vac = np.diag(kz_vac)
    Kz_sub = np.diag(kz_sub)

    I = np.eye(n_orders, dtype=complex)
    Z = np.zeros((n_orders, n_orders), dtype=complex)

    # Unbekannte [R, a, b, T]. Direkte Randwertlösung vermeidet die
    # numerische Multiplikation langer Transfermatrizen.
    system = np.block([
        [ I,       -W,          -W,          Z],
        [-Kz_vac,  -V,           V,          Z],
        [ Z,        W @ Xp,      W @ Xm,     -I],
        [ Z,        V @ Xp,     -V @ Xm, -Kz_sub],
    ])

    incident = np.zeros(n_orders, dtype=complex)
    incident[center] = 1.0
    rhs = np.concatenate([
        -incident,
        -kz_vac[center] * incident,
        np.zeros(n_orders, dtype=complex),
        np.zeros(n_orders, dtype=complex),
    ])

    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        # Seltene numerische Singularität nahe einer Anomalie.
        solution, *_ = np.linalg.lstsq(system, rhs, rcond=1e-12)

    R = solution[:n_orders]
    idx_arr = np.where(orders == int(diffraction_order))[0]
    if len(idx_arr) != 1:
        return 0.0
    idx = int(idx_arr[0])

    kz_inc = float(np.real(kz_vac[center]))
    kz_out = kz_vac[idx]

    # Nur propagierende Vakuumordnung trägt Fernfeldleistung.
    if kz_inc <= 0 or np.real(kz_out) <= 0 or abs(np.imag(kz_out)) > 1e-8:
        return 0.0

    efficiency = np.real(kz_out) / kz_inc * abs(R[idx])**2
    return float(np.clip(np.real(efficiency), 0.0, 1.0))


def grating_roughness_factor(energy_eV, alpha_rad, beta_rad, sigma_nm):
    """
    Debye-Waller/Nevot-Croce-artige Intensitätsdämpfung der diffraktierten
    Ordnung durch statistische Höhenrauheit.

    Für Spekularreflexion reduziert sich dies auf
        exp[-(4*pi*sigma*sin(grazing)/lambda)^2].
    """
    sigma = float(sigma_nm)
    if sigma <= 0:
        return 1.0
    lam_nm = HC_EV_NM / float(energy_eV)
    k0 = 2.0 * np.pi / lam_nm
    qz = k0 * (np.cos(alpha_rad) + np.cos(abs(beta_rad)))
    attenuation = np.exp(-(sigma * qz)**2)
    return float(attenuation) if np.ndim(attenuation) == 0 else attenuation


def _simple_film_epsilon_layers(period_nm, profile, film_n, substrate_n,
                                  thickness_nm, harmonics, blaze_angle_deg=0.0,
                                  groove_depth_nm=0.0, valley_fraction=0.5,
                                  slices=24, blaze_direction=+1, return_inverse=False):
    """Single finite film on a patterned substrate, VACUUM -> SUBSTRATE.

    The top interface is a vertical translation by thickness_nm of the
    substrate profile. Film thickness is measured along the nominal surface
    normal, NOT along local facet normals. This is not a deposition model.
    Simple/blazed retains the legacy sawtooth (vertical antiblaze/reset).
    Simple/laminar retains its centered rectangular land. Fourier interval
    coefficients are analytic; no lateral pixel sampling is introduced.
    Homogeneous depth gaps are represented by one exact propagation slab.
    """
    period, thickness = float(period_nm), float(thickness_nm)
    if period <= 0 or thickness < 0 or not np.isfinite(thickness):
        raise ValueError("Simple film needs a positive period and finite thickness >= 0.")
    if int(blaze_direction) not in (-1, 1):
        raise ValueError("Blaze direction must be +1 or -1.")
    profile = str(profile).lower()
    if profile == "blazed":
        if not 0 <= float(blaze_angle_deg) < 90 or int(slices) < 2:
            raise ValueError("Invalid Simple blaze angle or depth-slice count.")
        height = period * np.tan(np.deg2rad(float(blaze_angle_deg)))
    elif profile == "laminar":
        height = float(groove_depth_nm)
        if height < 0 or not 0 < float(valley_fraction) < 1:
            raise ValueError("Invalid laminar depth or valley fraction.")
    else:
        raise ValueError("Simple film profile must be blazed or laminar.")
    orders = np.arange(-int(harmonics), int(harmonics)+1)
    identity = np.eye(len(orders), dtype=complex)
    ef, es = complex(film_n)**2, complex(substrate_n)**2
    if height <= 1e-14:
        return ([identity*ef], [thickness], [identity/ef]) if return_inverse else ([identity*ef], [thickness])
    breaks = np.unique([0.0, height, thickness, height+thickness])
    edges = [float(breaks[0])]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        mid = (lo+hi)/2
        patterned = (0 < mid < height) or (thickness < mid < thickness+height)
        count = max(1, int(np.ceil((hi-lo)*int(slices)/height))) if profile == "blazed" and patterned else 1
        edges.extend(np.linspace(lo,hi,count+1)[1:].tolist())
    layers, depths, inverse_layers = [], [], []
    for lo,hi in zip(edges[:-1][::-1], edges[1:][::-1]):
        z = (lo+hi)/2
        if profile == "laminar":
            land = es if z < height else ef if z < height+thickness else 1.0
            valley = es if z < 0 else ef if z < thickness else 1.0
            conv = _epsilon_convolution_binary(land, valley, 1-float(valley_fraction), orders)
            if return_inverse:
                inverse_conv = _epsilon_convolution_binary(1/land, 1/valley, 1-float(valley_fraction), orders)
        else:
            f_sub = float(np.clip((height-z)/height,0,1))
            f_total = float(np.clip((height+thickness-z)/height,0,1))
            def interval(fraction):
                center = 0.5*fraction if int(blaze_direction)>0 else 1-0.5*fraction
                return _epsilon_convolution_interval(1.0,0.0,fraction,center,orders)
            conv = identity + (ef-1)*interval(f_total) + (es-ef)*interval(f_sub)
            if return_inverse:
                inverse_conv = identity + (1/ef-1)*interval(f_total) + (1/es-1/ef)*interval(f_sub)
        if layers and np.array_equal(conv,layers[-1]):
            depths[-1] += float(hi-lo)
        else:
            layers.append(conv)
            if return_inverse:
                inverse_layers.append(inverse_conv)
            depths.append(float(hi-lo))
    return (layers, depths, inverse_layers) if return_inverse else (layers, depths)


def normalized_polarization(value):
    """Canonical linear polarization for a coplanar, isotropic 1D PGM."""
    name = str(value).strip().lower()
    aliases = {"s": "s", "te": "s", "p": "p", "tm": "p"}
    if name not in aliases:
        raise ValueError("Polarization must be s/TE or p/TM.")
    return aliases[name]


def parratt_reflectivity_p(wavelength_nm, normal_angle_rad, layer_indices,
                           layer_thicknesses_nm, substrate_index, roughness_nm=0.0):
    """p/TM reflectivity of a finite isotropic stack, vacuum -> substrate.

    TM tangential-field admittance is kz/epsilon; propagation still uses kz.
    The same Nevot-Croce interface model as for s is used, with physical kz,
    NOT admittance in the roughness exponent. Reflection uses H amplitudes;
    vacuum incident/reflected flux normalization is identical for s and p.
    """
    lam, theta = np.broadcast_arrays(np.asarray(wavelength_nm, float),
                                     np.asarray(normal_angle_rad, float))
    shape = lam.shape
    if len(layer_indices) != len(layer_thicknesses_nm):
        raise ValueError("Mirror indices and film thicknesses must match.")
    if any(not np.isfinite(t) or t < 0 for t in layer_thicknesses_nm):
        raise ValueError("Mirror film thicknesses must be finite and nonnegative.")
    media = [np.ones(shape, complex)] + [np.broadcast_to(np.asarray(n, complex), shape)
              for n in layer_indices] + [np.broadcast_to(np.asarray(substrate_index, complex), shape)]
    eps = [n*n for n in media]
    kz = [2*np.pi/lam * _physical_sqrt(e-np.sin(theta)**2) for e in eps]
    admittance = [q/e for q, e in zip(kz, eps)]
    sigma = max(0.0, float(roughness_nm))
    reflected = np.zeros(shape, complex)
    # Last interface first; after it, propagate through its upper film.
    for j in range(len(media)-2, -1, -1):
        y0, y1 = admittance[j:j+2]
        interface = (y0-y1)/(y0+y1)
        if sigma:
            interface *= np.exp(-2*kz[j]*kz[j+1]*sigma*sigma)
        if j+1 < len(media)-1:
            phase = np.exp(2j*kz[j+1]*float(layer_thicknesses_nm[j]))
            reflected = (interface+reflected*phase)/(1+interface*reflected*phase)
        else:
            reflected = interface
    result = np.abs(reflected)**2
    return np.clip(result, 0.0, 1.0)


def _tm_modal_layer_data(eps_conv, reciprocal_eps_conv, kx):
    """Li inverse-factorized TM modes (H_y, E_x), batched over angles.

    E = Fourier convolution of epsilon; A = convolution of 1/epsilon.
    A is NOT inv(E). The lamellar slice eigenproblem is
        q^2 H = inv(A) @ (I - Kx @ inv(E) @ Kx) @ H,
    and E_x = A @ H @ diag(q). This follows the inverse-factorization
    formulation of Lalanne/Morris (1996), Li (1996).
    References: doi:10.1364/JOSAA.13.000779; doi:10.1364/JOSAA.13.001870.
    Uniform media reduce
    exactly to q^2 = epsilon-kx^2 and E_x = q/epsilon H.
    For sloping interfaces this remains the existing staircase model;
    Fourier width AND depth discretization require convergence checks.
    """
    eps_conv = np.asarray(eps_conv, complex)
    reciprocal_eps_conv = np.asarray(reciprocal_eps_conv, complex)
    kx = np.asarray(kx, float)
    count, n = kx.shape
    identity = np.eye(n, dtype=complex)
    inverse_eps_matrix = np.linalg.solve(eps_conv, identity)
    b = identity[None, :, :] - kx[:, :, None]*inverse_eps_matrix[None, :, :]*kx[:, None, :]
    a = np.linalg.solve(np.broadcast_to(reciprocal_eps_conv, (count,n,n)), b)
    eigvals, w = np.linalg.eig(a)
    q = _physical_sqrt(eigvals)
    v = (reciprocal_eps_conv[None, :, :] @ w)*q[:, None, :]
    return q, w, v


def rcwa_tm_efficiency_batched(wavelength_nm, period_nm, layer_eps_convs,
                               layer_reciprocal_eps_convs, layer_thicknesses_nm,
                               n_substrate, alpha_rad_array,
                               diffraction_order=1, harmonics=9):
    """Stable 1D p/TM reflection cascade, with actual reciprocal-epsilon data.

    Vacuum incidence, isotropic nonmagnetic media, in-plane diffraction.
    All finite layers must be supplied from vacuum to substrate.
    No TE efficiency scaling or Fresnel-ratio approximation is used.
    """
    angles = np.asarray(alpha_rad_array, float).ravel()
    if not len(angles):
        return np.empty(0, float)
    h = int(harmonics)
    if h < abs(int(diffraction_order))+1:
        raise ValueError("RCWA Fourier half-width too small for the requested order.")
    if not (len(layer_eps_convs) == len(layer_reciprocal_eps_convs) == len(layer_thicknesses_nm)) or not len(layer_eps_convs):
        raise ValueError("TM RCWA requires matching epsilon, reciprocal-epsilon and thickness lists.")
    if wavelength_nm <= 0 or period_nm <= 0 or not np.all(np.isfinite(angles)):
        raise ValueError("Invalid wavelength, period or incidence angle for TM RCWA.")
    if any(not np.isfinite(t) or t < 0 for t in layer_thicknesses_nm):
        raise ValueError("RCWA layer thicknesses must be finite and nonnegative.")
    orders = np.arange(-h,h+1)
    n, count = len(orders), len(angles)
    k0 = 2*np.pi/float(wavelength_nm)
    kx = -np.sin(angles)[:, None]+orders[None, :]*float(wavelength_nm)/float(period_nm)
    kz_vac = _physical_sqrt(1-kx*kx)
    eps_sub = complex(n_substrate)**2
    kz_sub = _physical_sqrt(eps_sub-kx*kx)
    identity = np.broadcast_to(np.eye(n, dtype=complex), (count,n,n))
    v_sub = np.zeros((count,n,n),complex)
    idx = np.arange(n)
    v_sub[:,idx,idx] = kz_sub/eps_sub

    def modal(j):
        return _tm_modal_layer_data(layer_eps_convs[j], layer_reciprocal_eps_convs[j], kx)

    q, w, v = modal(len(layer_eps_convs)-1)
    reflected = _batched_interface_scattering(w,v,identity,v_sub)[0]
    for j in range(len(layer_eps_convs)-1, 0, -1):
        phase = np.exp(1j*q*k0*float(layer_thicknesses_nm[j]))
        at_top = reflected*phase[:,:,None]*phase[:,None,:]
        qu, wu, vu = modal(j-1)
        reflected = _batched_combine_lower_reflection(at_top,wu,vu,w,v)
        q,w,v = qu,wu,vu
    phase = np.exp(1j*q*k0*float(layer_thicknesses_nm[0]))
    at_top = reflected*phase[:,:,None]*phase[:,None,:]
    v_vac = np.zeros((count,n,n),complex)
    v_vac[:,idx,idx] = kz_vac
    reflection_matrix = _batched_combine_lower_reflection(at_top,identity,v_vac,w,v)
    reflected_amplitudes = reflection_matrix[:,:,h]
    return _checked_reflected_efficiency(reflected_amplitudes,kz_vac,orders,diffraction_order)


def _grating_tm_efficiency_c_array(energy_eV, c_values, p, grating_tables=None,
                                   harmonics=None, blaze_slices=None,
                                   conformal_x_samples=None, conformal_z_slices=None):
    """TM entry point shared by single-state, map, pool and convergence runs."""
    c_values = np.asarray(c_values,float).ravel()
    alpha,beta = solve_alpha_beta(float(energy_eV),c_values,p)
    valid = np.isfinite(alpha)&np.isfinite(beta)
    output = np.zeros(c_values.size,float)
    if not np.any(valid):
        return output
    tables = grating_tables or {}
    if not isinstance(tables,dict):
        tables = {p.grating_coating:tables}
    h = int(p.rcwa_harmonics if harmonics is None else harmonics)
    if p.normalized_grating_model == "multilayer":
        n1 = _material_n(p.grating_ml_material1,energy_eV,p,table=tables.get(p.grating_ml_material1))
        n2 = _material_n(p.grating_ml_material2,energy_eV,p,table=tables.get(p.grating_ml_material2))
        ns = _material_n(p.grating_substrate,energy_eV,p,table=tables.get(p.grating_substrate))
        layers, depths, reciprocal = _conformal_blaze_epsilon_layers(
            p.grating_period_nm,p.grating_blaze_angle_deg,p.grating_antiblaze_angle_deg,
            n1,n2,ns,p.grating_ml_thickness1_nm,p.grating_ml_thickness2_nm,p.grating_ml_periods,h,
            x_samples=p.rcwa_conformal_x_samples if conformal_x_samples is None else int(conformal_x_samples),
            z_slices=p.rcwa_conformal_z_slices if conformal_z_slices is None else int(conformal_z_slices),
            blaze_direction=p.grating_blaze_direction,return_inverse=True)
    else:
        nf = _material_n(p.grating_coating,energy_eV,p,table=tables.get(p.grating_coating),
                         density_override=p.grating_density_g_cm3)
        ns = (_material_n(p.grating_substrate,energy_eV,p,table=tables.get(p.grating_substrate))
              if p.grating_simple_finite else nf)
        thickness = p.grating_layer1_thickness_nm if p.grating_simple_finite else 0.0
        layers, depths, reciprocal = _simple_film_epsilon_layers(
            p.grating_period_nm,p.normalized_grating_profile,nf,ns,thickness,h,
            blaze_angle_deg=p.grating_blaze_angle_deg,groove_depth_nm=p.grating_groove_depth_nm,
            valley_fraction=p.grating_valley_fraction,
            slices=p.rcwa_blaze_slices if blaze_slices is None else int(blaze_slices),
            blaze_direction=p.grating_blaze_direction,return_inverse=True)
    efficiency = rcwa_tm_efficiency_batched(HC_EV_NM/float(energy_eV),p.grating_period_nm,
        layers,reciprocal,depths,ns,alpha[valid],diffraction_order=p.diffraction_order,harmonics=h)
    efficiency *= grating_roughness_factor(energy_eV,alpha[valid],beta[valid],p.grating_rms_roughness_nm)
    output[valid] = efficiency
    return output


def grating_efficiency_single(
    energy_eV, c, p: SX700Parameters, grating_tables=None,
    harmonics=None, blaze_slices=None, conformal_x_samples=None, conformal_z_slices=None,
):
    """
    Absolute efficiency of the selected diffraction order.

    Model selection:
      - Simple finite film: finite coating and substrate, stable RCWA;
      - Simple bulk: semi-infinite coating solvers;
      - blazed Multilayer: two-facet multilayer RCWA.

    Only Simple finite-film mode uses grating_layer1_thickness_nm.
    Legacy bulk mode deliberately ignores this thickness and the substrate.
    """
    if normalized_polarization(p.polarization) == "p":
        return float(_grating_tm_efficiency_c_array(
            energy_eV, [c], p, grating_tables=grating_tables,
            harmonics=harmonics, blaze_slices=blaze_slices,
            conformal_x_samples=conformal_x_samples,
            conformal_z_slices=conformal_z_slices)[0])

    alpha, beta = solve_alpha_beta(float(energy_eV), float(c), p)
    if not np.isfinite(alpha) or not np.isfinite(beta):
        return 0.0

    h = p.rcwa_harmonics if harmonics is None else int(harmonics)
    period_nm = p.grating_period_nm
    profile = p.normalized_grating_profile
    model = p.normalized_grating_model

    # -----------------------------------------------------------------
    # Finite Simple coatings use the stable reflection-cascade solver.
    # The bulk branch describes a semi-infinite coating rather than a finite film.
    # -----------------------------------------------------------------
    if model == "simple" and p.grating_simple_finite:
        tables = grating_tables or {}
        coating_table = tables.get(p.grating_coating) if isinstance(tables, dict) else tables
        substrate_table = tables.get(p.grating_substrate) if isinstance(tables, dict) else None
        nf = _material_n(p.grating_coating, float(energy_eV), p,
                         table=coating_table, density_override=p.grating_density_g_cm3)
        ns = _material_n(p.grating_substrate, float(energy_eV), p, table=substrate_table)
        layers, depths = _simple_film_epsilon_layers(
            p.grating_period_nm, profile, nf, ns, p.grating_layer1_thickness_nm, h,
            blaze_angle_deg=p.grating_blaze_angle_deg,
            groove_depth_nm=p.grating_groove_depth_nm,
            valley_fraction=p.grating_valley_fraction,
            slices=p.rcwa_blaze_slices if blaze_slices is None else int(blaze_slices),
            blaze_direction=p.grating_blaze_direction)
        eta = rcwa_multilayer_te_efficiency_stable(
            HC_EV_NM/float(energy_eV), period_nm, layers, depths, ns, alpha,
            diffraction_order=p.diffraction_order, harmonics=h)
        return float(eta * grating_roughness_factor(
            float(energy_eV), alpha, beta, p.grating_rms_roughness_nm))

    if model == "simple" and profile in ("laminar", "blazed"):
        tables = grating_tables or {}
        if isinstance(tables, dict):
            table = tables.get(p.grating_coating)
        else:
            # Backward compatibility with the old positional table argument.
            table = tables

        if table is None:
            table = load_henke_table(p.grating_coating, p)

        n_grating = henke_refractive_index(
            p.grating_coating,
            float(energy_eV),
            p,
            density_g_cm3=p.grating_density_g_cm3,
            table=table,
        )

        if profile == "laminar":
            eta = rcwa_lamellar_te_efficiency(
                HC_EV_NM / float(energy_eV),
                period_nm,
                p.grating_groove_depth_nm,
                p.grating_valley_fraction,
                complex(n_grating),
                alpha,
                diffraction_order=p.diffraction_order,
                harmonics=h,
            )
        else:
            nslices = (
                int(p.rcwa_blaze_slices)
                if blaze_slices is None
                else int(blaze_slices)
            )
            eta = rcwa_blazed_te_efficiency(
                HC_EV_NM / float(energy_eV),
                period_nm,
                p.grating_blaze_angle_deg,
                complex(n_grating),
                alpha,
                diffraction_order=p.diffraction_order,
                harmonics=h,
                slices=nslices,
                blaze_direction=p.grating_blaze_direction,
            )

        eta *= grating_roughness_factor(
            float(energy_eV), alpha, beta,
            p.grating_rms_roughness_nm,
        )
        return float(np.clip(eta, 0.0, 1.0))

    # -----------------------------------------------------------------
    # New path: only a TRUE multilayer blazed grating uses the conformal
    # RCWA representation.
    # -----------------------------------------------------------------
    if model == "multilayer" and profile == "blazed":
        tables = grating_tables or {}
        n1 = _material_n(
            p.grating_ml_material1,
            float(energy_eV),
            p,
            table=tables.get(p.grating_ml_material1),
        )
        n2 = _material_n(
            p.grating_ml_material2,
            float(energy_eV),
            p,
            table=tables.get(p.grating_ml_material2),
        )
        ns = _material_n(
            p.grating_substrate,
            float(energy_eV),
            p,
            table=tables.get(p.grating_substrate),
        )

        layers, thicknesses = _conformal_blaze_epsilon_layers(
            p.grating_period_nm,
            p.grating_blaze_angle_deg,
            p.grating_antiblaze_angle_deg,
            n1,
            n2,
            ns,
            p.grating_ml_thickness1_nm,
            p.grating_ml_thickness2_nm,
            p.grating_ml_periods,
            h,
            x_samples=(p.rcwa_conformal_x_samples if conformal_x_samples is None else int(conformal_x_samples)),
            z_slices=(p.rcwa_conformal_z_slices if conformal_z_slices is None else int(conformal_z_slices)),
            blaze_direction=p.grating_blaze_direction,
        )

        eta = rcwa_multilayer_te_efficiency_stable(
            HC_EV_NM / float(energy_eV),
            p.grating_period_nm,
            layers,
            thicknesses,
            ns,
            alpha,
            diffraction_order=p.diffraction_order,
            harmonics=h,
        )

        eta *= grating_roughness_factor(
            float(energy_eV), alpha, beta,
            p.grating_rms_roughness_nm,
        )
        return float(np.clip(eta, 0.0, 1.0))

    raise ValueError(
        "Supported grating configurations: laminar/simple, "
        "blazed/simple, blazed/multilayer."
    )



def parratt_reflectivity_s(
    wavelength_nm, normal_angle_rad, layer_indices,
    layer_thicknesses_nm, substrate_index, roughness_nm=0.0,
):
    """Vectorized TE/s-polarized multilayer Fresnel/Parratt recursion for a finite stack."""
    lam = np.asarray(wavelength_nm, dtype=float)
    theta = np.asarray(normal_angle_rad, dtype=float)
    shape = np.broadcast(lam, theta).shape
    lam = np.broadcast_to(lam, shape)
    theta = np.broadcast_to(theta, shape)

    k0 = 2.0 * np.pi / lam
    kx2 = np.sin(theta) ** 2
    layers = [np.asarray(n, dtype=complex) for n in layer_indices]
    layers = [np.broadcast_to(n, shape) for n in layers]
    ns = np.broadcast_to(np.asarray(substrate_index, dtype=complex), shape)

    media = [np.ones(shape, dtype=complex)] + layers + [ns]
    kz = [k0 * _physical_sqrt(n**2 - kx2) for n in media]

    if not layers:
        r = (kz[0] - kz[1]) / (kz[0] + kz[1])
        return np.clip(np.abs(r) ** 2, 0.0, 1.0)

    sigma = max(0.0, float(roughness_nm))
    r_eff = (kz[-2] - kz[-1]) / (kz[-2] + kz[-1])
    if sigma > 0.0:
        r_eff *= np.exp(-2.0 * kz[-2] * kz[-1] * sigma**2)

    # Work upward: for interface j/j+1, phase is acquired in medium j+1.
    for j in range(len(layers) - 2, -1, -1):
        kz_upper = kz[j + 1]
        kz_lower = kz[j + 2]
        r_int = (kz_upper - kz_lower) / (kz_upper + kz_lower)
        if sigma > 0.0:
            r_int *= np.exp(-2.0 * kz_upper * kz_lower * sigma**2)
        phase = np.exp(2j * kz_lower * float(layer_thicknesses_nm[j + 1]))
        den = 1.0 + r_int * r_eff * phase
        r_eff = np.divide(
            r_int + r_eff * phase, den,
            out=np.zeros_like(den, dtype=complex),
            where=np.abs(den) > 1e-30,
        )

    kz_upper = kz[0]
    kz_lower = kz[1]
    r_int = (kz_upper - kz_lower) / (kz_upper + kz_lower)
    if sigma > 0.0:
        r_int *= np.exp(-2.0 * kz_upper * kz_lower * sigma**2)
    phase = np.exp(2j * kz_lower * float(layer_thicknesses_nm[0]))
    den = 1.0 + r_int * r_eff * phase
    r_total = np.divide(
        r_int + r_eff * phase, den,
        out=np.zeros_like(den, dtype=complex),
        where=np.abs(den) > 1e-30,
    )
    return np.clip(np.abs(r_total) ** 2, 0.0, 1.0)


def _is_b4c(material):
    return str(material).strip().upper() == "B4C"


def _load_compound_table_b4c(p):
    """Build an interpolatable B4C f1/f2 table from the user-provided B and C tables."""
    b_table = load_henke_table("B", p)
    c_table = load_henke_table("C", p)

    eb, f1b, f2b = b_table
    ec, f1c, f2c = c_table
    emin = max(float(eb[0]), float(ec[0]))
    emax = min(float(eb[-1]), float(ec[-1]))
    if emax <= emin:
        raise ValueError("B- und C-Henke-Datenbereiche haben keinen gemeinsamen Energiebereich.")

    e = np.unique(np.concatenate([eb[(eb >= emin) & (eb <= emax)],
                                  ec[(ec >= emin) & (ec <= emax)]]))
    if e.size < 10:
        raise ValueError("Zu wenige gemeinsame B/C-Henke-Stützstellen für B4C.")
    f1 = 4.0 * np.interp(e, eb, f1b) + np.interp(e, ec, f1c)
    f2 = 4.0 * np.interp(e, eb, f2b) + np.interp(e, ec, f2c)
    return e, f1, f2


def _b4c_refractive_index(energy_eV, p, table=None):
    """Complex refractive index of stoichiometric B4C from atomic B/C f1/f2."""
    if isinstance(table, dict):
        eb, f1b, f2b = table["B"]
        ec, f1c, f2c = table["C"]
    else:
        # If no preloaded pair was supplied, load the user's B and C data.
        eb, f1b, f2b = load_henke_table("B", p)
        ec, f1c, f2c = load_henke_table("C", p)

    E = np.asarray(energy_eV, dtype=float)
    if np.nanmin(E) < max(eb[0], ec[0]) or np.nanmax(E) > min(eb[-1], ec[-1]):
        raise ValueError(
            "Energie außerhalb des gemeinsamen B/C-Henke-Datenbereichs für B4C: "
            f"{max(eb[0], ec[0]):g} ... {min(eb[-1], ec[-1]):g} eV"
        )

    f1 = 4.0 * np.interp(E, eb, f1b) + np.interp(E, ec, f1c)
    f2 = 4.0 * np.interp(E, eb, f2b) + np.interp(E, ec, f2c)

    molecular_weight = 4.0 * ELEMENT_DATA["B"]["atomic_weight_g_mol"] + ELEMENT_DATA["C"]["atomic_weight_g_mol"]
    number_density_cm3 = float(p.b4c_density_g_cm3) / molecular_weight * AVOGADRO
    wavelength_cm = wavelength_mm(E) * 0.1
    prefactor = (
        CLASSICAL_ELECTRON_RADIUS_CM
        * wavelength_cm**2
        * number_density_cm3
        / (2.0 * np.pi)
    )
    delta = prefactor * f1
    beta_n = prefactor * f2
    return 1.0 - delta + 1j * beta_n


def _material_n(element, energy_eV, p, table=None, density_override=None):
    if _is_b4c(element):
        return _b4c_refractive_index(energy_eV, p, table=table)
    if table is None:
        table = load_henke_table(element, p)
    return henke_refractive_index(
        element, energy_eV, p,
        density_g_cm3=density_override,
        table=table,
    )


def _mirror_simple_layers(p):
    """Return active simple mirror layers in parameter order top -> bottom.

    User-facing numbering is intentionally:
        material3 = top/vacuum side
        material2 = middle
        material1 = bottom/substrate side

    Unused slots are represented by material ``None`` (or ``"none"``) and
    must have zero thickness. Active layers may be non-contiguous in the
    numbering; the remaining active layers are still ordered physically from
    top (3) to bottom (1).
    """
    raw = [
        (3, p.mirror_simple_material3, p.mirror_simple_thickness3_nm),
        (2, p.mirror_simple_material2, p.mirror_simple_thickness2_nm),
        (1, p.mirror_simple_material1, p.mirror_simple_thickness1_nm),
    ]
    layers = []
    for idx, material, thickness in raw:
        is_none = material is None or str(material).strip().lower() in ("none", "")
        thickness = float(thickness)
        if is_none:
            if thickness != 0.0:
                raise ValueError(
                    f"mirror_simple_thickness{idx}_nm must be 0 when material{idx} is None."
                )
            continue
        if thickness <= 0.0:
            raise ValueError(
                f"mirror_simple_thickness{idx}_nm must be > 0 for an active layer."
            )
        layers.append((str(material), thickness))
    if not layers:
        raise ValueError("Simple mirror model requires at least one active material layer.")
    return layers


def _required_mirror_elements(p):
    if p.normalized_mirror_model == "simple":
        return [material for material, _ in _mirror_simple_layers(p)] + [p.mirror_substrate]
    return [p.mirror_ml_material1, p.mirror_ml_material2, p.mirror_substrate]


def _required_grating_elements(p):
    if p.normalized_grating_model == "multilayer":
        return [p.grating_ml_material1, p.grating_ml_material2, p.grating_substrate]
    return ([p.grating_coating, p.grating_substrate] if p.grating_simple_finite
            else [p.grating_coating])


def _load_required_tables(elements, p):
    unique = []
    for element in elements:
        key = str(element).strip()
        if key.upper() == "B4C":
            key = "B4C"
        else:
            key = key.capitalize()
        if key not in unique:
            unique.append(key)

    tables = {}
    for element in unique:
        if element == "B4C":
            # B4C is a compound: use the user's elemental B and C files.
            tables[element] = {
                "B": load_henke_table("B", p),
                "C": load_henke_table("C", p),
            }
        else:
            tables[element] = load_henke_table(element, p)
    return tables


def mirror_reflectivity_array(geom_data, p: SX700Parameters, mirror_tables=None):
    """Vectorized mirror reflectivity for simple layer or multilayer."""
    reflectivity = (parratt_reflectivity_s if normalized_polarization(p.polarization) == "s"
                    else parratt_reflectivity_p)

    tables = mirror_tables or {}
    E = np.asarray(geom_data["E"], dtype=float)
    theta = np.asarray(geom_data["theta"], dtype=float)
    optical = np.asarray(geom_data["optical"], dtype=bool)

    if p.normalized_mirror_model == "simple":
        simple_layers = _mirror_simple_layers(p)
        layer_indices = []
        layer_thicknesses = []
        for material, thickness in simple_layers:
            layer_indices.append(
                _material_n(
                    material, E, p,
                    table=tables.get(material),
                    density_override=p.mirror_density_g_cm3,
                )
            )
            layer_thicknesses.append(thickness)
        ns = _material_n(
            p.mirror_substrate, E, p,
            table=tables.get(p.mirror_substrate),
        )
        R = reflectivity(
            HC_EV_NM / E, theta,
            layer_indices, layer_thicknesses, ns,
            roughness_nm=p.mirror_rms_roughness_nm,
        )
    else:
        n1 = _material_n(
            p.mirror_ml_material1, E, p,
            table=tables.get(p.mirror_ml_material1),
        )
        n2 = _material_n(
            p.mirror_ml_material2, E, p,
            table=tables.get(p.mirror_ml_material2),
        )
        ns = _material_n(
            p.mirror_substrate, E, p,
            table=tables.get(p.mirror_substrate),
        )
        layers = []
        thicknesses = []
        for _ in range(max(1, int(p.mirror_ml_periods))):
            layers.extend([n1, n2])
            thicknesses.extend([
                p.mirror_ml_thickness1_nm,
                p.mirror_ml_thickness2_nm,
            ])
        R = reflectivity(
            HC_EV_NM / E, theta, layers, thicknesses, ns,
            roughness_nm=p.mirror_rms_roughness_nm,
        )

    return np.where(optical, R, 0.0)


def _select_henke_support_nodes(table, e_min, e_max, max_nodes):
    """Henke-Stützstellen inkl. bevorzugter Absorptionskanten."""
    e, f1, f2 = table
    mask = (e >= e_min) & (e <= e_max)
    idx = np.where(mask)[0]
    if len(idx) <= max_nodes:
        return e[idx]

    # Große Sprünge in f1/f2 markieren Kanten; beide Seiten behalten.
    ee = e[idx]
    a1 = f1[idx]
    a2 = f2[idx]
    scale1 = np.maximum(1.0, np.maximum(np.abs(a1[:-1]), np.abs(a1[1:])))
    scale2 = np.maximum(1.0, np.maximum(np.abs(a2[:-1]), np.abs(a2[1:])))
    jump = np.maximum(
        np.abs(np.diff(a1)) / scale1,
        np.abs(np.diff(a2)) / scale2,
    )
    edge_local = np.where(jump > 0.03)[0]
    keep_local = set()
    for j in edge_local:
        keep_local.update([max(j - 1, 0), j, j + 1, min(j + 2, len(idx) - 1)])

    # Rest mit gleichmäßig verteilten Originalpunkten auffüllen.
    remaining = max(0, max_nodes - len(keep_local))
    if remaining:
        uniform = np.linspace(0, len(idx) - 1, remaining, dtype=int)
        keep_local.update(map(int, uniform))

    keep_local = sorted(keep_local)
    if len(keep_local) > max_nodes:
        # Kanten bleiben bevorzugt; falls sehr viele, gleichmäßig reduzieren.
        pick = np.linspace(0, len(keep_local) - 1, max_nodes, dtype=int)
        keep_local = [keep_local[i] for i in pick]

    return ee[np.asarray(keep_local, dtype=int)]


def _interpolate_rect_grid(x_nodes, y_nodes, z_nodes, x_new, y_new):
    """Bilineare Interpolation eines rechteckigen Gitters ohne SciPy."""
    x_nodes = np.asarray(x_nodes, float)
    y_nodes = np.asarray(y_nodes, float)
    z_nodes = np.asarray(z_nodes, float)
    x_new = np.asarray(x_new, float)
    y_new = np.asarray(y_new, float)

    tmp = np.vstack([
        np.interp(x_new, x_nodes, row)
        for row in z_nodes
    ])
    out = np.empty((len(y_new), len(x_new)), dtype=float)
    for ix in range(len(x_new)):
        out[:, ix] = np.interp(y_new, y_nodes, tmp[:, ix])
    return out


def _rcwa_cache_file(p: SX700Parameters, e_nodes, c_nodes):
    cache_dir = _default_cache_root() / "sx700_rcwa_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = (
        ("sx700-v16.2-finite-simple-ml-corrected-v16.1" if normalized_polarization(p.polarization) == "s"
         else "pgm-workbench-0.168-tm-li-inverse-v1"),
        p.grating_simple_finite if p.normalized_grating_model == "simple" else None,
        globals().get("_MATERIAL_DATA_SIGNATURE", ""),
        p.grating_density_g_cm3,
        p.b4c_density_g_cm3,
        p.normalized_grating_model,
        p.normalized_grating_profile,
        p.grating_coating,
        p.grating_layer1_thickness_nm,
        p.grating_substrate,
        p.grating_ml_material1,
        p.grating_ml_material2,
        p.grating_ml_thickness1_nm,
        p.grating_ml_thickness2_nm,
        p.grating_ml_periods,
        p.groove_density_l_mm,
        p.diffraction_order,
        p.grating_groove_depth_nm,
        p.grating_valley_fraction,
        p.grating_blaze_angle_deg,
        p.grating_antiblaze_angle_deg,
        p.grating_blaze_direction,
        p.rcwa_blaze_slices,
        p.rcwa_conformal_x_samples,
        p.rcwa_conformal_z_slices,
        p.grating_rms_roughness_nm,
        p.polarization,
        p.rcwa_harmonics,
        tuple(np.round(e_nodes, 8)),
        tuple(np.round(c_nodes, 8)),
    )
    digest = hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"rcwa_{digest}.npz"






def _adaptive_refinement_scores(z,e_nodes,c_nodes):
    """Score E and c intervals by the largest normalized local map change."""
    z=np.asarray(z,float)
    scale=max(1e-12,float(np.nanpercentile(np.abs(np.where(np.isfinite(z),z,np.nan)),90)))
    se=np.nanmax(np.abs(np.diff(z,axis=1))/scale,axis=0) if z.shape[1]>1 else np.array([])
    sc=np.nanmax(np.abs(np.diff(z,axis=0))/scale,axis=1) if z.shape[0]>1 else np.array([])
    return np.nan_to_num(se,nan=0.0),np.nan_to_num(sc,nan=0.0)


def _add_high_score_midpoints(nodes,scores,max_nodes,refine_fraction):
    nodes=np.asarray(nodes,float)
    if len(nodes)>=max_nodes or len(nodes)<2:
        return nodes
    nadd=min(max_nodes-len(nodes),max(1,int(np.ceil((max_nodes-len(nodes))*float(refine_fraction)))))
    order=np.argsort(np.asarray(scores,float))[::-1]
    mids=[]
    for i in order:
        if len(mids)>=nadd: break
        mids.append(0.5*(nodes[i]+nodes[i+1]))
    return np.unique(np.concatenate([nodes,np.asarray(mids)])) if mids else nodes


def _seed_adaptive_nodes(p,e_target,c_target,henke_nodes):
    ne=min(max(8,int(p.rcwa_adaptive_initial_energy_nodes)),e_target)
    nc=min(max(8,int(p.rcwa_adaptive_initial_c_nodes)),c_target)
    e=np.linspace(p.energy_min_eV,p.energy_max_eV,ne)
    if len(henke_nodes):
        hn=np.asarray(henke_nodes,float)
        k=np.linspace(0,len(hn)-1,min(len(hn),max(4,ne//3)),dtype=int)
        e=np.unique(np.concatenate([e,hn[k]]))
    c=np.linspace(p.c_min,p.c_max,nc)
    if len(e)>e_target: e=np.linspace(e.min(),e.max(),e_target)
    if len(c)>c_target: c=np.linspace(c.min(),c.max(),c_target)
    return e,c


def rcwa_convergence_report(p: SX700Parameters, grating_tables,
                            e_nodes=None, c_nodes=None, eta_nodes=None):
    """Local spot checks, not an optimum search or a whole-map convergence proof.

    For ML, test three sampled efficiency-ridge points from the already
    computed map. Vary Fourier width, ML x samples and ML z slices separately.
    Simple mode retains its prior harmonic / blaze-slice checks.
    """
    if not p.rcwa_convergence_check:
        return None
    e_samples = np.array([p.energy_min_eV, np.sqrt(p.energy_min_eV*p.energy_max_eV),
                           p.energy_max_eV], dtype=float)
    c_samples = np.full_like(e_samples, 0.5*(p.c_min+p.c_max))
    ml = p.normalized_grating_model == "multilayer"
    if ml and e_nodes is not None and c_nodes is not None and eta_nodes is not None:
        positions = np.unique(np.linspace(0, len(e_nodes)-1, 3, dtype=int))
        e_samples = np.asarray(e_nodes)[positions]
        c_samples = np.array([c_nodes[np.nanargmax(eta_nodes[:, j])] for j in positions])
    result = {"sample_points": []}
    variations = [("harmonics", {"harmonics":p.rcwa_harmonics+2})]
    if ml:
        variations.extend([("ml_x_samples", {"conformal_x_samples":2*p.rcwa_conformal_x_samples}),
                           ("ml_z_slices", {"conformal_z_slices":2*p.rcwa_conformal_z_slices})])
    elif p.normalized_grating_profile == "blazed":
        variations.append(("blaze_slices", {"blaze_slices":2*p.rcwa_blaze_slices}))
    differences = {name: [] for name, _ in variations}
    for E, c in zip(e_samples, c_samples):
        _check_calculation_cancelled()
        base = grating_efficiency_single(E,c,p,grating_tables=grating_tables)
        point = {"energy_eV":float(E),"c":float(c),"base_efficiency":base}
        for name, options in variations:
            _check_calculation_cancelled()
            refined = grating_efficiency_single(E,c,p,grating_tables=grating_tables,**options)
            difference = abs(refined-base)
            differences[name].append(difference)
            point[name+"_efficiency"] = refined
        result["sample_points"].append(point)
    for name, errors in differences.items():
        maximum = max(errors, default=0.0)
        result[name+"_max_diff"] = maximum
        print(f"RCWA convergence {name}: max difference {100*maximum:.5f} percentage points "
              f"({len(errors)} local checks)", flush=True)
        if maximum > 0.01:
            warnings.warn(f"RCWA {name} convergence > 1 percentage point. Increase the corresponding resolution.", RuntimeWarning)
    result["local_checks_passed"] = all(max(d,default=0.0)<=0.01 for d in differences.values())
    return result





def _fmt_duration_static(seconds):
    sec = max(0.0, float(seconds))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    ss = int(sec % 60)
    return f"{h}h {m:02d}m {ss:02d}s" if h else f"{m}m {ss:02d}s"









# ---------------------------------------------------------------------
# Execution control. Scalar and batched ML use the same layer builder.
# ---------------------------------------------------------------------
import multiprocessing as mp
import signal

_CALC_CANCEL_FILE = None
_RCWA_POOL_PARAMETERS = None
_RCWA_POOL_TABLES = None


def _check_calculation_cancelled():
    if _CALC_CANCEL_FILE is not None and Path(_CALC_CANCEL_FILE).exists():
        raise CalculationCancelled("Calculation cancelled by the user.")


def available_cpu_count():
    """Logical CPUs usable by this process, including affinity / Linux quota."""
    counts = [max(1, os.cpu_count() or 1)]
    if hasattr(os, "process_cpu_count"):
        counts.append(max(1, os.process_cpu_count() or 1))
    if hasattr(os, "sched_getaffinity"):
        try:
            counts.append(max(1, len(os.sched_getaffinity(0))))
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        try:
            quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
            if quota != "max":
                counts.append(max(1, int(np.ceil(int(quota) / int(period)))))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return min(counts)


def _available_memory_bytes():
    """Best-effort RAM estimate; no optional package is required."""
    result = None
    if sys.platform == "win32":
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total_phys", "avail_phys", "total_page", "avail_page",
                     "total_virtual", "avail_virtual", "extended")]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                result = int(status.avail_phys)
        except (AttributeError, OSError):
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    result = int(line.split()[1]) * 1024
                    break
            limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            if limit != "max":
                used = int(Path("/sys/fs/cgroup/memory.current").read_text())
                remaining = max(0, int(limit) - used)
                result = remaining if result is None else min(result, remaining)
        except (OSError, ValueError):
            pass
    else:
        try:
            result = int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            pass
    return result


def resolve_rcwa_processes(p, energy_jobs=None):
    """Resolve Auto (0) or a manual process count, without changing optics."""
    requested = int(getattr(p, "rcwa_processes", 0))
    auto_limit = int(getattr(p, "rcwa_auto_max_processes", 8))
    if requested < 0 or auto_limit < 1:
        raise ValueError("RCWA processes must be Auto/0 or >= 1; Auto limit must be >= 1.")
    cpus = available_cpu_count()
    modes = 2 * int(p.rcwa_harmonics) + 1
    columns = max(10, int(p.rcwa_c_nodes))
    slices = max(int(p.rcwa_conformal_z_slices), int(p.rcwa_blaze_slices))
    # Conservative working-memory estimate, not a strict allocator bound.
    per_process = max(256 * 1024**2,
                      128 * 1024**2 + 16 * modes**2 * (80 * columns + slices))
    memory = _available_memory_bytes()
    memory_limit = None if memory is None else max(1, int(0.5 * memory // per_process))
    if requested == 0:
        workers = min(max(1, cpus - 1), auto_limit)
        if memory_limit is not None:
            workers = min(workers, memory_limit)
    else:
        workers = requested
    # The process pool should never contain more workers than energy jobs.
    if energy_jobs is not None:
        workers = min(workers, max(1, int(energy_jobs)))
    if sys.platform == "win32":
        workers = min(workers, 61)
    return {"mode": "Auto" if requested == 0 else "Manual",
            "requested_processes": requested, "processes": max(1, workers),
            "available_logical_cpus": cpus, "system_logical_cpus": os.cpu_count() or 1,
            "auto_max_processes": auto_limit, "memory_limit_processes": memory_limit,
            "estimated_bytes_per_process": per_process,
            "blas_threads_per_process": 1, "start_method": "spawn",
            "pool_started": False, "worker_pids": []}


def _rcwa_energy_row(energy_eV, c_values, p, grating_tables):
    """Energy-row calculation, shared by serial and parallel paths."""
    if normalized_polarization(p.polarization) == "p":
        return _grating_tm_efficiency_c_array(energy_eV,c_values,p,grating_tables=grating_tables)
    E = float(energy_eV)
    c_values = np.asarray(c_values, dtype=float)
    alpha, beta = solve_alpha_beta(np.full_like(c_values, E), c_values, p)
    finite = np.isfinite(alpha) & np.isfinite(beta)
    row = np.zeros_like(c_values)
    if not np.any(finite):
        return row
    if p.normalized_grating_model == "multilayer" and p.normalized_grating_profile == "blazed":
        n1 = _material_n(p.grating_ml_material1, E, p, table=grating_tables.get(p.grating_ml_material1))
        n2 = _material_n(p.grating_ml_material2, E, p, table=grating_tables.get(p.grating_ml_material2))
        ns = _material_n(p.grating_substrate, E, p, table=grating_tables.get(p.grating_substrate))
        layers, thicknesses = _conformal_blaze_epsilon_layers(
            p.grating_period_nm, p.grating_blaze_angle_deg, p.grating_antiblaze_angle_deg,
            n1, n2, ns, p.grating_ml_thickness1_nm, p.grating_ml_thickness2_nm,
            p.grating_ml_periods, p.rcwa_harmonics,
            x_samples=p.rcwa_conformal_x_samples, z_slices=p.rcwa_conformal_z_slices,
            blaze_direction=p.grating_blaze_direction)
        row[finite] = rcwa_multilayer_te_efficiency_batched(
            HC_EV_NM / E, p.grating_period_nm, layers, thicknesses, ns,
            alpha[finite], diffraction_order=p.diffraction_order, harmonics=p.rcwa_harmonics)
        row[finite] *= grating_roughness_factor(E, alpha[finite], beta[finite], p.grating_rms_roughness_nm)
    else:
        for ic in np.flatnonzero(finite):
            _check_calculation_cancelled()
            row[ic] = grating_efficiency_single(E, float(c_values[ic]), p, grating_tables=grating_tables)
    return np.where(finite, row, 0.0)


def _rcwa_pool_initializer(parameter_values, tables, cancel_file):
    global _RCWA_POOL_PARAMETERS, _RCWA_POOL_TABLES, _CALC_CANCEL_FILE
    _RCWA_POOL_PARAMETERS = SX700Parameters(**parameter_values)
    _RCWA_POOL_TABLES = tables
    _CALC_CANCEL_FILE = cancel_file
    # NumPy is imported with single-threaded BLAS environment variables.
    # threadpoolctl, when available, also covers a preloaded native runtime.
    try:
        from threadpoolctl import threadpool_limits
        globals()["_RCWA_THREAD_LIMIT"] = threadpool_limits(limits=1)
    except ImportError:
        pass
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _rcwa_pool_task(task):
    index, energy, c_values = task
    _check_calculation_cancelled()
    row = _rcwa_energy_row(energy, c_values, _RCWA_POOL_PARAMETERS, _RCWA_POOL_TABLES)
    _check_calculation_cancelled()
    return index, row, os.getpid()


class _RCWARowRunner:
    """Lazy spawn pool, reused across adaptive stages and never needed for cache hits."""
    def __init__(self, p, tables, energy_jobs):
        self.p, self.tables = p, tables
        self.info = resolve_rcwa_processes(p, energy_jobs)
        self.pool = None
        self.pids = set()
        self.previous_environment = None

    def rows(self, energies, c_values):
        _check_calculation_cancelled()
        if self.info["processes"] == 1:
            for i, energy in enumerate(energies):
                _check_calculation_cancelled()
                yield i, _rcwa_energy_row(energy, c_values, self.p, self.tables)
            return
        if self.pool is None:
            # Only set this on the numerical-driver process, not in the GUI.
            environment_keys = ("SX700_POOL_WORKER", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "BLIS_NUM_THREADS")
            self.previous_environment = {key: os.environ.get(key) for key in environment_keys}
            for key in environment_keys:
                os.environ[key] = "1"
            context = mp.get_context("spawn")
            self.pool = context.Pool(
                processes=self.info["processes"], initializer=_rcwa_pool_initializer,
                initargs=(dict(self.p.__dict__), self.tables, _CALC_CANCEL_FILE))
            self.info["pool_started"] = True
            print(f"RCWA pool started: {self.info['processes']} processes | spawn | 1 BLAS thread/process", flush=True)
        tasks = ((i, float(energy), c_values) for i, energy in enumerate(energies))
        iterator = self.pool.imap_unordered(_rcwa_pool_task, tasks, chunksize=1)
        received = 0
        while received < len(energies):
            _check_calculation_cancelled()
            try:
                index, row, pid = iterator.next(timeout=0.2)
            except mp.TimeoutError:
                continue
            self.pids.add(int(pid))
            self.info["worker_pids"] = sorted(self.pids)
            received += 1
            yield index, row

    def close(self, failed=False):
        try:
            if self.pool is not None:
                if failed:
                    self.pool.terminate()
                else:
                    self.pool.close()
                self.pool.join()
                self.pool = None
        finally:
            if self.previous_environment is not None:
                for key, previous in self.previous_environment.items():
                    if previous is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = previous
                self.previous_environment = None


def _terminate_calculation_tree(process):
    """Force-stop only the dedicated numerical driver and its process tree."""
    if process is None or process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                       check=False, timeout=15)
    else:
        try:
            # Driver is always launched with start_new_session=True.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def calculate_optical_efficiency(p: SX700Parameters, energies, c_values, geom_data, *,
                                 mirror_tables=None, grating_tables=None):
    """Adaptive mesh with parallel energy rows and explicit s/p solver selection."""
    _check_calculation_cancelled()
    if mirror_tables is None:
        mirror_tables = _load_required_tables(_required_mirror_elements(p), p)
    if grating_tables is None:
        grating_tables = _load_required_tables(_required_grating_elements(p), p)
    R_mirror = mirror_reflectivity_array(geom_data, p, mirror_tables=mirror_tables)
    representative = (p.grating_ml_material1 if p.normalized_grating_model == "multilayer"
                      else p.grating_coating)
    grating_table_for_nodes = (_load_compound_table_b4c(p) if _is_b4c(representative)
                               else grating_tables[representative])
    e_target = max(10, int(p.rcwa_energy_nodes))
    c_target = max(10, int(p.rcwa_c_nodes))
    henke_nodes = (_select_henke_support_nodes(
        grating_table_for_nodes, p.energy_min_eV, p.energy_max_eV,
        max(10, min(int(p.rcwa_max_henke_nodes), e_target)))
        if p.rcwa_include_henke_nodes else np.array([], dtype=float))
    if p.rcwa_adaptive_sampling:
        e_nodes, c_nodes = _seed_adaptive_nodes(p, e_target, c_target, henke_nodes)
    else:
        e_nodes = np.linspace(p.energy_min_eV, p.energy_max_eV, e_target)
        c_nodes = np.linspace(p.c_min, p.c_max, c_target)
        if henke_nodes.size:
            e_nodes = np.unique(np.concatenate([e_nodes, henke_nodes]))

    runner = _RCWARowRunner(p, grating_tables, len(e_nodes))
    execution = runner.info
    print(f"RCWA execution: {execution['mode']} -> {execution['processes']} process(es) | "
          f"{execution['available_logical_cpus']} usable logical CPUs | "
          f"Auto limit {execution['auto_max_processes']}", flush=True)
    _emit("execution", **execution)
    wall_start = time.perf_counter()
    completed_points = 0
    cached_points = 0
    computed_seconds = 0.0
    stage_times = []
    seed_points = len(e_nodes) * len(c_nodes)

    # Predict the counts, not the locations, of future adaptive nodes.
    # Every selected interval contributes one distinct midpoint.
    planned_shapes = [(len(e_nodes), len(c_nodes))]
    if p.rcwa_adaptive_sampling:
        ne, nc = planned_shapes[0]
        for _ in range(max(0, int(p.rcwa_adaptive_iterations))):
            if ne >= e_target and nc >= c_target:
                break
            def next_size(n, target):
                if n >= target or n < 2:
                    return n
                return n + min(n - 1, target - n,
                               max(1, int(np.ceil((target - n) * p.rcwa_adaptive_refine_fraction))))
            ne, nc = next_size(ne, e_target), next_size(nc, c_target)
            planned_shapes.append((ne, nc))
    planned_points = sum(ne * nc for ne, nc in planned_shapes)

    def compute_nodes(e_grid, c_grid, stage_label):
        nonlocal completed_points, cached_points, computed_seconds
        _check_calculation_cancelled()
        cache_file = _rcwa_cache_file(p, e_grid, c_grid)
        points = len(e_grid) * len(c_grid)
        if p.rcwa_use_cache and cache_file.exists():
            try:
                with np.load(cache_file, allow_pickle=False) as cached:
                    values = cached["eta_nodes"].copy()
                    valid = (np.array_equal(cached["e_nodes"], e_grid)
                             and np.array_equal(cached["c_nodes"], c_grid)
                             and values.shape == (len(c_grid), len(e_grid))
                             and np.isfinite(values).all())
                if valid:
                    cached_points += points
                    stage_times.append({"name": stage_label, "seconds": 0.0,
                                        "points": points, "cached": True})
                    print(f"RCWA cache used: {cache_file.name}", flush=True)
                    return values
            except (OSError, ValueError, KeyError):
                pass
        values = np.zeros((len(c_grid), len(e_grid)))
        done = 0
        next_percent = 10
        started = time.perf_counter()
        if p.rcwa_progress:
            print(f"{stage_label}: {len(e_grid)} energies x {len(c_grid)} c = {points} points, "
                  f"{2*p.rcwa_harmonics+1} harmonics | {execution['processes']} process(es)", flush=True)
        for index, row in runner.rows(e_grid, c_grid):
            values[:, index] = row
            done += len(c_grid)
            elapsed = time.perf_counter() - started
            if p.rcwa_progress:
                while next_percent <= 100 and 100 * done / points >= next_percent:
                    remaining = elapsed * (points - done) / max(1, done)
                    measured_rate = (computed_seconds + elapsed) / max(1, completed_points + done)
                    remaining_points = max(0, planned_points - cached_points - completed_points - done)
                    total_est = time.perf_counter() - wall_start + remaining_points * measured_rate
                    print(f"  RCWA {next_percent:3d}% | elapsed {_fmt_duration_static(elapsed)} | "
                          f"remaining {_fmt_duration_static(remaining)} | global ETA ~{_fmt_duration_static(total_est)}",
                          flush=True)
                    next_percent += 10
        elapsed = time.perf_counter() - started
        completed_points += points
        computed_seconds += elapsed
        stage_times.append({"name": stage_label, "seconds": elapsed,
                            "points": points, "cached": False})
        _check_calculation_cancelled()
        if p.rcwa_use_cache:
            _atomic_npz(cache_file, e_nodes=e_grid, c_nodes=c_grid, eta_nodes=values)
            print(f"RCWA cache saved: {cache_file.name}", flush=True)
        return values

    failed = True
    try:
        eta_nodes = compute_nodes(e_nodes, c_nodes, "RCWA adaptive seed")
        if p.rcwa_progress:
            elapsed = time.perf_counter() - wall_start
            remainder = max(0, planned_points - completed_points - cached_points)
            eta = (f"remaining ~{_fmt_duration_static(remainder * computed_seconds / completed_points)}"
                   if completed_points else "remaining unknown (initial grid cached)")
            print(f"Initial RCWA grid complete | {seed_points} points | elapsed {_fmt_duration_static(elapsed)} | {eta}", flush=True)
        if p.rcwa_adaptive_sampling:
            iterations = max(0, int(p.rcwa_adaptive_iterations))
            for iteration in range(iterations):
                _check_calculation_cancelled()
                if len(e_nodes) >= e_target and len(c_nodes) >= c_target:
                    break
                se, sc = _adaptive_refinement_scores(eta_nodes, e_nodes, c_nodes)
                new_e = _add_high_score_midpoints(e_nodes, se, e_target, p.rcwa_adaptive_refine_fraction)
                new_c = _add_high_score_midpoints(c_nodes, sc, c_target, p.rcwa_adaptive_refine_fraction)
                if len(new_e) == len(e_nodes) and len(new_c) == len(c_nodes):
                    break
                e_nodes, c_nodes = new_e, new_c
                print(f"Adaptive RCWA refinement {iteration+1}/{iterations}: "
                      f"{len(e_nodes)} energies x {len(c_nodes)} c = {len(e_nodes)*len(c_nodes)} points", flush=True)
                eta_nodes = compute_nodes(e_nodes, c_nodes, f"RCWA refine {iteration+1}")
        failed = False
    finally:
        runner.close(failed=failed)

    _check_calculation_cancelled()
    eta_grating = _interpolate_rect_grid(e_nodes, c_nodes, eta_nodes, energies, c_values)
    eta_grating = np.where(geom_data["optical"], eta_grating, 0.0)
    optical_efficiency = np.clip(R_mirror * eta_grating, 0.0, 1.0)
    total_efficiency = np.clip(geom_data["throughput_fraction"] * optical_efficiency, 0.0, 1.0)
    elapsed = time.perf_counter() - wall_start
    result = {
        "mirror_reflectivity": R_mirror, "grating_efficiency": eta_grating,
        "optical_efficiency": optical_efficiency, "total_efficiency": total_efficiency,
        "optical_percent": 100.0 * optical_efficiency, "total_percent": 100.0 * total_efficiency,
        "rcwa_energy_nodes": e_nodes, "rcwa_c_nodes": c_nodes, "rcwa_eta_nodes": eta_nodes,
        "rcwa_execution": execution,
        "rcwa_timing": {"elapsed_seconds": elapsed, "completed_points": completed_points,
                        "cached_points": cached_points, "seed_points": seed_points,
                        "target_points": e_target*c_target, "planned_points": planned_points,
                        "estimated_total_seconds": elapsed, "stage_times": stage_times},
    }
    if p.rcwa_convergence_check:
        _check_calculation_cancelled()
        result["rcwa_convergence"] = rcwa_convergence_report(
            p, grating_tables, e_nodes, c_nodes, eta_nodes)
    return result


def optical_for_state(energy_eV, c, p: SX700Parameters, *, mirror_tables=None, grating_tables=None):
    g = geometry_for_state(energy_eV, c, p)
    if g is None:
        return None

    if mirror_tables is None:
        mirror_tables = _load_required_tables(_required_mirror_elements(p), p)
    if grating_tables is None:
        grating_tables = _load_required_tables(_required_grating_elements(p), p)

    geom_one = {
        "E": np.array([[float(energy_eV)]]),
        "theta": np.array([[np.deg2rad(g["theta_deg"])]])
            ,
        "optical": np.array([[True]]),
    }
    Rm = float(
        mirror_reflectivity_array(
            geom_one, p, mirror_tables=mirror_tables
        )[0, 0]
    )
    eta = grating_efficiency_single(
        energy_eV, c, p, grating_tables=grating_tables
    )
    opt = Rm * eta
    total = g["throughput_fraction"] * opt
    return {
        "mirror_reflectivity": Rm,
        "grating_efficiency": eta,
        "optical_efficiency": opt,
        "total_efficiency": total,
    }



def geometry_for_state(energy_eV, c, p: SX700Parameters, *, zero_order_theta=None):
    data = geometry_arrays(
        np.array([float(energy_eV)]),
        np.array([float(c)]),
        p,
        zero_order_theta=zero_order_theta,
    )

    if not data["optical"][0, 0]:
        return None

    def scalar(name):
        return float(data[name][0, 0])

    def rayvec(name):
        return data[name][:, 0, 0].astype(float)

    g = {
        "valid": bool(data["valid"][0, 0]),
        "alpha_deg": scalar("alpha_deg"),
        "beta_deg": scalar("beta_deg"),
        "beta_abs_deg": scalar("beta_abs_deg"),
        "theta_deg": scalar("theta_deg"),
        "theta_grazing_deg": scalar("theta_g_deg"),
        "mirror_s_rays_mm": rayvec("mirror_s"),
        "mirror_x_rays_mm": rayvec("mirror_x"),
        "grating_s_rays_mm": rayvec("grating_s"),
        "grating_x_rays_mm": rayvec("grating_x"),
        "grating_y_rays_mm": rayvec("grating_y"),
        "mirror_ok": bool(data["mirror_ok"][0, 0]),
        "mirror_center_ok": bool(data["mirror_center_ok"][0, 0]),
        "grating_ok": bool(data["grating_ok"][0, 0]),
        "grating_center_ok": bool(data["grating_center_ok"][0, 0]),
        "sequence_ok": bool(data["sequence_ok"][0, 0]),
        "sequence_center_ok": bool(data["sequence_center_ok"][0, 0]),
        "theta_min_ok": bool(data["theta_min_ok"][0, 0]),
        "theta_max_ok": bool(data["theta_max_ok"][0, 0]),
        "theta_ok": bool(data["theta_ok"][0, 0]),
        "beta_min_ok": bool(data["beta_min_ok"][0, 0]),
        "beta_max_ok": bool(data["beta_max_ok"][0, 0]),
        "beta_ok": bool(data["beta_ok"][0, 0]),
        "center_ok": bool(data["center_ok"][0, 0]),
        "full_beam_ok": bool(data["full_beam_ok"][0, 0]),
        "partial_beam": bool(data["partial_beam"][0, 0]),
        "beam_class": int(data["beam_class"][0, 0]),
        "transmitted_height_mm": float(data["transmitted_height_mm"][0, 0]),
        "throughput_fraction": float(data["throughput_fraction"][0, 0]),
        "throughput_percent": float(data["throughput_percent"][0, 0]),
        "throughput_percent_5": float(data["throughput_percent_5"][0, 0]),
    }

    g["beam_status"] = (
        "vollständig innerhalb"
        if g["throughput_percent"] >= 100.0 - 1e-9
        else "vollständig abgeschnitten"
        if g["throughput_percent"] <= 1e-9
        else f"{g['throughput_percent']:.1f} % geometrischer Durchlass"
    )

    g["mirror_hit_x_mm"] = g["mirror_x_rays_mm"][1]
    g["mirror_hit_y_mm"] = -p.beam_offset_mm
    g["mirror_hit_from_downstream_edge_mm"] = g["mirror_s_rays_mm"][1]

    g["mirror_footprint_mm"] = (
        np.max(g["mirror_s_rays_mm"]) - np.min(g["mirror_s_rays_mm"])
    )
    g["grating_footprint_mm"] = (
        np.max(g["grating_s_rays_mm"]) - np.min(g["grating_s_rays_mm"])
    )
    g["grating_center_error_mm"] = abs(g["grating_s_rays_mm"][1])

    return g


def calculate_working_range(p: SX700Parameters):
    energies = np.linspace(p.energy_min_eV, p.energy_max_eV, p.n_energy)
    c_values = np.linspace(p.c_min, p.c_max, p.n_c)
    data = geometry_arrays(energies, c_values, p)
    return energies, c_values, data


def _parameter_text_columns(p: SX700Parameters):
    """Return two compact English parameter blocks for the dashboard."""
    sx = [
        "SX700 PARAMETERS",
        "────────────────────",
        f"Premirror L        {p.mirror_length_mm:g} mm",
        f"Grating L          {p.grating_length_mm:g} mm",
        f"Optics distance x  {p.optic_dx_mm:g} mm",
        f"Beam offset b      {p.beam_offset_mm:g} mm",
        f"Axis offset v      {p.mirror_grating_axis_dy_mm:g} mm",
        f"Surface-axis off.  {p.c_offset_mm:g} mm",
        f"Offset a           {p.a_offset_mm:g} mm",
        "",
        f"Theta min/max      {p.theta_min_deg:g}° / {p.theta_max_deg:g}°",
        f"|Beta| min/max     {p.beta_min_deg:g}° / {p.beta_max_deg:g}°",
        "",
        f"Beam height        {p.beam_height_mm:g} mm",
        f"Groove density     {p.groove_density_l_mm:g} l/mm",
        f"Diffraction order  {p.diffraction_order:d}",
        f"Edge margin        {p.edge_margin_mm:g} mm",
        f"Critical distance  {p.crit_distance:g} mm",
        f"touch_diff         {p.touch_diff_deg:.2f}°",
        "",
        f"Energy range       {p.energy_min_eV:g}–{p.energy_max_eV:g} eV",
        f"c range         {p.c_min:g}–{p.c_max:g}",
    ]

    optics = [
        "OPTICS",
        "────────────────────",
        f"Mirror model       {p.normalized_mirror_model}",
    ]
    if p.normalized_mirror_model == "multilayer":
        optics += [
            f"Mirror ML          {p.mirror_ml_material1}/{p.mirror_ml_material2}",
            f"Mirror ML d        {p.mirror_ml_thickness1_nm:g}/{p.mirror_ml_thickness2_nm:g} nm",
            f"Mirror ML periods  {p.mirror_ml_periods:d}",
        ]
    else:
        optics += [f"Mirror simple stack"]
        for idx, (material, thickness) in enumerate(_mirror_simple_layers(p), start=1):
            optics += [f"Mirror L{idx:<12} {material} / {thickness:g} nm"]
    optics += [
        f"Mirror substrate   {p.mirror_substrate}",
        f"B4C density        {p.b4c_density_g_cm3:g} g/cm³",
        "",
        f"Grating model      {p.normalized_grating_model}",
    ]
    if p.normalized_grating_model == "multilayer":
        optics += [
            f"Grating ML         {p.grating_ml_material1}/{p.grating_ml_material2}",
            f"Grating ML d       {p.grating_ml_thickness1_nm:g}/{p.grating_ml_thickness2_nm:g} nm",
            f"Grating ML periods {p.grating_ml_periods:d}",
        ]
    else:
        optics += [
            f"Grating coating    {p.grating_coating}",
            f"Grating layer      {p.grating_layer1_thickness_nm:g} nm",
        ]
    optics += [
        f"Grating substrate  {p.grating_substrate}",
        "",
    ]
    if p.normalized_grating_profile == "laminar":
        optics += [
            "Profile            laminar",
            f"Groove depth       {p.grating_groove_depth_nm:g} nm",
            f"Valley/period      {p.grating_valley_fraction:g}",
        ]
    else:
        direction = "+ order" if p.grating_blaze_direction > 0 else "- order"
        optics += [
            "Profile            blazed",
            f"Blaze angle        {p.grating_blaze_angle_deg:g}°",
            f"Blaze depth        {p.grating_blaze_depth_nm:.2f} nm",
            f"Blaze direction    {direction}",
            f"Blaze slices       {p.rcwa_blaze_slices:d}",
        ]
    optics += [
        f"Grating roughness  {p.grating_rms_roughness_nm:g} nm RMS",
        f"Polarization       {p.polarization}",
        f"RCWA harmonics     {2*p.rcwa_harmonics+1}",
        f"RCWA adaptive      {p.rcwa_adaptive_sampling}",
    ]
    return "\n".join(sx), "\n".join(optics)


def _active_optics_title(p: SX700Parameters):
    """Short dynamic title showing the active mirror/grating coating models."""
    if p.normalized_mirror_model == "multilayer":
        mirror_desc = f"Mirror {p.mirror_ml_material1}/{p.mirror_ml_material2} ML"
    else:
        layers = _mirror_simple_layers(p)
        mirror_desc = "Mirror " + "/".join(material for material, _ in layers)

    if p.normalized_grating_model == "multilayer":
        grating_desc = f"Grating {p.grating_ml_material1}/{p.grating_ml_material2} ML"
    else:
        grating_desc = f"Grating {p.grating_coating}"

    return (
        "SX700 / PGM – Geometry and efficiency"
        f"   |   {p.groove_density_l_mm:g} l/mm"
        f"   |   {mirror_desc}"
        f"   |   {grating_desc}"
        f"   |   {p.normalized_grating_profile}/{p.normalized_grating_model} | {normalized_polarization(p.polarization)}"
    )


def _plot_angle_limits(ax, energies, c_values, data, p: SX700Parameters,
                       add_legend=False):
    """
    Zeichnet die mechanischen Winkelgrenzen in eine vorhandene Achse.
    """
    limit_handles = []

    def plot_angle_limit(field, level, label, linestyle):
        z = np.asarray(data[field], dtype=float)
        finite = np.isfinite(z)
        if not np.any(finite):
            return

        zmin = np.nanmin(z[finite])
        zmax = np.nanmax(z[finite])
        if level < zmin or level > zmax:
            return

        cs = ax.contour(
            energies,
            c_values,
            z,
            levels=[level],
            colors="red",
            linewidths=1.4,
            linestyles=linestyle,
            zorder=8,
        )

        if not cs.allsegs or not cs.allsegs[0]:
            return
        if not any(len(seg) >= 2 for seg in cs.allsegs[0]):
            return

        ax.clabel(
            cs,
            fmt={level: label},
            inline=True,
            fontsize=7,
        )

        limit_handles.append(
            Line2D(
                [0], [0],
                color="red",
                linewidth=1.4,
                linestyle=linestyle,
                label=label,
            )
        )

    plot_angle_limit(
        "theta_deg",
        p.theta_min_deg,
        rf"$\Theta_{{min}}={p.theta_min_deg:g}^\circ$",
        "--",
    )
    plot_angle_limit(
        "theta_deg",
        p.theta_max_deg,
        rf"$\Theta_{{max}}={p.theta_max_deg:g}^\circ$",
        "-",
    )
    plot_angle_limit(
        "beta_abs_deg",
        p.beta_min_deg,
        rf"$|\beta|_{{min}}={p.beta_min_deg:g}^\circ$",
        ":",
    )
    plot_angle_limit(
        "beta_abs_deg",
        p.beta_max_deg,
        rf"$|\beta|_{{max}}={p.beta_max_deg:g}^\circ$",
        "-.",
    )

    if add_legend and limit_handles:
        ax.legend(
            handles=limit_handles,
            title="Mechanical angle limits",
            loc="lower left",
            fontsize=7,
            title_fontsize=7,
            framealpha=0.90,
        )

    return limit_handles



def _plot_critical_distance(ax, energies, c_values, data,
                            p: SX700Parameters):
    """
    Plot the mirror-grating clearance limit and hatch the critical area.

    Critical:
        d_mirror-grating < p.crit_distance
    """
    distance = np.asarray(
        data["mirror_grating_distance_mm"],
        dtype=float,
    )
    finite = np.isfinite(distance)

    if not np.any(finite):
        return None

    critical = (
        np.asarray(data["optical"], dtype=bool)
        & finite
        & (distance < float(p.crit_distance))
    )

    # Hatched critical region. The underlying efficiency/geometry colors
    # remain visible because the face color is transparent.
    if np.any(critical):
        hatch = ax.contourf(
            energies,
            c_values,
            critical.astype(float),
            levels=[0.5, 1.5],
            colors="none",
            hatches=["////"],
            antialiased=True,
            zorder=5,
        )

    dmin = float(np.nanmin(distance[finite]))
    dmax = float(np.nanmax(distance[finite]))
    level = float(p.crit_distance)

    if dmin <= level <= dmax:
        ax.contour(
            energies,
            c_values,
            distance,
            levels=[level],
            colors="black",
            linewidths=1.7,
            linestyles="--",
            zorder=8,
        )

    if not critical.any():
        return None
    # Find space inside the hatched contour on the logarithmic c axis.
    from scipy.ndimage import distance_transform_edt

    e = np.linspace(energies[0],energies[-1],160)
    c = np.geomspace(c_values[0],c_values[-1],160)
    xy = np.column_stack([grid.ravel() for grid in np.meshgrid(e,c)])
    inside = np.logical_or.reduce([path.contains_points(xy) for path in hatch.get_paths()]).reshape(len(c),len(e))
    depth = distance_transform_edt(np.pad(inside,1),sampling=(1.,.55))[1:-1,1:-1]
    i,j = np.unravel_index(depth.argmax(),depth.shape)
    if depth[i,j]>=4.5:
        ax.text(e[j],c[i],"Collision", ha="center",va="center",fontsize=8,zorder=12,
                bbox=dict(boxstyle="round,pad=.25",facecolor="white",edgecolor="0.6",alpha=.92))
        return None
    return Line2D(
        [0], [0],
        color="black",
        linewidth=1.7,
        linestyle="--",
        label="Collision",
    )



def _actual_percent_max(percent_data):
    """
    Oberes Farbskalenlimit = tatsächlich höchster Effizienzwert.
    """
    values = np.asarray(percent_data, dtype=float)
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return 1e-6

    vmax = float(np.nanmax(np.clip(finite, 0.0, 100.0)))
    return max(vmax, 1e-6)


def _configure_c_axis(ax, p: SX700Parameters):
    """
    Logarithmische c-Achse mit normaler Beschriftung 1, 2, 3, ...
    """
    if p.c_min <= 0:
        raise ValueError(
            "For a logarithmic c axis, c_min must be > 0."
        )

    ax.set_yscale("log")
    ax.set_ylim(p.c_min, p.c_max)
    _label_log_c_axis(ax,p.c_min,p.c_max)


def _label_log_c_axis(ax, lower, upper):
    first, last = math.ceil(lower), math.floor(upper)
    if 2 <= last-first+1 <= 15:
        ax.yaxis.set_major_locator(FixedLocator(np.arange(first,last+1)))
    elif last-first < 1:
        # A narrow c scan may contain no integer at all.
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f'{value:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _add_white_grid(ax):
    """
    Sichtbares Raster über der Farbkarte.
    """
    ax.set_axisbelow(False)

    ax.grid(
        True,
        which="major",
        color="white",
        linewidth=0.85,
        alpha=0.62,
        zorder=6,
    )
    ax.grid(
        True,
        which="minor",
        color="white",
        linewidth=0.45,
        alpha=0.28,
        zorder=6,
    )


def _add_angle_blackout(ax, energies, c_values, geom_data):
    """
    Schwarze Maske für mechanisch durch Winkelgrenzen gesperrte Bereiche.

    Nur Punkte mit realer optischer Lösung werden maskiert.
    """
    angle_cut_mask = (
        np.asarray(geom_data["optical"], dtype=bool)
        & ~(
            np.asarray(geom_data["theta_ok"], dtype=bool)
            & np.asarray(geom_data["beta_ok"], dtype=bool)
        )
    )

    if np.any(angle_cut_mask):
        ax.contourf(
            energies,
            c_values,
            angle_cut_mask.astype(float),
            levels=[0.5, 1.5],
            colors=["black"],
            antialiased=False,
            zorder=4,
        )



def _plot_map_on_axis(
    fig,
    ax,
    energies,
    c_values,
    percent_data,
    geom_data,
    p: SX700Parameters,
    title,
    cbar_label,
    *,
    discrete_geometry=False,
    blackout_angle_cut=False,
    show_angle_limits=True,
    show_angle_legend=False,
    show_critical_distance=False,
    cmap=None,
):
    """
    Gemeinsame Kartenroutine fuer das Dashboard.

    All maps:
        turbo colormap + PowerNorm(gamma=0.5)

    Geometry:
        scale 0...100 %

    Efficiencies:
        scale 0...actual calculated maximum
    """
    values = np.asarray(percent_data, dtype=float)

    # Unified colour mapping for ALL maps:
    # turbo + PowerNorm(gamma=0.5)
    #
    # This expands colour contrast in the low/mid-value range without
    # changing or smoothing the underlying calculated data.
    gamma = 0.5
    if cmap is None:
        cmap = plt.get_cmap("turbo")

    if discrete_geometry:
        # Geometry remains physically scaled from 0 to 100 %.
        scale_max = 100.0
        clipped = np.clip(values, 0.0, scale_max)

        norm = PowerNorm(
            gamma=gamma,
            vmin=0.0,
            vmax=scale_max,
        )

        mesh = ax.pcolormesh(
            energies,
            c_values,
            clipped,
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=1,
        )

        cbar = fig.colorbar(
            mesh,
            ax=ax,
            pad=0.015,
            fraction=0.046,
            ticks=np.arange(0.0, 100.1, 20.0),
        )

    else:
        # Efficiency maps retain the actual calculated maximum.
        scale_max = _actual_percent_max(values)
        clipped = np.clip(values, 0.0, scale_max)

        norm = PowerNorm(
            gamma=gamma,
            vmin=0.0,
            vmax=scale_max,
        )

        mesh = ax.pcolormesh(
            energies,
            c_values,
            clipped,
            shading="auto",
            cmap=cmap,
            norm=norm,
            zorder=1,
        )

        # Compact automatically readable colorbar ticks.
        if scale_max <= 10:
            tick_step = 2.0
        elif scale_max <= 25:
            tick_step = 5.0
        elif scale_max <= 50:
            tick_step = 10.0
        else:
            tick_step = 20.0

        cbar_ticks = np.arange(
            0.0,
            scale_max,
            tick_step,
        )
        cbar_ticks = np.append(
            cbar_ticks,
            scale_max,
        )
        cbar_ticks = np.unique(
            np.round(cbar_ticks, 10)
        )
        # With PowerNorm a near-maximum tick can almost overlap the maximum.
        # Remove that redundant label without changing the plotted values.
        while cbar_ticks.size > 2 and float(norm(cbar_ticks[-1])-norm(cbar_ticks[-2])) < 0.10:
            cbar_ticks = np.delete(cbar_ticks, -2)

        cbar = fig.colorbar(
            mesh,
            ax=ax,
            pad=0.015,
            fraction=0.046,
            ticks=cbar_ticks,
        )

        ax.text(
            0.985,
            0.985,
            f"max {scale_max:.1f} %",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="0.7",
                alpha=0.85,
            ),
            zorder=9,
        )

    cbar.set_label(
        cbar_label,
        fontsize=8,
    )
    cbar.ax.tick_params(
        labelsize=7,
    )

    if blackout_angle_cut:
        _add_angle_blackout(
            ax,
            energies,
            c_values,
            geom_data,
        )

    # Four vertical energy guide lines in all map plots.
    guide_energies = np.linspace(
        float(energies[0]), float(energies[-1]), 6
    )[1:-1]
    for eguide in guide_energies:
        ax.axvline(
            eguide, color="white", linestyle=":",
            linewidth=0.65, alpha=0.40, zorder=5
        )

    distance_handle = None
    if show_critical_distance:
        distance_handle = _plot_critical_distance(
            ax,
            energies,
            c_values,
            geom_data,
            p,
        )

    angle_handles = []
    if show_angle_limits:
        angle_handles = _plot_angle_limits(
            ax,
            energies,
            c_values,
            geom_data,
            p,
            add_legend=False,
        ) or []

    legend_handles = list(angle_handles) if show_angle_legend else []
    if distance_handle is not None:
        legend_handles.append(distance_handle)
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower left", fontsize=7, framealpha=0.90)


    ax.set_xlabel(
        "Photon energy E [eV]",
        fontsize=9,
    )
    ax.set_ylabel(
        r"$c=\cos\beta/\cos\alpha$",
        fontsize=9,
    )
    ax.set_title(
        title,
        fontsize=10,
    )

    _configure_c_axis(
        ax,
        p,
    )
    _add_white_grid(
        ax,
    )

    ax.tick_params(
        labelsize=8,
    )

    return mesh, cbar



def _draw_dashboard_legend_panel(ax, p: SX700Parameters):
    """Parameter panel between side view and geometry plot.

    The SX700 and OPTICS blocks are stacked vertically so their bounding
    boxes cannot overlap, even for long multilayer parameter sets.
    """
    ax.axis("off")

    sx_text, optics_text = _parameter_text_columns(p)

    ax.text(
        0.02, 0.99, sx_text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=6.45, family="monospace", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="0.65", alpha=0.96),
    )
    ax.text(
        0.02, 0.45, optics_text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=6.45, family="monospace", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="0.65", alpha=0.96),
    )


def _draw_side_view_on_axis(ax, energy_eV, c, p: SX700Parameters,
                            show_optical_values=True):
    """
    Seitenansicht in eine vorhandene Dashboard-Achse.
    """
    g = geometry_for_state(
        energy_eV,
        c,
        p,
    )

    if g is None:
        raise ValueError(
            f"E={energy_eV} eV, c={c}: "
            "keine optische Lösung der Gittergleichung."
        )

    beta = np.deg2rad(
        g["beta_deg"]
    )
    theta = np.deg2rad(
        g["theta_deg"]
    )

    Dx, Dy, umx, umy = _mirror_geometry_from_theta(
        theta,
        p,
    )

    M_down = np.array([Dx, Dy])
    M_up = M_down + p.mirror_length_mm * np.array(
        [umx, umy]
    )

    ug = np.array(
        [-np.sin(beta), np.cos(beta)]
    )
    G1 = -0.5 * p.grating_length_mm * ug
    G2 = +0.5 * p.grating_length_mm * ug

    ax.plot(
        [M_up[0], M_down[0]],
        [M_up[1], M_down[1]],
        linewidth=4.0,
        label="Premirror",
    )
    ax.plot(
        [G1[0], G2[0]],
        [G1[1], G2[1]],
        linewidth=4.0,
        label="Grating",
    )

    xm = g["mirror_x_rays_mm"][1]
    ym = -p.beam_offset_mm
    xg = g["grating_x_rays_mm"][1]
    yg = g["grating_y_rays_mm"][1]

    x_in = min(M_up[0], xm) - 80.0

    ax.plot(
        [x_in, xm],
        [ym, ym],
        linewidth=1.8,
        label="Central ray",
    )
    ax.plot(
        [xm, xg],
        [ym, yg],
        linewidth=1.8,
    )

    x_out = 150.0
    ax.plot(
        [xg, x_out],
        [yg, yg],
        linewidth=1.8,
    )

    # Randstrahlen
    for k, y0 in enumerate([
        -p.beam_offset_mm - 0.5 * p.beam_height_mm,
        -p.beam_offset_mm + 0.5 * p.beam_height_mm,
    ]):
        idx = 0 if k == 0 else 2

        xm_k = g["mirror_x_rays_mm"][idx]
        xg_k = g["grating_x_rays_mm"][idx]
        yg_k = g["grating_y_rays_mm"][idx]

        ax.plot(
            [x_in, xm_k],
            [y0, y0],
            linewidth=0.7,
        )
        ax.plot(
            [xm_k, xg_k],
            [y0, yg_k],
            linewidth=0.7,
        )
        ax.plot(
            [xg_k, x_out],
            [yg_k, yg_k],
            linewidth=0.7,
        )

    ax.scatter(
        [0.0],
        [0.0],
        marker="+",
        s=80,
        label="Grating axis",
    )
    ax.scatter(
        [p.mirror_axis_dx_mm],
        [p.mirror_grating_axis_dy_mm],
        marker="+",
        s=80,
        label="Mirror axis",
    )
    ax.scatter(
        [xm, xg],
        [ym, yg],
        s=28,
        label="Hit points",
    )

    status = (
        f"Geometry: {g['throughput_percent']:.1f} %"
    )

    optical_txt = ""
    if show_optical_values:
        try:
            opt_state = optical_for_state(
                energy_eV,
                c,
                p,
            )
            if opt_state is not None:
                optical_txt = (
                    f"\nMirror R = "
                    f"{100*opt_state['mirror_reflectivity']:.1f} %"
                    f"\nGrating η = "
                    f"{100*opt_state['grating_efficiency']:.1f} %"
                    f"\nR·η = "
                    f"{100*opt_state['optical_efficiency']:.1f} %"
                    f"\nTotal = "
                    f"{100*opt_state['total_efficiency']:.1f} %"
                )
        except Exception:
            optical_txt = ""

    txt = (
        f"{status}"
        f"{optical_txt}"
        f"\nE = {energy_eV:.0f} eV"
        f"\nc = {c:.3f}"
        f"\nα = {g['alpha_deg']:.2f}°"
        f"\nβ = {g['beta_deg']:.2f}°"
        f"\nΘ = {g['theta_deg']:.2f}°"
    )

    ax.text(
        0.02,
        0.98,
        txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="0.7",
            alpha=0.88,
        ),
    )

    ax.set_xlabel(
        "x [mm]",
        fontsize=9,
    )
    ax.set_ylabel(
        "y [mm]",
        fontsize=9,
    )
    ax.set_title(
        "Side view",
        fontsize=10,
    )

    ax.grid(
        True,
        alpha=0.25,
    )
    ax.legend(
        loc="best",
        fontsize=7,
    )

    y_values = np.array([
        M_up[1],
        M_down[1],
        G1[1],
        G2[1],
        ym,
        yg,
        -p.beam_offset_mm - 0.5 * p.beam_height_mm,
        -p.beam_offset_mm + 0.5 * p.beam_height_mm,
        p.mirror_grating_axis_dy_mm,
        0.0,
    ], dtype=float)

    y_min = np.nanmin(y_values)
    y_max = np.nanmax(y_values)
    y_span = max(
        y_max - y_min,
        1.0,
    )

    ax.set_ylim(
        y_min - 0.15 * y_span,
        y_max + 0.15 * y_span,
    )
    ax.set_aspect(
        "auto",
    )

    return g



def export_design_data(energies, c_values, geom_data, optics, filename):
    """Export the numerical data underlying dashboard plots 2-6.

    Columns:
      E_eV, c, geometric_throughput_percent, mirror_reflectivity_percent,
      grating_efficiency_percent, mirror_x_grating_percent,
      mirror_x_grating_x_geometry_percent.

    One row corresponds to one (E, c) point of the requested final plot grid.
    """
    E_mesh, C_mesh = np.meshgrid(energies, c_values)
    columns = np.column_stack((
        E_mesh.ravel(),
        C_mesh.ravel(),
        np.asarray(geom_data["throughput_percent"], dtype=float).ravel(),
        (100.0 * np.asarray(optics["mirror_reflectivity"], dtype=float)).ravel(),
        (100.0 * np.asarray(optics["grating_efficiency"], dtype=float)).ravel(),
        np.asarray(optics["optical_percent"], dtype=float).ravel(),
        np.asarray(optics["total_percent"], dtype=float).ravel(),
    ))
    header = (
        "E_eV\tc\tgeometric_throughput_percent\t"
        "mirror_reflectivity_percent\tgrating_efficiency_percent\t"
        "mirror_x_grating_percent\tmirror_x_grating_x_geometry_percent"
    )
    np.savetxt(
        filename,
        columns,
        delimiter="\t",
        header=header,
        comments="",
        fmt="%.10g",
    )


    return Path(filename)


def plot_dashboard(
    p: SX700Parameters,
    side_energy_eV,
    side_c,
    calculated=None,
    optics=None,
):
    """
    One large dashboard.

    Top:
        side view | parameter/angle legend | geometric throughput

    Middle:
        mirror reflectivity | grating efficiency

    Bottom:
        mirror x grating | mirror x grating x geometry
    """
    if calculated is None:
        calculated = calculate_working_range(p)

    energies, c_values, geom_data = calculated

    if optics is None:
        optics = calculate_optical_efficiency(
            p,
            energies,
            c_values,
            geom_data,
        )

    fig = plt.figure(
        figsize=(18.5, 16.0),
        constrained_layout=True,
    )

    outer = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.0, 1.0, 1.0],
    )

    # Top row has a narrow central legend panel. The side view is
    # deliberately horizontally compressed compared with the geometry map.
    top = outer[0].subgridspec(
        1,
        3,
        width_ratios=[0.74, 0.62, 1.26],
        wspace=0.08,
    )
    middle = outer[1].subgridspec(
        1,
        2,
        width_ratios=[1.0, 1.0],
        wspace=0.08,
    )
    bottom = outer[2].subgridspec(
        1,
        2,
        width_ratios=[1.0, 1.0],
        wspace=0.08,
    )

    ax_side = fig.add_subplot(top[0, 0])
    ax_legend = fig.add_subplot(top[0, 1])
    ax_geom = fig.add_subplot(top[0, 2])

    ax_mirror = fig.add_subplot(middle[0, 0])
    ax_grating = fig.add_subplot(middle[0, 1])

    ax_optical = fig.add_subplot(bottom[0, 0])
    ax_total = fig.add_subplot(bottom[0, 1])

    # Keep a backward-friendly 3x2 axes array for the six actual plots.
    axes = np.array([
        [ax_side, ax_geom],
        [ax_mirror, ax_grating],
        [ax_optical, ax_total],
    ], dtype=object)

    # Top left: side view
    _draw_side_view_on_axis(
        ax_side,
        side_energy_eV,
        side_c,
        p,
        show_optical_values=True,
    )

    # Top centre: parameter / line-style legend
    _draw_dashboard_legend_panel(
        ax_legend,
        p,
    )

    # Top right: geometry
    _plot_map_on_axis(
        fig,
        ax_geom,
        energies,
        c_values,
        geom_data["throughput_percent"],
        geom_data,
        p,
        "Geometric throughput",
        "Geometrically transmitted beam height [%]",
        discrete_geometry=True,
        blackout_angle_cut=False,
        show_angle_limits=True,
        show_angle_legend=True,
        show_critical_distance=True,
    )

    # Middle left: mirror only
    _plot_map_on_axis(
        fig,
        ax_mirror,
        energies,
        c_values,
        100.0 * optics["mirror_reflectivity"],
        geom_data,
        p,
        "Mirror reflectivity",
        r"$R_\mathrm{mirror}$ [%]",
        discrete_geometry=False,
        blackout_angle_cut=False,
        show_angle_limits=True,
    )

    # Middle right: grating only
    _plot_map_on_axis(
        fig,
        ax_grating,
        energies,
        c_values,
        100.0 * optics["grating_efficiency"],
        geom_data,
        p,
        "Grating efficiency",
        r"$\eta_\mathrm{grating}$ [%]",
        discrete_geometry=False,
        blackout_angle_cut=False,
        show_angle_limits=True,
    )

    # Bottom left: mirror x grating
    _plot_map_on_axis(
        fig,
        ax_optical,
        energies,
        c_values,
        optics["optical_percent"],
        geom_data,
        p,
        "Mirror × grating",
        r"$R_\mathrm{mirror}\,\eta_\mathrm{grating}$ [%]",
        discrete_geometry=False,
        blackout_angle_cut=False,
        show_angle_limits=True,
    )

    # Bottom right: total
    _plot_map_on_axis(
        fig,
        ax_total,
        energies,
        c_values,
        optics["total_percent"],
        geom_data,
        p,
        "Mirror × grating × geometry",
        "Total throughput [%]",
        discrete_geometry=False,
        blackout_angle_cut=True,
        show_angle_limits=True,
        show_critical_distance=True,
    )

    fig.suptitle(
        _active_optics_title(p),
        fontsize=15,
    )

    return fig, axes, geom_data, optics


def plot_working_range(p: SX700Parameters, calculated=None):
    """
    Rückwärtskompatibler Einzelplot: Geometrie.
    """
    if calculated is None:
        calculated = calculate_working_range(
            p,
        )

    energies, c_values, data = calculated

    fig, ax = plt.subplots(
        figsize=(10.5, 7.0),
        constrained_layout=True,
    )

    _plot_map_on_axis(
        fig,
        ax,
        energies,
        c_values,
        data["throughput_percent"],
        data,
        p,
        "SX700 – geometric throughput",
        "Geometrically transmitted beam height [%]",
        discrete_geometry=True,
        show_critical_distance=True,
    )

    return fig, ax, data


def plot_mirror_efficiency(p: SX700Parameters, calculated=None, optics=None):
    """
    Einzelplot der Spiegelreflektivität.
    """
    if calculated is None:
        calculated = calculate_working_range(
            p,
        )

    energies, c_values, data = calculated

    if optics is None:
        optics = calculate_optical_efficiency(
            p,
            energies,
            c_values,
            data,
        )

    fig, ax = plt.subplots(
        figsize=(10.5, 7.0),
        constrained_layout=True,
    )

    _plot_map_on_axis(
        fig,
        ax,
        energies,
        c_values,
        100.0 * optics["mirror_reflectivity"],
        data,
        p,
        "SX700 – mirror reflectivity",
        r"$R_\mathrm{mirror}$ [%]",
    )

    return fig, ax, data, optics


def plot_grating_efficiency(p: SX700Parameters, calculated=None, optics=None):
    """
    Einzelplot der reinen Gittereffizienz.
    """
    if calculated is None:
        calculated = calculate_working_range(
            p,
        )

    energies, c_values, data = calculated

    if optics is None:
        optics = calculate_optical_efficiency(
            p,
            energies,
            c_values,
            data,
        )

    fig, ax = plt.subplots(
        figsize=(10.5, 7.0),
        constrained_layout=True,
    )

    _plot_map_on_axis(
        fig,
        ax,
        energies,
        c_values,
        100.0 * optics["grating_efficiency"],
        data,
        p,
        "SX700 – grating efficiency",
        r"$\eta_\mathrm{grating}$ [%]",
    )

    return fig, ax, data, optics


def plot_optical_efficiency(p: SX700Parameters, calculated=None, optics=None):
    """
    Einzelplot Spiegel x Gitter.
    """
    if calculated is None:
        calculated = calculate_working_range(
            p,
        )

    energies, c_values, data = calculated

    if optics is None:
        optics = calculate_optical_efficiency(
            p,
            energies,
            c_values,
            data,
        )

    fig, ax = plt.subplots(
        figsize=(10.5, 7.0),
        constrained_layout=True,
    )

    _plot_map_on_axis(
        fig,
        ax,
        energies,
        c_values,
        optics["optical_percent"],
        data,
        p,
        "SX700 – mirror × grating",
        r"$R_\mathrm{mirror}\,\eta_\mathrm{grating}$ [%]",
    )

    return fig, ax, data, optics


def plot_total_efficiency(p: SX700Parameters, calculated=None, optics=None):
    """
    Einzelplot Spiegel x Gitter x Geometrie.
    """
    if calculated is None:
        calculated = calculate_working_range(
            p,
        )

    energies, c_values, data = calculated

    if optics is None:
        optics = calculate_optical_efficiency(
            p,
            energies,
            c_values,
            data,
        )

    fig, ax = plt.subplots(
        figsize=(10.5, 7.0),
        constrained_layout=True,
    )

    _plot_map_on_axis(
        fig,
        ax,
        energies,
        c_values,
        optics["total_percent"],
        data,
        p,
        "SX700 – mirror × grating × geometry",
        "Total throughput [%]",
        blackout_angle_cut=True,
        show_critical_distance=True,
    )

    return fig, ax, data, optics


def print_state(energy_eV, c, p: SX700Parameters):
    g = geometry_for_state(energy_eV, c, p)

    print(f"\nE = {energy_eV:.3f} eV, c = {c:.4f}")

    if g is None:
        print("Keine optische Lösung der Gittergleichung.")
        return

    fields = [
        ("beam_status", g["beam_status"]),
        ("throughput_percent", g["throughput_percent"]),
        ("throughput_percent_5", g["throughput_percent_5"]),
        ("transmitted_height_mm", g["transmitted_height_mm"]),
        ("beam_class", g["beam_class"]),
        ("valid", g["valid"]),
        ("alpha_deg", g["alpha_deg"]),
        ("beta_deg", g["beta_deg"]),
        ("abs_beta_deg", g["beta_abs_deg"]),
        ("Theta_deg", g["theta_deg"]),
        ("mirror_grazing_deg", g["theta_grazing_deg"]),
        ("mirror_hit_x_mm", g["mirror_hit_x_mm"]),
        ("mirror_hit_from_edge_mm", g["mirror_hit_from_downstream_edge_mm"]),
        ("mirror_footprint_mm", g["mirror_footprint_mm"]),
        ("grating_center_error_mm", g["grating_center_error_mm"]),
        ("grating_footprint_mm", g["grating_footprint_mm"]),
        ("mirror_center_ok", g["mirror_center_ok"]),
        ("mirror_ok_full_beam", g["mirror_ok"]),
        ("grating_center_ok", g["grating_center_ok"]),
        ("grating_ok_full_beam", g["grating_ok"]),
        ("sequence_ok", g["sequence_ok"]),
        ("theta_min_ok", g["theta_min_ok"]),
        ("theta_max_ok", g["theta_max_ok"]),
        ("theta_ok", g["theta_ok"]),
        ("beta_min_ok", g["beta_min_ok"]),
        ("beta_max_ok", g["beta_max_ok"]),
        ("beta_ok", g["beta_ok"]),
    ]

    for name, value in fields:
        if isinstance(value, (float, np.floating)):
            print(f"{name:28s}: {value:.6f}")
        else:
            print(f"{name:28s}: {value}")



def draw_side_view(energy_eV, c, p: SX700Parameters):
    """
    Rückwärtskompatibler Einzelplot der Seitenansicht.
    """
    fig, ax = plt.subplots(
        figsize=(12, 7.5),
        constrained_layout=True,
    )

    g = _draw_side_view_on_axis(
        ax,
        energy_eV,
        c,
        p,
        show_optical_values=True,
    )

    return fig, ax, g



# =====================================================================
# Desktop application / worker protocol
# Simple finite/bulk and conformal multilayer models share the same geometry.
# Material-view I/O runs in a dedicated thread;
# all Tk/Matplotlib work stays on the GUI thread and never invokes RCWA.
# =====================================================================
import argparse
import json
import math
import queue
import re
import threading
import tempfile
import traceback
import uuid
from datetime import datetime
from dataclasses import fields as dataclass_fields

APP_VERSION = "0.170"
EVENT_PREFIX = "@@SX700_EVENT@@"
from beamline_core.version import BASE_DIR
DEFAULT_PARAMETERS = dict(USER_PARAMETERS)
_MATERIAL_DATA_SIGNATURE = ""


def _atomic_npz(path, **arrays):
    """Commit a complete NumPy archive, never a partially written cache."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, document):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(document), indent=2, ensure_ascii=False,
                              allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _emit(event_type, **payload):
    print(EVENT_PREFIX + json.dumps(_json_safe({"type": event_type, **payload}),
                                   ensure_ascii=False, allow_nan=False), flush=True)


# Every key in the original USER_PARAMETERS appears once in this schema.
# key, user-facing label, type, unit, tooltip
PARAMETER_GROUPS = {
    "Scan": [
        ("energy_min_eV", "Energy minimum", "float", "eV", "First energy of the calculation."),
        ("energy_max_eV", "Energy maximum", "float", "eV", "Last energy of the calculation."),
        ("n_energy", "Energy plot points", "int", "", "Final output grid, not the number of RCWA solves."),
        ("c_min", "c minimum", "float", "", "SX700 branch requires c > 1."),
        ("c_max", "c maximum", "float", "", "Upper end of the c scan."),
        ("n_c", "c plot points", "int", "", "Final vertical output grid, not RCWA nodes."),
        ("example_energy_eV", "Side-view energy", "float", "eV", "Start value for Side view. The live preview covers energies from 30 eV to the scan maximum and needs no Calc. Also used for the saved dashboard example."),
        ("example_c", "Side-view c", "float", "", "Start value for Side view tab. The live preview uses the Energy/c scan limits and needs no Calc. Also used for the saved dashboard example."),
    ],
    "PGM": [
        ("groove_density_l_mm", "Groove density", "float", "l/mm", "Used in both geometry and diffraction."),
        ("diffraction_order", "Diffraction order m", "int", "", "Positive grating order. This also changes the clearance map."),
        ("beam_height_mm", "Beam height", "float", "mm", "Uniform beam height. Zero selects the central ray."),
        ("mirror_length_mm", "Mirror length", "float", "mm", "Active finite mirror surface length."),
        ("grating_length_mm", "Grating length", "float", "mm", "Active finite grating surface length."),
        ("optic_dx_mm", "Optics distance x", "float", "mm", "Nominal spacing x = a + mirror length/2. It equals the horizontal centre spacing only in the horizontal-mirror reference configuration with Mirror axis x = 0; it is not the changing horizontal centre distance of rotated optics."),
        ("beam_offset_mm", "Beam offset b", "float", "mm", "Incoming central ray is at y = -b."),
        ("mirror_grating_axis_dy_mm", "Axis offset v", "float", "mm", "Vertical mirror-axis coordinate relative to the grating axis. Auto: Beam offset b / 2, updated live. Turn Auto off to enter a fixed manual value. Together with surface offset = b and mirror axis x = 0 this is the usual small-grazing-angle alignment, not exact centring at every angle."),
        ("mirror_axis_dx_mm", "Mirror axis x", "float", "mm", "Horizontal position h of the mirror rotation axis relative to the grating axis. Auto sets h = 0. This aligns the two axis x coordinates; it does NOT put the two optical surfaces at the same position. Turn Auto off for a real mechanical axis offset."),
        ("mirror_surface_axis_offset_mm", "Surface-axis offset", "optional_float", "mm", "Signed perpendicular mirror surface-to-axis offset s in this model. Auto: s = Beam offset b, updated live. Turn Auto off to enter a fixed value. For the usual positive b this is the positive surface distance. This length is NOT the dimensionless optical c ratio. Auto is a small-angle alignment convention, not exact centring for all angles."),
        ("mirror_downstream_edge_offset_mm", "Edge offset a", "optional_float", "mm", "Always derived and read-only: a = Optics distance x - Mirror length/2. This is the signed tangential offset of the downstream mirror edge in the existing coordinate model. It may be negative. Change x or mirror length to change a; it is not the actual angle-dependent horizontal centre spacing."),
        ("theta_min_deg", "Theta minimum", "float", "deg", "Mirror angle from the NORMAL, not grazing."),
        ("theta_max_deg", "Theta maximum", "float", "deg", "Mirror angle from the NORMAL, not grazing."),
        ("beta_min_deg", "|Beta| minimum", "float", "deg", "Grating exit angle from the NORMAL, not grazing."),
        ("beta_max_deg", "|Beta| maximum", "float", "deg", "Grating exit angle from the NORMAL, not grazing."),
        ("edge_margin_mm", "Edge margin", "float", "mm", "Safety margin on the active optics edges."),
        ("crit_distance", "Critical clearance", "float", "mm", "Minimum distance between the two finite 2D optical surfaces. Below this value the live side view displays collision warning! and highlights the shortest gap. Hatching on maps is retained. Clearance does NOT zero calculated throughput. Holders and substrate bodies are not modeled."),
    ],
    "Mirror": [
        ("mirror_model", "Coating model", "model", "", "Simple: 1-3 finite films. Multilayer: repeated bilayers."),
        ("mirror_simple_material3", "L3 - vacuum side", "optional_material", "", "Topmost slot. None disables this layer and sets its thickness to zero."),
        ("mirror_simple_thickness3_nm", "L3 thickness", "float", "nm", "Finite thickness of the uppermost coating."),
        ("mirror_simple_material2", "L2 - middle", "optional_material", "", "Middle slot. None removes this layer."),
        ("mirror_simple_thickness2_nm", "L2 thickness", "float", "nm", "Finite thickness of the middle coating."),
        ("mirror_simple_material1", "L1 - substrate side", "optional_material", "", "Lowest slot, directly above the substrate."),
        ("mirror_simple_thickness1_nm", "L1 thickness", "float", "nm", "Finite thickness of the lowest coating."),
        ("mirror_substrate", "Substrate", "material", "", "Semi-infinite mirror substrate."),
        ("mirror_ml_material1", "ML material 1", "material", "", "Material 1 is vacuum-side in each mirror bilayer. Mirror order: Vacuum -> [1 / 2] x N -> substrate. The grating uses the opposite layer order."),
        ("mirror_ml_thickness1_nm", "ML thickness 1", "float", "nm", "Thickness of mirror ML material 1."),
        ("mirror_ml_material2", "ML material 2", "material", "", "Material 2 follows material 1 towards the substrate."),
        ("mirror_ml_thickness2_nm", "ML thickness 2", "float", "nm", "Thickness of mirror ML material 2."),
        ("mirror_ml_periods", "ML periods", "int", "", "Number of mirror bilayers."),
        ("mirror_density_g_cm3", "Density override", "optional_float", "g/cm3", "Blank: tabulated material densities. A value overrides ALL elemental Simple mirror films, not B4C or Multilayer films."),
        ("mirror_rms_roughness_nm", "Interface roughness", "float", "nm RMS", "Uniform interface roughness in the mirror model; Nevot-Croce amplitude factor on each interface for both s and p."),
        ("b4c_density_g_cm3", "B4C density", "float", "g/cm3", "Compound density; B4C uses b.nff and c.nff, never b4c.nff."),
    ],
    "Grating": [
        ("grating_profile", "Profile", "profile", "", "Laminar or blazed profile."),
        ("grating_model", "Coating model", "model", "", "Multilayer is only supported for blazed gratings."),
        ("grating_simple_finite", "Finite Simple film", "bool", "", "On: finite coating on the selected substrate; thickness changes the RCWA. Off: semi-infinite bulk coating; thickness and substrate are ignored. Both modes support s and p. Old settings without this switch retain bulk mode."),
        ("grating_coating", "Simple material", "material", "", "Coating material of the Simple grating. Finite-film mode includes its lower interface to the substrate."),
        ("grating_layer1_thickness_nm", "Film thickness", "float", "nm", "Finite Simple film thickness measured along the nominal surface normal. Interfaces are vertical translations of the same profile, not a sidewall deposition model. Zero thickness means bare patterned substrate. Disabled in bulk mode and Multilayer mode."),
        ("grating_substrate", "Substrate", "material", "", "Semi-infinite substrate for finite Simple-film and Multilayer RCWA. Ignored only in legacy bulk Simple mode."),
        ("grating_ml_material1", "ML material 1", "material", "", "Material 1 is deposited first on the substrate in each ML period; material 2 lies above it. Stack from vacuum: [2 / 1] repeated N times, then substrate."),
        ("grating_ml_thickness1_nm", "ML thickness 1", "float", "nm", "Thickness of grating ML material 1."),
        ("grating_ml_material2", "ML material 2", "material", "", "Top (vacuum-side) material of every grating bilayer. The corrected solver uses layers from vacuum to substrate."),
        ("grating_ml_thickness2_nm", "ML thickness 2", "float", "nm", "Thickness of grating ML material 2."),
        ("grating_ml_periods", "ML periods", "int", "", "Number of grating bilayers."),
        ("grating_density_g_cm3", "Density override", "optional_float", "g/cm3", "Used for elemental Simple grating material; Auto uses the element table."),
        ("grating_rms_roughness_nm", "Surface roughness", "float", "nm RMS", "Roughness attenuation of the selected order."),
        ("grating_groove_depth_nm", "Laminar groove depth", "float", "nm", "Used only for laminar profile."),
        ("grating_valley_fraction", "Valley / period", "float", "", "Laminar valley width divided by period, strictly between 0 and 1."),
        ("grating_blaze_angle_deg", "Blaze angle", "float", "deg", "Blaze angle relative to the nominal grating plane."),
        ("grating_antiblaze_angle_deg", "Antiblaze angle", "float", "deg", "Used only by the inherited Multilayer grating model, not Simple."),
        ("grating_blaze_direction", "Blaze direction", "direction", "", "+1 or -1: orientation of the grating profile."),
        ("polarization", "Polarization", "polarization", "", "s / TE: electric field perpendicular to the diffraction plane (parallel to the grooves). p / TM: electric field in that plane. Applies to BOTH mirror and grating. p uses Fresnel/Parratt and Li inverse-factorized RCWA, not a scaling of the s result. Isotropic media, in-plane diffraction only; no mixed/circular or conical polarization."),
    ],
    "RCWA": [
        ("rcwa_processes", "RCWA processes", "workers", "", "Auto / 0: detect usable logical CPUs, reserve one, apply Auto limit and a RAM estimate. Enter a positive integer for Manual; 1 is serial."),
        ("rcwa_auto_max_processes", "Auto process limit", "int", "", "Upper process count in Auto mode, default 8. Manual mode ignores this limit. Actual count is also limited by the number of energy jobs."),
        ("rcwa_harmonics", "Fourier half-width N", "int", "", "Actual Fourier modes = 2*N+1. Must be >= |order|+1."),
        ("rcwa_energy_nodes", "Energy nodes target", "int", "", "Target number of expensive RCWA energy nodes."),
        ("rcwa_c_nodes", "c nodes target", "int", "", "Target number of expensive RCWA c nodes."),
        ("rcwa_blaze_slices", "Simple blaze slices", "int", "", "Staircase slices for the Simple blazed grating."),
        ("rcwa_conformal_x_samples", "ML x samples", "int", "", "Samples across one period of the two-facet ML profile. More samples resolve narrow material intervals; must exceed 4*N. Checked separately by ML convergence tests."),
        ("rcwa_conformal_z_slices", "ML depth slices", "int", "", "Target slices over the complete ML stack plus relief. Interface extrema are added, so actual count may be larger. Increasing this reduces staircase error; the ML convergence test doubles this value."),
        ("rcwa_include_henke_nodes", "Include Henke nodes", "bool", "", "Use optical-constant support nodes in addition to the base mesh."),
        ("rcwa_max_henke_nodes", "Henke nodes limit", "int", "", "Upper limit for Henke support nodes."),
        ("rcwa_adaptive_sampling", "Adaptive sampling", "bool", "", "Refine the grid where the efficiency map changes rapidly."),
        ("rcwa_adaptive_initial_energy_nodes", "Initial energy nodes", "int", "", "Initial sampling grid, clipped to the configured RCWA target."),
        ("rcwa_adaptive_initial_c_nodes", "Initial c nodes", "int", "", "Initial sampling grid, clipped to the configured RCWA target."),
        ("rcwa_adaptive_iterations", "Refinement stages", "int", "", "Maximum adaptive iterations."),
        ("rcwa_adaptive_refine_fraction", "Refinement fraction", "float", "", "Fraction of the remaining node budget per iteration (0, 1]."),
        ("rcwa_convergence_check", "Convergence check", "bool", "", "Simple: checks Fourier width and blaze slices. ML: checks Fourier width, x samples and z slices at three already sampled ridge points. No optimum scan. Not proof of full-map convergence."),
        ("rcwa_use_cache", "Use RCWA cache", "bool", "", "Reuse numerical grating results with matching parameters and material data."),
        ("rcwa_progress", "Detailed progress log", "bool", "", "Print stage progress with elapsed time and estimated remaining time. Estimates reflect the chosen worker count and cached stages."),
    ],
    "Files": [
        ("henke_cache_dir", "Henke directory", "path", "", "Blank uses the Workbench’s built-in scattering tables where available. Select a directory to use custom elemental .nff files."),
        ("henke_allow_download", "Allow Henke download", "bool", "", "Download missing elemental .nff files from the configured CXRO endpoint."),
    ],
}
GEOMETRY_AUTO_FIELDS = {
    "mirror_grating_axis_dy_mm": "mirror_grating_axis_dy_auto",
    "mirror_axis_dx_mm": "mirror_axis_dx_auto",
    "mirror_surface_axis_offset_mm": "mirror_surface_axis_offset_auto",
}
GEOMETRY_DERIVED_EDGE = "mirror_downstream_edge_offset_mm"
GEOMETRY_AUTO_SPECS = {
    flag: (flag, PARAMETER_GROUPS["PGM"][next(i for i, row in enumerate(PARAMETER_GROUPS["PGM"]) if row[0] == key)][1] + " Auto",
           "bool", "", "Use the associated automatic geometry rule; saved in JSON settings.")
    for key, flag in GEOMETRY_AUTO_FIELDS.items()
}
PARAMETER_SPECS = {row[0]: row for rows in PARAMETER_GROUPS.values() for row in rows}
PARAMETER_SPECS.update(GEOMETRY_AUTO_SPECS)
if set(PARAMETER_SPECS) != set(DEFAULT_PARAMETERS):
    raise RuntimeError("GUI parameter schema does not cover USER_PARAMETERS exactly.")


def parameter_activity(values):
    """Model-specific input states. Does not alter values or physical settings."""
    states = {key: True for key in DEFAULT_PARAMETERS}
    def val(key):
        return values.get(key, DEFAULT_PARAMETERS[key])
    def flag(key):
        return str(val(key)).lower() in ("true", "1", "yes", "on")
    mirror_simple = str(val("mirror_model")) in ("simple", "single", "single_layer")
    grating_ml = str(val("grating_model")) in ("multilayer", "multi")
    blazed = str(val("grating_profile")) in ("blazed", "blaze")
    finite = flag("grating_simple_finite") and not grating_ml
    for i in (3,2,1):
        states[f"mirror_simple_material{i}"] = mirror_simple
        states[f"mirror_simple_thickness{i}_nm"] = (mirror_simple and
            str(val(f"mirror_simple_material{i}")).strip().lower() not in ("none", ""))
    for optic,active in (("mirror",not mirror_simple),("grating",grating_ml)):
        for key in states:
            if key.startswith(optic+"_ml_"):
                states[key] = active
    states["mirror_density_g_cm3"] = mirror_simple
    states["grating_simple_finite"] = not grating_ml
    states["grating_coating"] = not grating_ml
    states["grating_layer1_thickness_nm"] = finite
    states["grating_substrate"] = grating_ml or finite
    states["grating_density_g_cm3"] = not grating_ml
    for key in ("grating_groove_depth_nm","grating_valley_fraction"):
        states[key] = not blazed and not grating_ml
    for key in ("grating_blaze_angle_deg","grating_blaze_direction"):
        states[key] = blazed
    states["grating_antiblaze_angle_deg"] = blazed and grating_ml
    states["rcwa_blaze_slices"] = blazed and not grating_ml
    states["rcwa_conformal_x_samples"] = grating_ml
    states["rcwa_conformal_z_slices"] = grating_ml
    for key in states:
        if key.startswith("rcwa_adaptive_") and key != "rcwa_adaptive_sampling":
            states[key] = flag("rcwa_adaptive_sampling")
    states["rcwa_max_henke_nodes"] = flag("rcwa_include_henke_nodes")
    states["rcwa_auto_max_processes"] = str(val("rcwa_processes")).strip().lower() in ("auto","0","")
    active_materials = ([val(f"mirror_simple_material{i}") for i in (3,2,1)] if mirror_simple
                        else [val("mirror_ml_material1"),val("mirror_ml_material2")])
    active_materials += [val("mirror_substrate")]
    active_materials += ([val("grating_ml_material1"),val("grating_ml_material2"),val("grating_substrate")]
                        if grating_ml else [val("grating_coating")]+([val("grating_substrate")] if finite else []))
    states["b4c_density_g_cm3"] = any(str(m).upper()=="B4C" for m in active_materials)
    for key, auto_key in GEOMETRY_AUTO_FIELDS.items():
        states[key] = not flag(auto_key)
    states[GEOMETRY_DERIVED_EDGE] = False
    return states


def _parse_parameter(key, value):
    _, label, kind, _, _ = PARAMETER_SPECS[key]
    if kind == "workers":
        text = str(value).strip().lower()
        if text in ("auto", "0", ""):
            return 0
        try:
            number = float(text)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: use Auto or a positive integer.") from exc
        if not math.isfinite(number) or not number.is_integer() or number < 1:
            raise ValueError(f"{label}: use Auto or a positive integer.")
        return int(number)
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if str(value).strip().lower() in ("1", "true", "yes", "on"):
            return True
        if str(value).strip().lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{label}: expected true or false.")
    text = "" if value is None else str(value).strip()
    none = text.lower() in ("", "none", "auto")
    if kind in ("optional_float", "optional_material", "path") and none:
        return None
    if kind in ("float", "optional_float", "int", "direction"):
        if "," in text and "." not in text:
            text = text.replace(",", ".")
        try:
            number = float(text)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{label}: enter a number.") from exc
        if not math.isfinite(number):
            raise ValueError(f"{label}: the value must be finite.")
        if kind in ("int", "direction"):
            if not number.is_integer():
                raise ValueError(f"{label}: enter a whole number.")
            return int(number)
        return number
    if kind in ("material", "optional_material"):
        material = "B4C" if text.upper() == "B4C" else text.capitalize()
        if material not in ELEMENT_DATA and material != "B4C":
            raise ValueError(f"{label}: unknown material {text!r}; add its mass/density to ELEMENT_DATA first.")
        return material
    if kind == "model":
        model = {"single": "simple", "single_layer": "simple", "multi": "multilayer"}.get(text.lower(), text.lower())
        if model not in ("simple", "multilayer"):
            raise ValueError(f"{label}: use simple or multilayer.")
        return model
    if kind == "profile":
        profile = {"lamellar": "laminar", "blaze": "blazed"}.get(text.lower(), text.lower())
        if profile not in ("laminar", "blazed"):
            raise ValueError(f"{label}: use laminar or blazed.")
        return profile
    if kind == "polarization":
        return normalized_polarization(text)
    return text


# Only the compatibility reader accepts the old names. New settings, logs,
# result metadata and text exports consistently use the dimensionless ratio c.
_LEGACY_C_KEYS = {
    "example_cff": "example_c",
    "rcwa_cff_nodes": "rcwa_c_nodes",
    "rcwa_adaptive_initial_cff_nodes": "rcwa_adaptive_initial_c_nodes",
    "cff": "c",
    "c_ff": "c",
}


def _canonical_c_keys(value):
    """Read old JSON dictionaries without changing the numerical values."""
    if isinstance(value, list):
        return [_canonical_c_keys(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        canonical = _LEGACY_C_KEYS.get(key, key)
        item = _canonical_c_keys(item)
        if canonical in result and result[canonical] != item:
            raise ValueError(f"Conflicting legacy/current values for parameter {canonical!r}.")
        result[canonical] = item
    return result


def _display_c_text(text):
    """Old run logs are displayed with c too; the original files stay intact."""
    return str(text).replace("c_{ff}", "c").replace("c_ff", "c").replace("cff", "c")



def resolve_geometry_configuration(values, *, preserve_saved_edge=False):
    """Resolve UI Auto modes before constructing the unchanged physics dataclass.

    Missing modes in old files: explicit offsets remain MANUAL, and blank
    offsets become Auto. Omitted fields use the new Auto defaults. A stored
    result can preserve its historical explicit a for honest replay; all NEW
    calculations/settings derive a from the nominal distance and mirror length.
    """
    raw = dict(values)
    b = _parse_parameter("beam_offset_mm", raw.get("beam_offset_mm", DEFAULT_PARAMETERS["beam_offset_mm"]))
    length = _parse_parameter("mirror_length_mm", raw.get("mirror_length_mm", DEFAULT_PARAMETERS["mirror_length_mm"]))
    distance = _parse_parameter("optic_dx_mm", raw.get("optic_dx_mm", DEFAULT_PARAMETERS["optic_dx_mm"]))
    automatic = {"mirror_grating_axis_dy_mm": b / 2.0,
                 "mirror_axis_dx_mm": 0.0,
                 "mirror_surface_axis_offset_mm": b}
    for key, auto_key in GEOMETRY_AUTO_FIELDS.items():
        if auto_key in raw:
            enabled = _parse_parameter(auto_key, raw[auto_key])
        elif key in raw:
            enabled = raw[key] is None or str(raw[key]).strip().lower() in ("", "none", "auto")
        else:
            enabled = True
        raw[auto_key] = enabled
        if enabled:
            raw[key] = automatic[key]
        else:
            number = _parse_parameter(key, raw.get(key, DEFAULT_PARAMETERS[key]))
            if number is None:
                raise ValueError(f"{PARAMETER_SPECS[key][1]}: enter a finite manual value or enable Auto.")
            raw[key] = number
    derived = distance - length / 2.0
    saved = raw.get(GEOMETRY_DERIVED_EDGE)
    if preserve_saved_edge and saved is not None and str(saved).strip().lower() not in ("", "none", "auto"):
        raw[GEOMETRY_DERIVED_EDGE] = _parse_parameter(GEOMETRY_DERIVED_EDGE, saved)
    else:
        raw[GEOMETRY_DERIVED_EDGE] = derived
    return raw


def geometry_configuration_notes(original, resolved):
    """Explain the intentional migration of an old manually overridden edge."""
    notes = []
    value = original.get(GEOMETRY_DERIVED_EDGE)
    if value is not None and str(value).strip().lower() not in ("", "none", "auto"):
        try:
            old = _parse_parameter(GEOMETRY_DERIVED_EDGE, value)
            new = resolved[GEOMETRY_DERIVED_EDGE]
            if not math.isclose(old, new, abs_tol=1e-10, rel_tol=1e-12):
                notes.append(f"GEOMETRY MIGRATION: legacy Edge offset a = {old:g} mm replaced by derived a = {new:g} mm (x - Lm/2) for new calculations. Saved result arrays are not modified.")
        except ValueError:
            notes.append("GEOMETRY MIGRATION: the old Edge offset entry was replaced by x - Lm/2.")
    return notes


def validate_configuration(values, *, preserve_saved_geometry=False):
    """Return normalized parameters and informative warnings; never alter optics."""
    values = _canonical_c_keys(values)
    original_values = dict(values)
    unknown = set(values) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError("Unknown parameter(s): " + ", ".join(sorted(unknown)))
    values = resolve_geometry_configuration(values, preserve_saved_edge=preserve_saved_geometry)
    parameters = {}
    errors = []
    for key, default in DEFAULT_PARAMETERS.items():
        try:
            parameters[key] = _parse_parameter(key, values.get(key, default))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))
    p = parameters

    def check(condition, message):
        if not condition:
            errors.append(message)

    for key in ("energy_min_eV", "energy_max_eV", "example_energy_eV", "groove_density_l_mm",
                "mirror_length_mm", "grating_length_mm", "optic_dx_mm", "b4c_density_g_cm3"):
        check(p[key] > 0.0, f"{PARAMETER_SPECS[key][1]} must be > 0.")
    check(p["energy_min_eV"] < p["energy_max_eV"], "Energy minimum must be below maximum.")
    check(1.0 < p["c_min"] < p["c_max"], "The implemented SX700 branch requires 1 < c minimum < maximum.")
    check(p["example_c"] > 1.0, "Side-view c must be > 1.")
    check(p["diffraction_order"] >= 1, "The implemented geometry requires a positive diffraction order.")
    check(p["rcwa_harmonics"] >= abs(p["diffraction_order"]) + 1,
          "Fourier half-width N must be at least |diffraction order| + 1.")
    for key in ("beam_height_mm", "edge_margin_mm", "crit_distance", "mirror_rms_roughness_nm", "grating_rms_roughness_nm"):
        check(p[key] >= 0.0, f"{PARAMETER_SPECS[key][1]} cannot be negative.")
    check(2*p["edge_margin_mm"] < min(p["mirror_length_mm"], p["grating_length_mm"]),
          "Twice the edge margin must be smaller than both optic lengths.")
    for prefix in ("theta", "beta"):
        check(0.0 < p[prefix+"_min_deg"] < p[prefix+"_max_deg"] <= 90.0,
              f"{prefix} limits must satisfy 0 < min < max <= 90 deg (normal angles).")
    for key in ("mirror_density_g_cm3", "grating_density_g_cm3"):
        check(p[key] is None or p[key] > 0, f"{PARAMETER_SPECS[key][1]} must be Auto or positive.")
    for key in ("n_energy", "n_c"):
        check(p[key] >= 2, f"{PARAMETER_SPECS[key][1]} must be at least 2.")
    check(p["n_energy"] * p["n_c"] <= 3_000_000,
          "The selected plot grid exceeds 3 million points. Reduce it to avoid excessive memory use.")
    for key in ("rcwa_energy_nodes", "rcwa_c_nodes", "rcwa_max_henke_nodes"):
        check(p[key] >= 10, f"{PARAMETER_SPECS[key][1]} must be at least 10.")
    for key in ("rcwa_adaptive_initial_energy_nodes", "rcwa_adaptive_initial_c_nodes"):
        check(p[key] >= 8, f"{PARAMETER_SPECS[key][1]} must be at least 8.")
    check(p["rcwa_auto_max_processes"] >= 1, "Auto process limit must be at least 1.")
    check(p["rcwa_processes"] >= 0, "RCWA processes must be Auto/0 or a positive integer.")
    if sys.platform == "win32":
        check(p["rcwa_processes"] <= 61, "On Windows choose at most 61 RCWA processes.")
    check(p["rcwa_adaptive_iterations"] >= 0, "Refinement stages cannot be negative.")
    check(0.0 < p["rcwa_adaptive_refine_fraction"] <= 1.0, "Refinement fraction must be in (0, 1].")
    check(p["rcwa_blaze_slices"] >= 2, "Simple blaze slices must be at least 2.")
    check(p["rcwa_conformal_x_samples"] >= 32, "ML x samples must be at least 32.")
    check(p["rcwa_conformal_z_slices"] >= 32, "ML depth slices must be at least 32.")
    check(p["grating_blaze_direction"] in (-1, 1), "Blaze direction must be +1 or -1.")
    if p["mirror_model"] == "simple":
        active = 0
        for index in (3, 2, 1):
            material = p[f"mirror_simple_material{index}"]
            thick = p[f"mirror_simple_thickness{index}_nm"]
            if material is None:
                check(thick == 0, f"Mirror L{index}: thickness must be zero when material is None.")
            else:
                active += 1
                check(thick > 0, f"Mirror L{index}: an active layer needs positive thickness.")
        check(active > 0, "Simple mirror requires at least one active layer.")
    for optic in ("mirror", "grating"):
        if p[optic+"_model"] == "multilayer":
            check(p[optic+"_ml_periods"] >= 1, f"{optic} ML needs at least one period.")
            check(p[optic+"_ml_thickness1_nm"] > 0 and p[optic+"_ml_thickness2_nm"] > 0,
                  f"{optic} ML layer thicknesses must both be positive.")
    if p["grating_profile"] == "blazed":
        check(0 < p["grating_blaze_angle_deg"] < 90, "Blaze angle must be between 0 and 90 deg.")
    else:
        check(p["grating_model"] == "simple", "Multilayer gratings are supported only with a blazed profile.")
        check(p["grating_groove_depth_nm"] > 0, "Laminar groove depth must be positive.")
        check(0 < p["grating_valley_fraction"] < 1, "Laminar valley / period must be between 0 and 1.")
    if p["grating_model"] == "multilayer":
        check(0 < p["grating_antiblaze_angle_deg"] < 90, "Antiblaze angle must be between 0 and 90 deg.")
    if errors:
        raise ValueError("\n".join(errors))
    notes = geometry_configuration_notes(original_values, p)
    if p["rcwa_processes"] > available_cpu_count():
        notes.append("Manual process count exceeds usable logical CPUs; performance may decrease.")
    if p["grating_model"] == "simple":
        if p["grating_simple_finite"]:
            check(p["grating_layer1_thickness_nm"] >= 0, "Simple film thickness must be >= 0.")
            if errors:
                raise ValueError("\n".join(errors))
            notes.append("Simple grating: finite film on substrate, vertical-offset interfaces; film thickness is active. Not a deposition model. Antiblaze angle is unused in the Simple sawtooth model.")
        else:
            notes.append("Legacy bulk Simple grating selected: film thickness and substrate are ignored; enable Finite Simple film to use them.")
    if p["rcwa_adaptive_sampling"] and (p["rcwa_adaptive_initial_energy_nodes"] > p["rcwa_energy_nodes"]
                                        or p["rcwa_adaptive_initial_c_nodes"] > p["rcwa_c_nodes"]):
        notes.append("Adaptive seed dimensions are clipped to the smaller RCWA targets.")
    if p["mirror_density_g_cm3"] is not None and p["mirror_model"] == "simple":
        notes.append("Mirror density override applies to every elemental Simple film; B4C keeps its own density.")
    if p["grating_model"] == "multilayer":
        check(p["rcwa_conformal_x_samples"] >= 4*(p["rcwa_harmonics"]+2)+1,
              "ML x samples must resolve the Fourier width including the +2 convergence check.")
        if errors:
            raise ValueError("\n".join(errors))
        if min(p["rcwa_energy_nodes"], p["rcwa_c_nodes"]) < 40:
            notes.append("ML resonance maps can be under-sampled at small RCWA node counts. A smooth interpolation is not an accuracy test.")
    if p["grating_model"] == "multilayer" and p["rcwa_convergence_check"]:
        notes.append("ML convergence checks vary Fourier width, lateral samples and depth slices at three existing map ridge points; no optimum scan.")
    if p["polarization"] == "p":
        notes.append("p/TM: Li inverse-factorized 1D RCWA. Check Fourier and staircase convergence, especially for metallic gratings; no full-map accuracy guarantee.")
    notes.append("Clearance hatching is a warning only; total throughput does not apply a clearance cut.")
    return p, notes


def parameters_from_config(values, *, preserve_saved_geometry=False):
    values = resolve_geometry_configuration(_canonical_c_keys(values),
                                            preserve_saved_edge=preserve_saved_geometry)
    keys = {item.name for item in dataclass_fields(SX700Parameters)}
    return SX700Parameters(**{key: val for key, val in values.items() if key in keys})


def save_configuration(path, values, output_dir=None, plot_views=None, optical_view=None, cross_view=None,
                       *, calculation=None):
    parameters, _ = validate_configuration(values)
    _write_json(path, {"schema": "sx700-gui-parameters", "version": APP_VERSION,
                      "parameters": parameters,
                      "single_plot_views": _single_plot_views(plot_views),
                      "optical_constants_view": optical_constants_view_settings(optical_view),
                      "cross_section_view": cross_section_view_settings(cross_view),
                      "calculation": calculation,
                      "output_directory": str(output_dir) if output_dir else None})


def load_configuration(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError("Configuration must be a JSON object.")
    raw = doc.get("parameters", doc)
    if not isinstance(raw, dict):
        raise ValueError("The parameters entry must be a JSON object.")
    raw = dict(raw)
    # Old files describe bulk Simple calculations. Never silently relabel them.
    if "grating_simple_finite" not in raw:
        raw["grating_simple_finite"] = False
    parameters, _ = validate_configuration(raw)
    return parameters, doc.get("output_directory") if "parameters" in doc else None


RESULT_GEOMETRY_KEYS = (
    "E", "C", "alpha_deg", "beta_deg", "beta_abs_deg", "theta_deg", "theta_g_deg",
    "optical", "theta_ok", "beta_ok", "throughput_percent", "throughput_fraction",
    "mirror_grating_distance_mm", "distance_critical", "full_beam_ok", "beam_class",
)
RESULT_OPTICS_KEYS = (
    "mirror_reflectivity", "grating_efficiency", "optical_efficiency", "total_efficiency",
    "optical_percent", "total_percent", "rcwa_energy_nodes", "rcwa_c_nodes", "rcwa_eta_nodes",
)


def _material_fingerprint(p):
    """Use actual f1/f2 files and built-in densities in GUI worker cache keys."""
    elements = set()
    for material in _required_mirror_elements(p) + _required_grating_elements(p):
        elements.update(("B", "C") if _is_b4c(material) else (material,))
    manifest = []
    for element in sorted(elements):
        from beamline_workbench_v0600 import _HEAT_ATOMIC_INDEX
        shared = not p.henke_cache_dir and element in _HEAT_ATOMIC_INDEX
        if shared:
            path = "Workbench built-in Henke table"
            content = np.asarray(load_henke_table(element,p),dtype='<f8').tobytes()
        else:
            source = _henke_cache_path(element,p)
            path,content = str(source.resolve()),source.read_bytes()
        manifest.append({"element": element, "path": path,
                         "sha256": hashlib.sha256(content).hexdigest(),
                         "properties": ELEMENT_DATA.get(element, {})})
    # Only the grating needs RCWA-cache identity. Mirror-only changes do not
    # invalidate expensive grating results, but all sources are documented.
    grating_elements = set()
    for material in _required_grating_elements(p):
        grating_elements.update(("B", "C") if _is_b4c(material) else (material,))
    signature_data = [{k: v for k, v in row.items() if k != "path"}
                      for row in manifest if row["element"] in grating_elements]
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    return signature, manifest


def _array_peak(array, energies, c_values):
    z = np.asarray(array, float)
    good = np.isfinite(z)
    if not good.any():
        return {"percent": None, "energy_eV": None, "c": None}
    iy, ix = np.unravel_index(np.nanargmax(z), z.shape)
    return {"percent": float(100*z[iy, ix]), "energy_eV": float(energies[ix]), "c": float(c_values[iy])}


def reachable_energy_intervals(energies, geometry):
    """Grid intervals with a full beam and enough mirror–grating clearance."""
    available = np.any(geometry['full_beam_ok'] & ~geometry['distance_critical'],axis=0)
    transitions = np.diff(np.r_[False,available,False].astype(int))
    return [[float(energies[first]),float(energies[stop-1])]
            for first,stop in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1))]


def _reused_optics(geometry, energies, c_values, mirror=None, grating=None):
    if mirror is None:
        empty = np.full((len(c_values),len(energies)),np.nan)
        mirror, grating = empty, empty.copy()
        energy_nodes, c_nodes, eta_nodes = np.array([]), np.array([]), np.empty((0,0))
    else:
        energy_nodes, c_nodes, eta_nodes = energies,c_values,grating
    efficiency = mirror * grating
    total = efficiency * geometry['throughput_fraction']
    return dict(mirror_reflectivity=mirror,grating_efficiency=grating,optical_efficiency=efficiency,
                total_efficiency=total,optical_percent=100.*efficiency,total_percent=100.*total,
                rcwa_energy_nodes=energy_nodes,rcwa_c_nodes=c_nodes,rcwa_eta_nodes=eta_nodes)


def _incident_profile_cache(request, values):
    e,c = values['example_energy_eV'],values['example_c']
    cfg = request['config']
    signature = dict(version=3,rml=request['rml_sha256'],premirror=request['premirror'],e=e,c=c,
        settings={key:cfg.get(key) for key in ('rays_per_point','harmonics','current_mA','optics_mode',
            'grating_line_density_l_mm','front_width_mm','front_height_mm','exit_slit_height_mm')})
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    return _default_cache_root()/'incident_profiles'/f'{key}.json'


def _load_incident_profile(request, values):
    from beamline_workbench_v0600 import trace_pgm_incident_profile

    cache = _incident_profile_cache(request,values)
    e,c = values['example_energy_eV'],values['example_c']
    try:
        cached = json.loads(cache.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        cached = None
    if cached:
        cached.setdefault('aperture',request.get('aperture'))
        return cached,True
    notify = lambda message,_fraction:_emit('stage',name='Incident RML beam',detail=message)
    profile = trace_pgm_incident_profile(request,e,c,_check_calculation_cancelled,notify)
    try:
        cache.parent.mkdir(parents=True,exist_ok=True)
        _write_json(cache,profile)
    except OSError as error:
        print(f'Incident profile cache unavailable: {error}',flush=True)
    return profile,False


def _incident_opening(opening):
    return (opening['name'],opening['width_mm'],opening['height_mm']) if opening else None


def _saved_incident_beam(request, values, run_dir):
    incident = request.get('incident_profile')
    if incident is None:
        return None
    expected = (incident['rml_sha256'],incident['premirror'],values['example_energy_eV'],
                values['example_c'],_incident_opening(incident.get('aperture')))
    cache = _incident_profile_cache(incident,values)
    paths = [cache]
    if request.get('incident_from'):
        paths.append(Path(request['incident_from'])/'result.json')
    paths.extend(sorted(run_dir.parent.glob('*/result.json'),reverse=True))
    for path in dict.fromkeys(paths):
        _check_calculation_cancelled()
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):
            continue
        profile = data if path==cache else data.get('incident_profile')
        if not profile:
            continue
        actual = (profile.get('rml_sha256'),profile.get('premirror'),profile.get('energy_eV'),profile.get('c'))
        density = (data.get('parameters') or {}).get('groove_density_l_mm',values['groove_density_l_mm'])
        if actual != expected[:4] or density != values['groove_density_l_mm']:
            continue
        opening = expected[4]
        if _incident_opening(profile.get('aperture')) == opening:
            return profile
        if profile.get('aperture') is None and opening == _incident_opening(incident.get('default_aperture')):
            # Early profile files predate the aperture metadata. Verify their original inputs.
            try:
                archived = json.loads(path.with_name('request.json').read_text(encoding='utf-8'))['incident_profile']
                config = archived['config']
            except (OSError,ValueError,TypeError,KeyError):
                continue
            if (archived.get('rml_sha256') == actual[0] and 'aperture' not in archived
                    and all(key in config and config[key] is None for key in ('front_width_mm','front_height_mm'))):
                return dict(profile,aperture=incident['default_aperture'])
    return None


def _calculate_pgm_design(request, p, run_dir):
    from beamline_core.mono_design_grid import (
        apply_checked_refinement, apply_design_refinement, design_support_grid, fill_optical_support,
        interpolate_bragg_components, interpolate_components, refinement_patch_nodes, select_design_refinement,
    )
    from beamline_workbench_v0600 import _mono_design_component_maps

    grid = request['scan_grid']
    energy,c = (np.asarray(grid[key],dtype=float) for key in ('energy_eV','c'))
    geometry = geometry_arrays(energy,c,p)
    support = np.zeros(geometry['optical'].shape,bool)
    statistics = dict(level=request['grid_detail'], reused=0, evaluated=0)
    previous = request.get('refinement')
    if request['grid_detail'] == 'Precise':
        _emit('stage', name='Precise optics', detail=f'Calculate optics directly on {len(energy):,} × {len(c):,} E/c points')
        grating, mirror = _mono_design_component_maps(request, energy, c, _CALC_CANCEL_FILE, _emit)
        mirror[~geometry['optical']] = np.nan
        grating[~geometry['optical']] = np.nan
        support = np.isfinite(mirror) & np.isfinite(grating)
        if not support.any():
            raise ValueError('The RML optical solver returned no finite efficiencies on the Precise grid.')
        optics = _reused_optics(geometry, energy, c, mirror / 100., grating / 100.)
        optics['design_support'] = support
        statistics.update(evaluated=int(support.sum()), direct_optics=True, grating_sampling='direct E/c grid')
        if previous:
            statistics['refined_from'] = previous['directory']
        return energy,c,geometry,optics,statistics

    adaptive_seed = bool((request.get('energy_map') or {}).get('adaptive_grid'))
    grating_scale = HC_EV_NM*1.e-6*p.groove_density_l_mm*p.diffraction_order
    if adaptive_seed or request.get('seed_bragg_resolved'):
        statistics['bragg_interpolation'] = 'normal momentum'
        if adaptive_seed:
            statistics['grating_sampling'] = 'stored adaptive Energy Map'
        else:
            statistics['grating_sampling'] = 'reused adaptive MonoDesign'
    _emit('stage',name='PGM design optics',detail='Use stored efficiencies and sample the RML optics where needed')
    patches = (previous or {}).get('checked_patches') or []
    if previous and not request.get('rebuild_refinement'):
        saved = read_result(previous['directory'])
        old_e,old_c = saved['energies'],saved['c_values']
        fields = [saved['optics'][name] for name in ('mirror_reflectivity','grating_efficiency')]
        if saved['summary']['design_grid'].get('bragg_interpolation') or adaptive_seed:
            maps = interpolate_bragg_components(old_e,old_c,fields,energy,c,grating_scale)
            statistics['bragg_interpolation'] = 'normal momentum'
            if saved['summary']['design_grid'].get('grating_sampling'):
                statistics['grating_sampling'] = saved['summary']['design_grid']['grating_sampling']
        else:
            maps = interpolate_components(old_e,old_c,fields,energy,c)
        old_rows,old_cols = np.searchsorted(c,old_c),np.searchsorted(energy,old_e)
        old_nodes = np.ix_(old_rows,old_cols)
        support[old_nodes] = saved['optics'].get('design_support',False)
        if patches:
            maps[:, old_rows[:, None], old_cols] = fields
        statistics['reused'] = int(np.count_nonzero(geometry['optical'] & np.isfinite(maps).all(axis=0)))
    else:
        maps = np.full((2,*support.shape),np.nan)
        seed = run_dir/'workbench_optics.npz'
        if seed.is_file():
            with np.load(seed,allow_pickle=False) as data:
                fields = (data['mirror'],data['grating'])
                if 'bragg_interpolation' in statistics:
                    maps = interpolate_bragg_components(data['energy'],data['c'],fields,energy,c,grating_scale)
                else:
                    maps = interpolate_components(data['energy'],data['c'],fields,energy,c)
            statistics['reused'] = int(np.count_nonzero(geometry['optical'] & np.isfinite(maps).all(axis=0)))
        if (geometry['optical'] & ~np.isfinite(maps).all(axis=0)).any():
            e_indices,c_indices = design_support_grid(energy,c,request['grid_detail'])
            source_e,source_c = energy[e_indices],c[c_indices]
            grating,mirror,fine = _mono_design_component_maps(
                request,source_e,source_c,_CALC_CANCEL_FILE,_emit,adaptive=True)
            anchors = np.asarray((mirror,grating))/100.
            if not np.isfinite(anchors).any():
                raise ValueError('The RML optical solver returned no finite efficiencies on the selected grid.')
            rows,cols = np.ix_(c_indices,e_indices)
            valid = np.isfinite(anchors).all(axis=0)
            support[rows,cols] = valid
            if fine is None:
                estimated = interpolate_components(
                    source_e,source_c,fill_optical_support(anchors.copy()),energy,c)
            else:
                estimate_c,fine_grating,fine_mirror,counts = fine
                estimate_fields = np.asarray((fine_mirror,fine_grating))/100.
                statistics['additional_bragg_evaluations'] = counts['grating_points']-counts['base_grating_points']
                statistics['bragg_interpolation'] = 'normal momentum'
                statistics['grating_sampling'] = 'grating peak and nominal Bragg band'
                estimated = interpolate_bragg_components(source_e,estimate_c,estimate_fields,energy,c,grating_scale)
            maps = np.where(np.isfinite(maps),maps,estimated)
            maps[:,rows,cols] = np.where(valid,anchors,maps[:,rows,cols])
            statistics['evaluated'] = int(support.sum())
    if previous:
        if patches:
            targets = np.zeros_like(support)
            for rows, cols in refinement_patch_nodes(energy, c, patches):
                targets[np.ix_(rows, cols)] = True
            candidates = np.argwhere(targets & geometry['optical'] & ~support)
            positions = [tuple(node) for node in candidates[:previous['budget']]]
            statistics['checked_refinement'] = dict(regions=len(patches), calculated=0, patches=patches,
                                                    source=previous.get('patch_source', 'check'),
                                                    window=previous.get('patch_window'))
            _emit('stage', name='Refine optical regions',
                  detail=f'{len(positions)} optical positions in {len(patches)} E/c regions')
        else:
            new_nodes = None
            if not request.get('rebuild_refinement'):
                new_nodes = ~np.isin(c,old_c)[:,None] | ~np.isin(energy,old_e)[None,:]
            positions = select_design_refinement(geometry,maps,support,previous['budget'],new_nodes=new_nodes)
        if positions:
            calculated = _mono_design_component_maps(request,energy,c,_CALC_CANCEL_FILE,_emit,positions=positions)
            base_count = int(support.sum())
            if patches:
                maps,support = apply_checked_refinement(energy,c,maps,support,patches,positions,calculated)
            else:
                maps,support = apply_design_refinement(maps,support,positions,calculated)
            evaluated = int(support.sum()) - base_count
            if not evaluated and not request.get('rebuild_refinement'):
                raise ValueError('The selected refinement points returned no finite optical efficiencies.')
            statistics['evaluated'] += evaluated
            if patches:
                statistics['checked_refinement']['calculated'] = evaluated
        elif not request.get('rebuild_refinement'):
            raise ValueError('This grid has no additional optical points to refine.')
        statistics['refined_from'] = previous['directory']
    maps[:,~geometry['optical']] = np.nan
    optics = _reused_optics(geometry,energy,c,*maps)
    optics['design_support'] = support
    return energy,c,geometry,optics,statistics


def _check_design_map(request):
    from beamline_core.mono_design_grid import design_check_points, interpolate_components
    from beamline_workbench_v0600 import _mono_design_component_maps

    saved = read_result(request['check_map'])
    if (saved['summary'].get('rml') or {}).get('rml_sha256') != request['rml']['rml_sha256']:
        raise ValueError('Load the RML used to calculate the displayed map before checking it.')
    names = ('mirror_reflectivity', 'grating_efficiency')
    maps = [saved['optics'][name] for name in names]
    energy, c = saved['energies'], saved['c_values']
    points = np.asarray(design_check_points(energy, c, maps, window=request.get('check_window')))
    if not len(points):
        raise ValueError('The displayed map has no finite optical efficiencies to check.')
    check_e, check_c = np.unique(points[:, 0]), np.unique(points[:, 1])
    rows = np.searchsorted(check_c, points[:, 1])
    cols = np.searchsorted(check_e, points[:, 0])
    expected = interpolate_components(energy, c, maps, check_e, check_c)[:, rows, cols].T
    _emit('stage', name='Check map', detail=f'Compare {len(points)} positions with direct component calculations')
    calculated = _mono_design_component_maps(
        request, check_e, check_c, _CALC_CANCEL_FILE, _emit, positions=list(zip(rows, cols)))
    valid = np.isfinite(calculated).all(axis=1)
    if not valid.any():
        raise ValueError('The RML solver returned no finite values at the check points.')
    errors = 100. * np.abs(expected[valid] - calculated[valid])
    limit = 1.
    metrics = {}
    for column, name in enumerate(names):
        worst = int(np.argmax(errors[:, column]))
        e, focus = points[valid][worst]
        metrics[name] = dict(p90=float(np.quantile(errors[:, column], .9)),
                             maximum=float(errors[worst, column]), energy_eV=float(e), c=float(focus),
                             map_percent=float(100. * expected[valid][worst, column]),
                             direct_percent=float(100. * calculated[valid][worst, column]))
    flagged = [dict(energy_eV=float(e), c=float(focus), error_pp=float(error))
               for (e, focus), error in zip(points[valid], errors.max(axis=1)) if error > limit]
    return dict(sampled=int(valid.sum()), requested=len(points), limit=limit, metrics=metrics,
                above_limit=len(flagged), flagged=flagged, check_window=request.get('check_window'))


def run_worker(request_file):
    """Private child-process entry point. No Tk or GUI widgets are created."""
    global _MATERIAL_DATA_SIGNATURE, _CALC_CANCEL_FILE
    started = time.perf_counter()
    run_dir = Path(request_file).resolve().parent
    _CALC_CANCEL_FILE = str(run_dir / "cancel.requested")
    try:
        request = json.loads(Path(request_file).read_text(encoding="utf-8"))
        _check_calculation_cancelled()
        if request.get('check_map'):
            report = _check_design_map(request)
            _check_calculation_cancelled()
            _write_json(run_dir / 'map_check.json', report)
            _emit('done', directory=str(run_dir), elapsed=time.perf_counter() - started)
            return 0
        values, notes = validate_configuration(request["parameters"])
        if values["henke_cache_dir"]:
            values["henke_cache_dir"] = str(Path(values["henke_cache_dir"]).expanduser().resolve())
        p = parameters_from_config(values)
        optics_source = request.get('optics_source','Design model')
        unified = optics_source == 'PGM design'
        profile = None
        if unified and request.get('refinement'):
            previous_summary = Path(request['refinement']['directory'])/'result.json'
            profile = json.loads(previous_summary.read_text(encoding='utf-8')).get('incident_profile')
            reused = True
        elif request.get('incident_profile'):
            if unified:
                _emit('stage',name='Incident beam',detail='Look for a saved profile at the reference point')
                profile,reused = _saved_incident_beam(request,values,run_dir),True
                if profile is None and request.get('trace_incident'):
                    _emit('stage',name='Incident beam',detail='Trace a single setting before the premirror')
                    profile,reused = _load_incident_profile(request['incident_profile'],values)
                if profile is None:
                    notes.append(f"No saved RML profile at {values['example_energy_eV']:g} eV, "
                                 f"c={values['example_c']:g} with the current aperture. "
                                 f"Uniform beam height {p.beam_height_mm:g} mm used.")
            else:
                _emit('stage',name='Incident RML beam',detail='Trace and project the beam before the premirror')
                profile,reused = _load_incident_profile(request['incident_profile'],values)
        if profile:
            p.incident_profile = profile
            p.beam_height_mm = 2.*max(abs(profile['y_mm'][0]),abs(profile['y_mm'][-1]))
            notes.append(f"Incident RML profile at {profile['energy_eV']:g} eV, c={profile['c']:g} before "
                         f"{profile['premirror']}: height {profile['height_mm']:.4g} mm, width {profile['width_mm']:.4g} mm. "
                         f"Central 99%: height {profile['height_99_mm']:.4g} mm, width {profile['width_99_mm']:.4g} mm. "
                         +( 'Cached profile. ' if reused else '')+
                         f"{profile['effective_rays']:.0f} effective weighted rays. "
                         'The photon-weighted vertical profile is used for clipping across this design grid.')
            opening = profile.get('aperture')
            if opening:
                notes.append(f"Entrance aperture {opening['name']}: {opening['width_mm']:g} × {opening['height_mm']:g} mm (width × height).")
        if optics_source not in ('Design model','Geometry only','Energy Map','RML optics','PGM design'):
            raise ValueError('Unknown MonoDesign calculation mode.')
        shared = optics_source == 'Energy Map'
        design = optics_source == 'Design model'
        print(SCRIPT_VERSION, flush=True)
        print(f"{optics_source} · {p.groove_density_l_mm:g} l/mm · order {p.diffraction_order} · "
              f"{p.energy_min_eV:g}–{p.energy_max_eV:g} eV", flush=True)
        if not design:
            notes = [note for note in notes if not note.startswith(('Simple grating:', 'ML resonance',
                                                                    'Adaptive seed', 'p/TM:', 's/TE:'))]
        for note in notes:
            print('NOTE: ' + note, flush=True)
        if design:
            if p.normalized_mirror_model == "simple":
                stack = " -> ".join(f"{mat} ({d:g} nm)" for mat, d in _mirror_simple_layers(p))
                print(f"MIRROR (vacuum to substrate): Vacuum -> {stack} -> {p.mirror_substrate} (semi-infinite)", flush=True)
            else:
                print(f"MIRROR ML (vacuum to substrate): [{p.mirror_ml_material1} ({p.mirror_ml_thickness1_nm:g} nm) / "
                      f"{p.mirror_ml_material2} ({p.mirror_ml_thickness2_nm:g} nm)] x {p.mirror_ml_periods} -> {p.mirror_substrate}", flush=True)
            if p.normalized_grating_model == "multilayer":
                print(f"GRATING ML (vacuum to substrate): [{p.grating_ml_material2} ({p.grating_ml_thickness2_nm:g} nm) / "
                      f"{p.grating_ml_material1} ({p.grating_ml_thickness1_nm:g} nm)] x {p.grating_ml_periods} -> {p.grating_substrate}", flush=True)
                print("ML solver: two-facet RCWA, finite repeated bilayers, vacuum-to-substrate interfaces; polarization-specific cache.", flush=True)
            elif p.grating_simple_finite:
                print(f"GRATING SIMPLE FINITE: Vacuum -> {p.grating_coating} ({p.grating_layer1_thickness_nm:g} nm) -> {p.grating_substrate}. Thickness is active.", flush=True)
            else:
                print(f"GRATING SIMPLE BULK: semi-infinite {p.grating_coating}; semi-infinite coating model.", flush=True)
        material_manifest = []
        if design:
            _emit("stage", name="Material data", detail="Loading Henke / CXRO tables")
            _HENKE_MEMORY_CACHE.clear()
            mt = _load_required_tables(_required_mirror_elements(p), p)
            gt = _load_required_tables(_required_grating_elements(p), p)
            bounds = [values["energy_min_eV"], values["energy_max_eV"], values["example_energy_eV"]]
            for material, table in {**mt, **gt}.items():
                _material_n(material, np.array(bounds), p, table=table)
            _MATERIAL_DATA_SIGNATURE, material_manifest = _material_fingerprint(p)
        _emit("stage", name="Geometry", detail=f"{p.n_energy} energies x {p.n_c} c")
        grid_statistics = None
        if unified:
            energies,c_values,geom,optics,grid_statistics = _calculate_pgm_design(request,p,run_dir)
        elif shared:
            with np.load(run_dir/'workbench_optics.npz',allow_pickle=False) as data:
                energies,c_values,mirror,grating = (data[key].copy() for key in ('energy','c','mirror','grating'))
            geom = geometry_arrays(energies,c_values,p)
            _emit('stage',name='Reuse optical data',detail='Use the stored Workbench optical values')
            optics = _reused_optics(geom,energies,c_values,mirror,grating)
        else:
            grid = request.get('scan_grid')
            if grid is None:
                energies,c_values,geom = calculate_working_range(p)
            else:
                energies,c_values = (np.asarray(grid[key],dtype=float) for key in ('energy_eV','c'))
                geom = geometry_arrays(energies,c_values,p)
            if design:
                _emit("stage", name="Optical calculation", detail="Mirror Fresnel/Parratt + adaptive grating RCWA")
                optics = calculate_optical_efficiency(p, energies, c_values, geom,
                                                      mirror_tables=mt,grating_tables=gt)
            elif optics_source == 'RML optics':
                from beamline_workbench_v0600 import _mono_design_component_maps

                _emit('stage',name='RML optics',detail='Use the Energy Maps solver for the active RML coatings')
                grating,mirror = _mono_design_component_maps(request,energies,c_values,_CALC_CANCEL_FILE,_emit)
                optics = _reused_optics(geom,energies,c_values,mirror/100.,grating/100.)
            else:
                optics = _reused_optics(geom,energies,c_values)
        _check_calculation_cancelled()
        _emit("stage", name="Diagnostics", detail="Side-view state and mechanical clearance")
        example_geom = geometry_for_state(values["example_energy_eV"], values["example_c"], p)
        example_optics = (optical_for_state(values["example_energy_eV"], values["example_c"], p,
                                           mirror_tables=mt,grating_tables=gt) if design else None)
        touch_diff = calculate_touch_diff_deg(p)
        for key in ("mirror_reflectivity", "grating_efficiency", "optical_efficiency", "total_efficiency"):
            arr = np.asarray(optics[key])
            if arr.shape != (len(c_values), len(energies)) or np.isinf(arr).any() or (design and not np.isfinite(arr).all()):
                raise ArithmeticError(f"Invalid shape or non-finite values in {key}.")
        _check_calculation_cancelled()
        _emit("stage", name="Save result", detail="Writing reproducible result files")
        arrays = {"energies": energies, "c_values": c_values}
        arrays.update({"geom__"+k: geom[k] for k in RESULT_GEOMETRY_KEYS})
        arrays.update({"opt__"+k: optics[k] for k in RESULT_OPTICS_KEYS})
        if unified:
            arrays['opt__design_support'] = optics['design_support']
        _atomic_npz(run_dir / "results.npz", **arrays)
        summary = {
            "schema": "sx700-gui-result", "version": APP_VERSION,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "parameters": values, "notes": notes,
            "grating_solver": optics_source if not design else ("ml-two-facet" if p.normalized_grating_model == "multilayer"
                               else "simple-finite" if p.grating_simple_finite else "simple-bulk"),
            "polarization_solver": ("TE" if p.polarization == "s" else "TM-Li-inverse") if design else
                                   ("s/p mean from Workbench" if shared or unified or optics_source == 'RML optics' else None),
            "optics_source": optics_source,
            "rml": request.get('rml'),
            "energy_map": request.get('energy_map'),
            "design_grid": grid_statistics,
            "incident_profile": profile,
            "reachable_energy_intervals_eV": reachable_energy_intervals(energies,geom),
            "elapsed_seconds": time.perf_counter() - started,
            "touch_diff_deg": touch_diff,
            "example_geometry": example_geom, "example_optics": example_optics,
            "peaks": {k: _array_peak(optics[k], energies, c_values) for k in
                      ("mirror_reflectivity", "grating_efficiency", "optical_efficiency", "total_efficiency")},
            "rcwa_nodes": [len(optics["rcwa_energy_nodes"]), len(optics["rcwa_c_nodes"])],
            "rcwa_timing": optics.get("rcwa_timing", {}),
            "execution": optics.get("rcwa_execution", {}),
            "convergence": optics.get("rcwa_convergence"),
            "materials": material_manifest,
        }
        if summary['rml']:
            rml = summary['rml']
            source_metadata = dict(rml_sha256=rml['rml_sha256'])
            attach_result_rml(source_metadata,rml['path'])
            if 'rml_snapshot' in source_metadata:
                summary['rml_snapshot'] = source_metadata['rml_snapshot']
        _write_json(run_dir / "result.json", summary)
        print(f"Result saved: {run_dir}", flush=True)
        _emit("done", directory=str(run_dir), elapsed=summary["elapsed_seconds"])
        return 0
    except CalculationCancelled as exc:
        print(str(exc), flush=True)
        _emit("cancelled", message=str(exc))
        return 2
    except Exception as exc:
        report = traceback.format_exc()
        print(report, file=sys.stderr, flush=True)
        try:
            _write_json(run_dir / "error.json", {"message": str(exc), "traceback": report})
        except OSError:
            pass
        _emit("error", message=str(exc))
        return 1


def read_result(directory):
    directory = Path(directory).resolve()
    summary = _canonical_c_keys(json.loads((directory / "result.json").read_text(encoding="utf-8")))
    if summary.get("schema") != "sx700-gui-result":
        raise ValueError("This directory is not a PGM Workbench result.")
    raw = dict(summary["parameters"])
    raw.setdefault("grating_simple_finite", False)
    values, _ = validate_configuration(raw, preserve_saved_geometry=True)
    if (values["grating_model"] == "multilayer" and
            str(summary.get("version", "16.0")).startswith(("16.0", "16.1"))):
        summary["notes"] = list(summary.get("notes", [])) + [
            "WARNING: this old saved ML result may use a superseded geometry or cache. Recalculate with this Workbench; opening a saved result does not change its arrays."]
    with np.load(directory / "results.npz", allow_pickle=False) as archive:
        energies = archive["energies"].copy()
        c_values = archive["c_values"].copy()
        geom = {k: archive["geom__"+k].copy() for k in RESULT_GEOMETRY_KEYS}
        optics = {}
        for key in RESULT_OPTICS_KEYS:
            archive_key = "opt__" + key
            if archive_key not in archive.files and key == "rcwa_c_nodes":
                archive_key = "opt__rcwa_cff_nodes"  # v16.0-v16.2 archive
            optics[key] = archive[archive_key].copy()
        if 'opt__design_support' in archive:
            optics['design_support'] = archive['opt__design_support'].copy()
    if energies.ndim != 1 or c_values.ndim != 1 or not np.all(np.diff(energies) > 0) or not np.all(np.diff(c_values) > 0):
        raise ValueError("Result axes must be strictly increasing one-dimensional arrays.")
    expected = (len(c_values), len(energies))
    for key in ("mirror_reflectivity", "grating_efficiency", "optical_efficiency", "total_efficiency"):
        has_design_optics = summary.get('optics_source','Design model') == 'Design model'
        if optics[key].shape != expected or np.isinf(optics[key]).any() or (has_design_optics and not np.isfinite(optics[key]).all()):
            raise ValueError(f"Result array {key} is invalid.")
    p = parameters_from_config(values,preserve_saved_geometry=True)
    profile = summary.get('incident_profile')
    if profile:
        p.incident_profile = profile
        p.beam_height_mm = 2.*max(abs(profile['y_mm'][0]),abs(profile['y_mm'][-1]))
    return {"directory": directory, "summary": summary, "parameters": values,
            "p": p, "energies": energies, "c_values": c_values,
            "geometry": geom, "optics": optics}

# Tk is imported only for desktop use, not by the numerical worker.
if not {"--worker", "--pgm-worker"}.intersection(sys.argv) and os.environ.get("SX700_POOL_WORKER") != "1":
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
    except ImportError:
        tk = None
        ttk = None
else:
    tk = None
    ttk = None


def _tooltip_position(px, py, width, height, bounds, gap=14, margin=8):
    """Choose a stationary, cursor-adjacent position inside a monitor work area."""
    left, top, right, bottom = map(int, bounds)
    width, height = int(width), int(height)
    x, y = int(px) + gap, int(py) + gap
    if x + width > right - margin:
        x = int(px) - width - gap
    if y + height > bottom - margin:
        y = int(py) - height - gap
    x = max(left + margin, min(x, max(left + margin, right - width - margin)))
    y = max(top + margin, min(y, max(top + margin, bottom - height - margin)))
    return x, y


def _tooltip_work_area(widget, px, py):
    """Use the pointer's Windows monitor, or Tk's virtual screen as fallback."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            class MonitorInfo(ctypes.Structure):
                _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                            ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]
            user32 = ctypes.windll.user32
            user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
            user32.MonitorFromPoint.restype = wintypes.HANDLE
            user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
            user32.GetMonitorInfoW.restype = wintypes.BOOL
            monitor = user32.MonitorFromPoint(wintypes.POINT(int(px), int(py)), 2)
            info = MonitorInfo()
            info.cbSize = ctypes.sizeof(info)
            if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
                r = info.rcWork
                return r.left, r.top, r.right, r.bottom
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    left, top = widget.winfo_vrootx(), widget.winfo_vrooty()
    width = widget.winfo_vrootwidth() or widget.winfo_screenwidth()
    height = widget.winfo_vrootheight() or widget.winfo_screenheight()
    return left, top, left + width, top + height


class ToolTip:
    """Question-mark help, anchored at the current pointer rather than the field."""
    DELAY_MS = 350

    def __init__(self, widget, text):
        self.widget, self.text = widget, text
        self.job = None
        self.window = None
        self.keyboard_trigger = False
        widget.bind("<Enter>", self.schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")
        widget.bind("<Unmap>", self.hide, add="+")

    def schedule(self, event=None):
        self.hide()
        self.keyboard_trigger = (event is not None and
                                 str(getattr(event, "type", "")) == "9")
        self.job = self.widget.after(self.DELAY_MS, self.show)

    def show(self):
        self.hide()
        if not self.widget.winfo_exists() or not self.widget.winfo_viewable():
            return
        px, py = self.widget.winfo_pointerxy()
        # Keyboard focus is useful too: when the pointer is elsewhere, anchor
        # to the focused question mark instead of an unrelated screen position.
        if self.keyboard_trigger and not (
                self.widget.winfo_rootx() <= px < self.widget.winfo_rootx()+self.widget.winfo_width()
                and self.widget.winfo_rooty() <= py < self.widget.winfo_rooty()+self.widget.winfo_height()):
            px = self.widget.winfo_rootx() + self.widget.winfo_width()//2
            py = self.widget.winfo_rooty() + self.widget.winfo_height()//2
        bounds = _tooltip_work_area(self.widget, px, py)
        self.window = tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.withdraw()
        wrap = max(160, min(390, bounds[2]-bounds[0]-48))
        tk.Label(tip, text=self.text, justify="left", wraplength=wrap, padx=12, pady=10,
                 background="#15283e", foreground="white", font=("Segoe UI", 9)).pack()
        tip.update_idletasks()
        x, y = _tooltip_position(px, py, tip.winfo_reqwidth(), tip.winfo_reqheight(), bounds)
        # The explicit '+' also handles absolute coordinates on a monitor to
        # the left of the main screen (Tk accepts '+-120' for that location).
        tip.wm_geometry(f"+{x}+{y}")
        tip.deiconify()
        tip.lift()
        tip.bind("<Escape>", self.hide)
        # Deliberately no motion binding: the help remains still while reading.

    def hide(self, _event=None):
        if self.job is not None:
            try:
                self.widget.after_cancel(self.job)
            except Exception:
                pass
            self.job = None
        if self.window is not None:
            window, self.window = self.window, None
            try:
                window.destroy()
            except Exception:
                pass


class ScrollPage(ttk.Frame if ttk is not None else object):
    """A form page whose wheel handling never captures plot navigation."""
    def __init__(self, parent, *, compact=False):
        super().__init__(parent, style="Mono.Card.TFrame")
        self.canvas = tk.Canvas(self, background="#ffffff", borderwidth=0, highlightthickness=0)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        padding = (12,6,9,10) if compact else (14,14,10,20)
        self.body = ttk.Frame(self.canvas, padding=padding, style="Mono.Card.TFrame")
        self.window_id = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.window_id, width=e.width))
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind_all(event, self.on_wheel, add="+")

    def on_wheel(self, event):
        # Tk creates Combobox popdowns in Tcl, not as Python children. Events
        # from such widgets can contain a Tcl path string in event.widget.
        # Leave their wheel events to Tk; do not scroll the form behind them.
        event_widget = getattr(event, "widget", None)
        if isinstance(event_widget, (str, ttk.Combobox)):
            return None
        try:
            if not self.winfo_viewable():
                return None
            target = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            # Older Tkinter versions raise KeyError('popdown') while converting
            # a Tcl-only window path; TclError also covers closing windows.
            # Returning None preserves the native popup/listbox bindings.
            return None
        if target is None or isinstance(target, ttk.Combobox):
            return None
        is_inside = False
        while target is not None:
            if target == self:
                is_inside = True
                break
            target = getattr(target, "master", None)
        if not is_inside or self.canvas.yview() == (0.0, 1.0):
            return None
        if getattr(event, "num", None) == 4:
            amount = -3
        elif getattr(event, "num", None) == 5:
            amount = 3
        else:
            delta = getattr(event, "delta", 0)
            amount = -int(delta/120) if abs(delta) >= 120 else -int(delta)
        self.canvas.yview_scroll(amount, "units")
        return "break"


# Quantities shown by the five E/c maps, all in percent.
# Keep plotting, toolbar XYZ and the detailed cursor readout consistent.
MAP_READOUT_FIELDS = {
    1: ("geometry", "throughput_percent", 1.0, "Geometry", "Geometric throughput"),
    2: ("optics", "mirror_reflectivity", 100.0, "Mirror R", "Mirror reflectivity"),
    3: ("optics", "grating_efficiency", 100.0, "Grating eta", "Grating efficiency"),
    4: ("optics", "optical_percent", 1.0, "R x eta", "Mirror x grating"),
    5: ("optics", "total_percent", 1.0, "Total", "Mirror x grating x geometry"),
}


def map_point_readout(result, panel_index, x, y):
    """Return the nearest stored grid value, not a new/interpolated RCWA solve."""
    if result is None or panel_index not in MAP_READOUT_FIELDS or x is None or y is None:
        return None
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    e, c = result["energies"], result["c_values"]
    if not (e[0] <= x <= e[-1] and c[0] <= y <= c[-1]):
        return None

    def nearest(axis, value):
        i = int(np.searchsorted(axis, value))
        if i <= 0:
            return 0
        if i >= len(axis):
            return len(axis)-1
        return i-1 if value-axis[i-1] <= axis[i]-value else i

    ix, iy = nearest(e, x), nearest(c, y)
    section, field_name, scale, short_name, title = MAP_READOUT_FIELDS[panel_index]
    value = float(result[section][field_name][iy, ix]) * scale
    geom = result["geometry"]
    angle_masked = (panel_index == 5 and bool(geom["optical"][iy, ix])
                    and not (bool(geom["theta_ok"][iy, ix]) and bool(geom["beta_ok"][iy, ix])))
    return {"energy_eV": float(e[ix]), "c": float(c[iy]), "value": value,
            "unit": "%", "short_name": short_name, "title": title,
            "clearance_mm": float(geom["mirror_grating_distance_mm"][iy, ix]),
            "angle_masked": angle_masked, "ix": ix, "iy": iy}


def format_map_coordinates(result, panel_index, x, y):
    """Matplotlib toolbar coordinates with the actual Z quantity and units."""
    point = map_point_readout(result, panel_index, x, y)
    if point is None:
        return "Outside the calculated grid"
    value = f"{point['value']:.4f}" if np.isfinite(point["value"]) else "n/a"
    blocked = " [angle limit]" if point["angle_masked"] else ""
    return (f"E={point['energy_eV']:.3f} eV | c={point['c']:.4f} | "
            f"Z={value}% [{point['short_name']}; grid]{blocked}")


SINGLE_PLOT_DEFAULT_SCALES = {"x": "linear", "y": "log", "z": "power"}
SINGLE_PLOT_SCALE_CHOICES = {"x": ("linear", "log"), "y": ("linear", "log"),
                             "z": ("linear", "power", "log")}


def _normalise_plot_scales(scales=None):
    result = dict(SINGLE_PLOT_DEFAULT_SCALES)
    if scales is not None:
        for key, value in scales.items():
            if key not in SINGLE_PLOT_SCALE_CHOICES or value not in SINGLE_PLOT_SCALE_CHOICES[key]:
                raise ValueError(f"Invalid plot scale: {key}={value!r}")
            result[key] = value
    return result


def _single_plot_views(document=None):
    """Independent view state per map; the side view is always linear."""
    result = {index: dict(SINGLE_PLOT_DEFAULT_SCALES) for index in MAP_READOUT_FIELDS}
    if document is None:
        return result
    if not isinstance(document, dict):
        raise ValueError("single_plot_views must be an object.")
    for key, scales in document.items():
        index = int(key)
        if index not in result:
            raise ValueError("Plot view state is supported only for maps 1 to 5.")
        result[index] = _normalise_plot_scales(scales)
    return result


def _map_color_data(values, scale, geometry=False, *, cmap=None):
    """Return a display copy and normalization, never floor zeros to epsilon."""
    values = np.array(values, dtype=float, copy=True)
    vmax = 100.0 if geometry else _actual_percent_max(values)
    cmap = (plt.get_cmap("turbo") if cmap is None else cmap).copy()
    cmap.set_bad("#d6dce3")
    if scale == "log":
        positive = values[np.isfinite(values) & (values > 0)]
        display = np.ma.masked_where(~np.isfinite(values) | (values <= 0), values)
        if positive.size == 0:
            # A valid placeholder normalization keeps switching robust; no
            # artificial positive values or colorbar ticks are displayed.
            norm = LogNorm(vmin=vmax * 1e-6, vmax=vmax)
            note = "No positive Z values; log color scale has no data."
        else:
            vmin = float(np.min(positive))
            if vmin >= vmax:
                vmin = vmax / 10.0
            norm = LogNorm(vmin=vmin, vmax=vmax)
            note = "Grey: Z = 0 (excluded from log color scale)." if np.any(values == 0) else ""
            if np.any(~np.isfinite(values) | (values < 0)):
                note = "Grey: non-positive or invalid Z (not logarithmically representable)."
        return display, norm, cmap, note, positive.size > 0
    display = np.ma.masked_invalid(np.clip(values, 0.0, vmax))
    norm = (PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax) if scale == "power"
            else Normalize(vmin=0.0, vmax=vmax))
    return display, norm, cmap, "", True


def _apply_single_map_scales(ax, mesh, colorbar, values, energies, c_values, scales, geometry=False, *, cmap=None):
    """Apply independent X/Y/Z display scales with unchanged physical arrays."""
    scales = _normalise_plot_scales(scales)
    for scale, axis, name in ((scales["x"], energies, "Energy"), (scales["y"], c_values, "c")):
        if scale == "log" and (not np.isfinite(axis).all() or np.any(np.asarray(axis) <= 0)):
            raise ValueError(f"{name} logarithmic scale requires strictly positive finite coordinates.")
    ax.set_xscale(scales["x"])
    ax.set_yscale(scales["y"])
    ax.set_xlim(float(energies[0]), float(energies[-1]))
    ax.set_ylim(float(c_values[0]), float(c_values[-1]))
    if scales["x"] == "log":
        if float(energies[-1])/float(energies[0]) < 1e4:
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=15))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if scales["y"] == "linear":
        ax.yaxis.set_major_locator(MaxNLocator(nbins=10))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        _label_log_c_axis(ax,float(c_values[0]),float(c_values[-1]))
    display, norm, cmap, note, has_positive = _map_color_data(values, scales["z"], geometry, cmap=cmap)
    mesh.set_cmap(cmap)
    mesh.set_array(display)
    mesh.set_norm(norm)
    colorbar.update_normal(mesh)
    if scales["z"] == "log":
        if has_positive:
            # A short explicit set of logarithmically spaced tick values avoids
            # duplicate labels on narrow ranges and labels outside the limits.
            ticks = np.geomspace(norm.vmin, norm.vmax, 5)
            colorbar.set_ticks(ticks)
            colorbar.formatter = FuncFormatter(lambda value, pos: f"{value:.3g}")
            colorbar.update_ticks()
            colorbar.ax.minorticks_off()
        else:
            colorbar.set_ticks([])
    else:
        if geometry:
            ticks = np.arange(0.0, 100.1, 20.0)
        else:
            step = 2.0 if norm.vmax <= 10 else 5.0 if norm.vmax <= 25 else 10.0 if norm.vmax <= 50 else 20.0
            ticks = np.unique(np.append(np.arange(0.0, norm.vmax, step), norm.vmax))
        colorbar.set_ticks(ticks)
        colorbar.formatter = FuncFormatter(lambda value, pos: f"{value:.4g}")
        colorbar.update_ticks()
        colorbar.ax.minorticks_off()
    if note:
        ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, zorder=12,
                bbox=dict(facecolor="white", edgecolor="0.65", alpha=0.93, boxstyle="round,pad=0.3"))
    _add_white_grid(ax)
    return note


# =====================================================================
# Live geometry preview. No material tables or RCWA calls below.
# The established geometry_arrays/geometry_for_state functions are unchanged.
# =====================================================================
SIDEVIEW_GEOMETRY_KEYS = tuple(spec[0] for spec in PARAMETER_GROUPS["PGM"]) + tuple(GEOMETRY_AUTO_FIELDS.values())
SIDEVIEW_MIN_ENERGY_EV = 30.
SIDEVIEW_INPUT_KEYS = SIDEVIEW_GEOMETRY_KEYS + (
    "energy_min_eV", "energy_max_eV", "c_min", "c_max",
    "example_energy_eV", "example_c",
)
RML_GEOMETRY_KEYS = frozenset(('groove_density_l_mm','diffraction_order'))


def sideview_parameters_from_inputs(raw):
    """Validate geometry only, so a preview needs neither optics nor a Calc run."""
    raw = resolve_geometry_configuration(_canonical_c_keys(raw))
    values = dict(DEFAULT_PARAMETERS)
    for key in SIDEVIEW_INPUT_KEYS:
        values[key] = _parse_parameter(key, raw.get(key, values[key]))
    errors = []
    for key in ("energy_min_eV", "energy_max_eV", "example_energy_eV",
                "groove_density_l_mm", "mirror_length_mm", "grating_length_mm", "optic_dx_mm"):
        if values[key] <= 0:
            errors.append(f"{PARAMETER_SPECS[key][1]} must be > 0.")
    if values["energy_min_eV"] >= values["energy_max_eV"]:
        errors.append("Energy minimum must be below maximum.")
    if not 1.0 < values["c_min"] < values["c_max"]:
        errors.append("Require 1 < c minimum < c maximum.")
    if values["example_c"] <= 1:
        errors.append("Side-view c must be > 1.")
    if values["diffraction_order"] < 1:
        errors.append("Diffraction order must be a positive integer.")
    for key in ("beam_height_mm", "edge_margin_mm", "crit_distance"):
        if values[key] < 0:
            errors.append(f"{PARAMETER_SPECS[key][1]} cannot be negative.")
    if 2 * values["edge_margin_mm"] >= min(values["mirror_length_mm"], values["grating_length_mm"]):
        errors.append("Twice the edge margin must be smaller than both optic lengths.")
    for name in ("theta", "beta"):
        if not 0 < values[name+"_min_deg"] < values[name+"_max_deg"] <= 90:
            errors.append(f"{name} limits must satisfy 0 < min < max <= 90 deg (normal angles).")
    if errors:
        raise ValueError(" ".join(errors))
    return parameters_from_config(values), values


def _closest_segment_points(a, b, c, d):
    """Return the true closest endpoints on two finite 2-D optical segments."""
    a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d))
    r, s, w = b-a, d-c, c-a
    cross = float(_cross2(*r, *s))
    if abs(cross) > 1e-14:
        t = float(_cross2(*w, *s) / cross)
        u = float(_cross2(*w, *r) / cross)
        if 0 <= t <= 1 and 0 <= u <= 1:
            point = a + t*r
            return point, point.copy()

    def project(point, start, end):
        v = end-start
        length2 = float(v@v)
        return start + np.clip(float((point-start)@v)/length2, 0, 1)*v if length2 > 0 else start.copy()

    candidates = [(a, project(a, c, d)), (b, project(b, c, d)),
                  (project(c, a, b), c), (project(d, a, b), d)]
    return min(candidates, key=lambda pair: float(np.sum((pair[0]-pair[1])**2)))


def _sideview_ray_positions(y, state):
    """Affine input-height mapping, using exactly the existing SX700 equations."""
    y = np.asarray(y, float)
    D, um, ug, rd = (state[k] for k in ("mirror_down", "mirror_unit", "grating_unit", "reflected_direction"))
    sm = (y-D[1])/um[1]
    xm = D[0]+sm*um[0]
    t = -_cross2(xm, y, *ug)/_cross2(*rd, *ug)
    xg, yg = xm+t*rd[0], y+t*rd[1]
    sg = xg*ug[0]+yg*ug[1]
    return sm, np.stack((xm,y), axis=-1), t, sg, np.stack((xg,yg), axis=-1)


def _sideview_ray_class(sm, t, sg, p):
    """First loss in the M -> G sequence, not a product of independent apertures."""
    if sm < 0 or sm > p.mirror_length_mm:
        return "mirror_miss"
    if sm < p.edge_margin_mm or sm > p.mirror_length_mm-p.edge_margin_mm:
        return "mirror_margin"
    if t <= 0:
        return "sequence"
    if abs(sg) > 0.5*p.grating_length_mm:
        return "grating_miss"
    if abs(sg) > 0.5*p.grating_length_mm-p.edge_margin_mm:
        return "grating_margin"
    return "pass"


def live_sideview_state(energy_eV, c, p, *, zero_order_theta=None):
    """Exact uniform-beam clipping partition and clearance, independent of RCWA.

    The aperture partition is analytic: break the incident height interval at
    every physical/usable optic edge and at the forward-propagation boundary.
    Each open interval has one loss category. Rendering samples are NOT used
    to compute percentages. Clearance remains a separate warning, not a cut.
    """
    E, cv = float(energy_eV), float(c)
    base = {"energy_eV": E, "c": cv, "physical": False,
            "zero_order": cv == 1., "collision": False, "angle_warnings": [], "partitions": []}
    if not np.isfinite(E) or not np.isfinite(cv) or E <= 0 or cv < 1:
        return {**base, "message": "Enter E > 0 and c ≥ 1."}
    if base["zero_order"] and (zero_order_theta is None or not 0 < zero_order_theta < np.pi/2):
        return {**base, "message": "Zero order needs a physical reference point to set the premirror angle."}
    g = geometry_for_state(E, cv, p, zero_order_theta=zero_order_theta)
    if g is None:
        return {**base, "message": "No physical solution of the grating equation."}
    theta, beta = np.deg2rad([g["theta_deg"], g["beta_deg"]])
    dx, dy, ux, uy = _mirror_geometry_from_theta(theta, p)
    D = np.array([dx, dy], float)
    um = np.array([ux, uy], float)
    ug = np.array([-np.sin(beta), np.cos(beta)], float)
    rd = np.array([np.cos(np.pi-2*theta), np.sin(np.pi-2*theta)])
    if abs(um[1]) < 1e-14 or abs(_cross2(*rd, *ug)) < 1e-14:
        return {**base, "message": "No finite ray intersection at this limiting grazing angle."}
    M = np.stack((D, D+p.mirror_length_mm*um))
    G = np.stack((-0.5*p.grating_length_mm*ug, 0.5*p.grating_length_mm*ug))
    cp, cq = _closest_segment_points(M[0], M[1], G[0], G[1])
    distance = float(_segment_to_segment_distance_2d(*M[0], *M[1], *G[0], *G[1]))
    warnings_ = []
    for label, value, lower, upper in (
            ("Theta", g["theta_deg"], p.theta_min_deg, p.theta_max_deg),
            ("|Beta|", g["beta_abs_deg"], p.beta_min_deg, p.beta_max_deg)):
        if value < lower:
            warnings_.append(f"{label} {value:.3f} deg < min {lower:g} deg")
        if value > upper:
            warnings_.append(f"{label} {value:.3f} deg > max {upper:g} deg")
    state = {**base, **g, "physical": True, "mirror_down": D,
             "mirror_unit": um, "grating_unit": ug, "reflected_direction": rd,
             "mirror_segment": M, "grating_segment": G,
             "mirror_active": np.stack((D+p.edge_margin_mm*um, D+(p.mirror_length_mm-p.edge_margin_mm)*um)),
             "grating_active": G+np.array([1,-1])[:,None]*p.edge_margin_mm*ug,
             "clearance_mm": distance, "clearance_points": np.stack((cp,cq)),
             "collision": bool(distance < float(p.crit_distance)),
             "angle_warnings": warnings_, "message": ""}
    y0 = -float(p.beam_offset_mm)
    height = float(p.beam_height_mm)
    lo, hi = y0-height/2, y0+height/2
    fractions = dict.fromkeys(("pass", "mirror_miss", "mirror_margin", "grating_miss", "grating_margin", "sequence"), 0.0)
    if height > 0:
        # Affine coefficients from the same three-ray construction used in
        # geometry_arrays; intersections are exact for a uniform input beam.
        sm, _, t, sg, _ = _sideview_ray_positions(np.array([lo,hi]), state)
        breaks = [lo,hi]
        for vals, edges in ((sm,(0.,p.edge_margin_mm,p.mirror_length_mm-p.edge_margin_mm,p.mirror_length_mm)),
                            (sg,(-p.grating_length_mm/2,-p.grating_length_mm/2+p.edge_margin_mm,
                                  p.grating_length_mm/2-p.edge_margin_mm,p.grating_length_mm/2)),
                            (t,(0.,))):
            delta = float(vals[1]-vals[0])
            if abs(delta) > 1e-14:
                for edge in edges:
                    y = lo+(edge-vals[0])*height/delta
                    if lo < y < hi:
                        breaks.append(float(y))
        breaks = sorted(set(breaks))
        partitions = []
        for yl, yh in zip(breaks[:-1],breaks[1:]):
            sm, _, t, sg, _ = _sideview_ray_positions(0.5*(yl+yh), state)
            category = _sideview_ray_class(float(sm), float(t), float(sg), p)
            partitions.append((yl,yh,category))
            fractions[category] += (yh-yl)/height
    else:
        sm, _, t, sg, _ = _sideview_ray_positions(y0,state)
        category = _sideview_ray_class(float(sm),float(t),float(sg),p)
        fractions[category] = 1.
        partitions = [(y0,y0,category)]
    state["partitions"] = partitions
    state["fractions"] = fractions
    state["aperture_percent"] = 100*fractions["pass"]
    state["mirror_loss_percent"] = 100*(fractions["mirror_miss"]+fractions["mirror_margin"])
    state["grating_loss_percent"] = 100*(fractions["grating_miss"]+fractions["grating_margin"])
    state["sequence_loss_percent"] = 100*fractions["sequence"]
    state["angle_loss_percent"] = state["aperture_percent"] if warnings_ else 0.
    state["loss_percent"] = 100-state["throughput_percent"]
    # Exact original output (angles included); no implicit clearance cut.
    state["mechanically_allowed"] = not state["collision"] and not warnings_
    state["beam_y_bounds"] = (lo,hi)
    state["params"] = p
    # The outgoing ray is horizontal after the grating, so its vertical
    # coordinate is the y coordinate of the central-ray grating hit.  The
    # nominal SX700 output is y = 0: incoming y = -b plus beam offset b.
    # Keep the signed, unrounded deviation for the live delta_h display.
    center_exit = float(_sideview_ray_positions(y0, state)[-1][1])
    actual_beam_offset = center_exit - y0
    state["output_center_y_mm"] = center_exit
    state["output_beam_offset_mm"] = actual_beam_offset
    state["delta_h_um"] = 1000.0 * (actual_beam_offset - float(p.beam_offset_mm))
    # Actual vertical extent at a downstream plane. Derive it from accepted
    # edge rays, not from the incident-height loss number. The grating also
    # changes beam height (anamorphic factor c for this parallel-ray geometry).
    passing = [(a, b) for a, b, category in partitions if category == "pass"]
    output_intervals = []
    for a, b in passing:
        exit_points = _sideview_ray_positions(np.array([a, b]), state)[-1]
        output_intervals.append(tuple(sorted(map(float, exit_points[:, 1]))))
    if output_intervals:
        output_bounds = (min(a for a, b in output_intervals),
                         max(b for a, b in output_intervals))
        output_height = sum(b - a for a, b in output_intervals)
    else:
        output_bounds = (center_exit, center_exit)
        output_height = 0.0
    state["input_height_mm"] = height
    state["accepted_input_height_mm"] = sum(b-a for a, b in passing)
    state["output_y_intervals"] = output_intervals
    state["output_y_bounds"] = output_bounds
    state["output_kinematic_height_mm"] = float(output_height)
    # An angle-forbidden configuration is only a kinematic preview. Clearance
    # remains a separate warning, consistently with the existing throughput.
    state["output_height_mm"] = 0.0 if warnings_ else float(output_height)
    return state


def _sideview_bounds(points, beam_offset, beam_height):
    points = np.asarray(points, float).reshape(-1,2)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return (-700.,200.),(-150.,75.)
    low,high = np.min(points,axis=0),np.max(points,axis=0)
    low[1] = min(low[1],-beam_offset-beam_height/2)
    high[1] = max(high[1],-beam_offset+beam_height/2)
    width,height = max(100.,high[0]-low[0]),max(20.,high[1]-low[1])
    return ((float(low[0]-.12*width),float(high[0]+.20*width)),
            (float(low[1]-.16*height),float(high[1]+.28*height)))


def sideview_range_limits(p, *, zero_order_theta=None):
    """Fixed overview of the preview's E/c domain."""
    E,C = np.meshgrid(np.geomspace(p.energy_min_eV,p.energy_max_eV,21),
                     np.linspace(p.c_min,p.c_max,21))
    alpha,beta = solve_alpha_beta(E,C,p,zero_order_theta=zero_order_theta)
    theta = (alpha-beta)/2
    dx,dy,ux,uy = _mirror_geometry_from_theta(theta,p)
    gx,gy = -np.sin(beta),np.cos(beta)
    h=p.grating_length_mm/2
    points=np.column_stack((np.concatenate([dx.ravel(),(dx+p.mirror_length_mm*ux).ravel(),(-h*gx).ravel(),(h*gx).ravel(),[p.mirror_axis_dx_mm,0]]),
                            np.concatenate([dy.ravel(),(dy+p.mirror_length_mm*uy).ravel(),(-h*gy).ravel(),(h*gy).ravel(),[p.mirror_grating_axis_dy_mm,0]])))
    return _sideview_bounds(points,p.beam_offset_mm,max(10.0,p.beam_height_mm))


def _sideview_extend(points, direction, limits):
    """Finite continuation to/beyond the view boundary, with no fictitious bounce."""
    points=np.asarray(points,float).reshape(-1,2)
    direction=np.asarray(direction,float)
    span=max(limits[0][1]-limits[0][0],limits[1][1]-limits[1][0],100.)
    return points + direction*span*2.0


def sideview_beam_primitives(state, limits):
    """Polygons/paths for the exact height partitions; no reflection on extensions.

    An edge-margin hit terminates at the usable-aperture guard. A missed optic
    produces a straight dashed continuation. Colours encode aperture pass/loss,
    not field amplitude or absorption. Angle-invalid passed paths are amber.
    """
    output={"pass_polygons":[],"lost_polygons":[],"pass_paths":[],"lost_paths":[],"stops":[],"hits":[]}
    if not state["physical"]:
        return output
    p=state["params"]
    xmin=limits[0][0]
    span=max(limits[0][1]-limits[0][0],100.)
    M=state["mirror_segment"]
    x_entry=min(xmin,min(M[:,0])-.04*span)
    x_exit=max(limits[0][1],float(np.max(state["grating_segment"][:,0]))+.05*span)
    for lo,hi,category in state["partitions"]:
        ys=np.array([lo,hi])
        _,pm,_,_,pg=_sideview_ray_positions(ys,state)
        incoming=np.column_stack((np.full(2,x_entry),ys))
        parts=[]
        if category=="mirror_miss":
            # No mirror hit: continue horizontally, not along the fictitious
            # reflection direction of the infinite mirror plane.
            end=np.column_stack((np.full(2,x_exit),ys))
            # If the undeflected ray reaches the physical grating first, stop
            # at that unintended hit rather than drawing through the optic.
            ug=state["grating_unit"]
            if abs(ug[1])>1e-14:
                s_direct=ys/ug[1]
                x_direct=s_direct*ug[0]
                if abs(float(np.mean(s_direct)))<=p.grating_length_mm/2 and float(np.mean(x_direct))>x_entry:
                    end=np.column_stack((x_direct,ys))
                    output["stops"].extend(end.tolist())
            parts.append((incoming,end,False))
        elif category=="mirror_margin":
            parts.append((incoming,pm,False)); output["stops"].extend(pm.tolist())
        else:
            parts.append((incoming,pm,True)); output["hits"].extend(pm.tolist())
            if category in ("grating_miss","sequence"):
                parts.append((pm,_sideview_extend(pm,state["reflected_direction"],limits),False))
            elif category=="grating_margin":
                parts.append((pm,pg,False)); output["stops"].extend(pg.tolist())
            else:
                parts.append((pm,pg,True));output["hits"].extend(pg.tolist())
                end=np.column_stack((np.full(2,x_exit),pg[:,1]))
                parts.append((pg,end,True))
        for a,b,passed in parts:
            key="pass" if passed else "lost"
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            if hi>lo:
                output[key+"_polygons"].append(np.stack((a[0],b[0],b[1],a[1])))
            # Boundary and central paths make a sub-pixel-height beam visible
            # without scaling the geometric height used in the calculation.
            for fraction in (0.,.5,1.) if hi>lo else (.5,):
                aa=a[0]+fraction*(a[1]-a[0]);bb=b[0]+fraction*(b[1]-b[0])
                output[key+"_paths"].append(np.stack((aa,bb)))
    return output


class LiveSideViewArtists:
    """Persistent ray/optic artists with DPI-aware header and beam dimensions.

    Header text is INSIDE its allocated area, not an Axes title above it.
    Layout is measured with the active renderer, including while exporting.
    Beam dimensions use true ray coordinates; tiny heights are never magnified.
    """
    def __init__(self, ax, header_ax=None):
        from matplotlib.collections import PolyCollection, LineCollection
        self.ax = ax
        self.header_ax = header_ax if header_ax is not None else ax
        self.state = None
        self.valid_display = False
        self._drawing = False
        self._layout_key = None
        self._layout_busy = False
        ha = self.header_ax
        self.mirror, = ax.plot([], [], color="#2375b8", linewidth=4.3, zorder=4, label="Premirror")
        self.grating, = ax.plot([], [], color="#ee8b22", linewidth=4.3, zorder=4, label="Grating")
        self.edges = LineCollection([], colors="#a0aab5", linewidths=5.0, zorder=5)
        ax.add_collection(self.edges)
        self.pass_band = PolyCollection([], facecolors="#149967", alpha=.23, edgecolors="none", zorder=1)
        self.lost_band = PolyCollection([], facecolors="#d04444", alpha=.17, edgecolors="none", zorder=1)
        ax.add_collection(self.pass_band)
        ax.add_collection(self.lost_band)
        self.pass_rays = LineCollection([], colors="#16875d", linewidths=.85, zorder=3)
        self.lost_rays = LineCollection([], colors="#cb4349", linewidths=.9, linestyles="dashed", zorder=3)
        ax.add_collection(self.pass_rays)
        ax.add_collection(self.lost_rays)
        self.stops = ax.scatter([], [], marker="x", s=35, color="#c73640", zorder=7)
        self.hits = ax.scatter([], [], s=12, color="#16875d", zorder=6)
        self.axes_points = ax.scatter([0., 0.], [0., 0.], marker="+", s=95,
                                      color=["#00a6bf", "#eb831c"], zorder=6)
        self.gap, = ax.plot([], [], linestyle="--", marker="o", markersize=4,
                            color="#c73640", linewidth=1.7, zorder=7)
        self.gap_label = ax.annotate("", xy=(0, 0), xytext=(15, -23), textcoords="offset points",
                                    fontsize=9, zorder=9, annotation_clip=True,
                                    arrowprops=dict(arrowstyle="-", color="#64748b", linewidth=.7),
                                    bbox=dict(boxstyle="round,pad=.3", facecolor="white",
                                              edgecolor="#c9d2dd", alpha=.97))
        self.beam_dimensions = {}
        for key, color in (("input", "#26658b"), ("output", "#16875d")):
            line, = ax.plot([], [], color=color, linewidth=1.25, marker="_",
                            markersize=9, markeredgewidth=1.5, zorder=8)
            label = ax.annotate("", xy=(0, 0), xytext=(0, 24), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9, color=color,
                                zorder=10, annotation_clip=True,
                                arrowprops=dict(arrowstyle="-", color=color, linewidth=.8),
                                bbox=dict(boxstyle="round,pad=.35", facecolor="white",
                                          edgecolor="#bccbd5", alpha=.97))
            self.beam_dimensions[key] = (line, label)
        self.delta_h_label = ax.annotate(
            "", xy=(0, 0), xytext=(0, -24), textcoords="offset points",
            ha="center", va="top", fontsize=9, color="#16875d",
            zorder=10, annotation_clip=True,
            arrowprops=dict(arrowstyle="-", color="#16875d", linewidth=.8),
            bbox=dict(boxstyle="round,pad=.35", facecolor="white",
                      edgecolor="#bccbd5", alpha=.97),
        )
        # No Axes title outside the figure: explicit, top-anchored header text.
        ha.set_title("")
        self.title = ha.text(0, 1, "Live side view | Geometry preview", transform=ha.transAxes,
                             va="top", ha="left", fontsize=11, weight="bold", color="#263c53")
        self.info = ha.text(.008, .8, "", transform=ha.transAxes, va="top", ha="left",
                            fontsize=9, color="#263c53", zorder=10,
                            bbox=dict(boxstyle="round,pad=.45", facecolor="#f7fafc",
                                      edgecolor="#d7e0e9", alpha=.97))
        self.alert = ha.text(.992, .8, "", transform=ha.transAxes, va="top", ha="right",
                             fontsize=9, weight="bold", color="#a51e2c", zorder=11,
                             bbox=dict(boxstyle="round,pad=.45", facecolor="#fff0f0",
                                       edgecolor="#df727a", alpha=.98))
        self.empty = ax.text(.5, .48, "", transform=ax.transAxes, ha="center", va="center",
                             fontsize=12, color="#a51e2c", wrap=True)
        self.footnote = ax.text(.015, .018,
                                "Geometry only | uniform beam | active apertures | 2D surfaces; no holders",
                                transform=ax.transAxes, fontsize=8, color="#65788a", zorder=9,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=3))
        handles = [self.mirror, self.grating,
                   Line2D([], [], color="#16875d", label="Accepted ray / beam"),
                   Line2D([], [], color="#cb4349", linestyle="--", label="Lost ray"),
                   Line2D([], [], color="#a0aab5", linewidth=4, label="Inactive edge margin"),
                   Line2D([], [], color="#00a6bf", marker="+", linestyle="None", label="Grating axis"),
                   Line2D([], [], color="#eb831c", marker="+", linestyle="None", label="Mirror axis")]
        self.legend_handles = handles
        self._legend_columns = 2
        self.legend = ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=.96, ncol=2)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        ax.set_aspect("auto")
        ax.grid(True, alpha=.18)
        ax.set_axisbelow(True)
        ax.set_autoscale_on(False)
        self.dynamic = (self.mirror, self.grating, self.edges, self.pass_band, self.lost_band,
                        self.pass_rays, self.lost_rays, self.stops, self.hits, self.axes_points,
                        self.gap, self.gap_label, self.delta_h_label,
                        *(a for pair in self.beam_dimensions.values() for a in pair))
        self._resize_connection = ax.figure.canvas.mpl_connect("resize_event", self._on_resize)
        self._draw_connection = ax.figure.canvas.mpl_connect("draw_event", self._on_draw)
        self._xlim_connection = ax.callbacks.connect("xlim_changed", self._on_limits)
        self._ylim_connection = ax.callbacks.connect("ylim_changed", self._on_limits)
        # Axes locator runs BEFORE rendering, also in savefig at a different DPI.
        if ha is not ax:
            ha.set_axes_locator(self._locate_header)
            ax.set_axes_locator(self._locate_plot)
        self._apply_layout()

    def _locate_header(self, ax, renderer):
        self._apply_layout(renderer)
        return self.header_ax.get_position(original=True)

    def _locate_plot(self, ax, renderer):
        self._apply_layout(renderer)
        if self.valid_display and self.state:
            self._update_beam_dimensions(renderer)
        return self.ax.get_position(original=True)

    @staticmethod
    def _wrap_lines(text, renderer, font, width):
        """Wrap only at words using actual font metrics, not guessed characters."""
        if not text:
            return ""
        result = []
        for paragraph in text.splitlines():
            line = ""
            for word in paragraph.split():
                candidate = f"{line} {word}" if line else word
                pixels = renderer.get_text_width_height_descent(candidate, font, ismath=False)[0]
                if line and pixels > width:
                    result.append(line)
                    line = word
                else:
                    line = candidate
            result.append(line)
        return "\n".join(result)

    def _header_strings(self):
        s = self.state
        if not s or not s.get("physical"):
            return "", ""
        p = s["params"]
        kin = bool(s["angle_warnings"])
        outgoing = s["output_kinematic_height_mm"] if kin else s["output_height_mm"]
        suffix = " (kin.)" if kin else ""
        if getattr(self,"tiny",False):
            info = (f"E {s['energy_eV']:.1f} eV | c {s['c']:.3f} | h_in {s['input_height_mm']:.2f} / h_out{suffix} {outgoing:.2f} mm"
                    f"\nPass {s['throughput_percent']:.2f}% | Loss M {s['mirror_loss_percent']:.2f}% / G {s['grating_loss_percent']:.2f}%")
        elif self.small:
            info = (f"E {s['energy_eV']:.2f} eV | c {s['c']:.4f}"
                    f"\nh_in {s['input_height_mm']:.3f} | h_out{suffix} {outgoing:.3f} mm"
                    f"\nPass {s['throughput_percent']:.2f}% | Loss {s['loss_percent']:.2f}%"
                    f"\nClipping M {s['mirror_loss_percent']:.2f}% / G {s['grating_loss_percent']:.2f}%")
        else:
            info = (f"E = {s['energy_eV']:.3f} eV | c = {s['c']:.5f}"
                    f"\nh_in = {s['input_height_mm']:.3f} mm | h_out{suffix} = {outgoing:.3f} mm"
                    f"\nPass {s['throughput_percent']:.2f}% | Loss {s['loss_percent']:.2f}% | Aperture {s['aperture_percent']:.2f}%"
                    f"\nClipping: mirror {s['mirror_loss_percent']:.2f}% / grating {s['grating_loss_percent']:.2f}%"
                    + (f" / sequence {s['sequence_loss_percent']:.2f}%" if s['sequence_loss_percent'] > 1e-8 else "")
                    + f"\nGrazing M {s['theta_grazing_deg']:.3f} / exit G {90-s['beta_abs_deg']:.3f} deg"
                    f" | Footprints M {s['mirror_footprint_mm']:.2f} / G {s['grating_footprint_mm']:.2f} mm")
        alerts = []
        if s["collision"]:
            alerts += ["collision warning!", f"d {s['clearance_mm']:.4f} < {p.crit_distance:g} mm"]
        if kin:
            if self.small:
                labels = []
                if not s['theta_ok']: labels.append('Theta')
                if not s['beta_ok']: labels.append('|Beta|')
                alerts.append("ANGLE LIMIT: " + " / ".join(labels))
            else:
                alerts.append("ANGLE LIMIT!")
                alerts.extend(s["angle_warnings"])
            alerts.append("Kinematic h_out shown; allowed h_out = 0.")
        if s["aperture_percent"] < 100-1e-8:
            alerts.append("BEAM CLIPPING" if s["aperture_percent"] > 0 else "OUTPUT BLOCKED: h_out = 0 mm")
        if s["collision"] and not self.small:
            alerts.append("Clearance warning does not cut Geometry %.")
        return info, "\n".join(alerts)

    def _apply_layout(self, renderer=None):
        """Reserve measured text heights, with DPI-aware padding on every side."""
        if self._layout_busy or self.ax not in self.ax.figure.axes:
            return
        self._layout_busy = True
        try:
            fig = self.ax.figure
            width, height = float(fig.bbox.width), float(fig.bbox.height)
            if min(width, height) < 2:
                return
            if renderer is None:
                renderer = fig.canvas.get_renderer()
            # 'scale' converts a 100-dpi layout pixel to the current raster.
            scale = fig.dpi/100.0
            self.small = width/scale < 1000 or height/scale < 470
            self.tiny = height/scale < 250
            self.title.set_fontsize(10 if self.small else 11)
            font_size = 8.2 if self.small else 9.0
            self.info.set_fontsize(font_size)
            self.alert.set_fontsize(font_size)
            left = min(62*scale, width*.11)
            right = 16*scale
            bottom = 49*scale  # Reserve real tick/axis-label space even in compact views.
            top = 9*scale
            gap = 9*scale
            content_width = max(80., width-left-right)
            info, alert = self._header_strings()
            info_width = content_width*(.60 if alert else .96)-20*scale
            alert_width = content_width*.38-20*scale
            self.info.set_text(self._wrap_lines(info, renderer, self.info.get_fontproperties(), max(90., info_width)))
            self.alert.set_text(self._wrap_lines(alert, renderer, self.alert.get_fontproperties(), max(90., alert_width)))
            self.info.set_visible(bool(info) and self.valid_display)
            self.alert.set_visible(bool(alert) and self.valid_display)
            title_height = self.title.get_window_extent(renderer).height
            text_height = max(self.info.get_window_extent(renderer).height if info else 0.,
                              self.alert.get_window_extent(renderer).height if alert else 0.)
            padding = .45*font_size*fig.dpi/72.0
            text_offset = title_height+10*scale+padding
            header_height = text_offset+text_height+padding+7*scale
            header_height = max(40*scale, header_height)
            # The header retains measured space; geometry takes the rest.
            plot_height = max(20., height-top-header_height-gap-bottom)
            if self.header_ax is not self.ax:
                self.header_ax.set_position([left/width, (height-top-header_height)/height,
                                             content_width/width, header_height/height])
                self.ax.set_position([left/width, bottom/height, content_width/width, plot_height/height])
                self.title.set_position((0., 1.))
                self.info.set_position((.008, 1.-text_offset/header_height))
                self.alert.set_position((.992, 1.-text_offset/header_height))
            self.ax.tick_params(labelsize=8)
            self.ax.xaxis.label.set_size(9)
            self.ax.yaxis.label.set_size(9)
            legend_font = 6.6 if self.small else 7.6
            columns = 4 if self.small and content_width/scale >= 560 and height/scale < 430 else 2
            if columns != self._legend_columns:
                self.legend.remove()
                self.legend = self.ax.legend(handles=self.legend_handles, loc="lower right", fontsize=legend_font,
                                             framealpha=.96, ncol=columns, columnspacing=1.1, handlelength=2.)
                self._legend_columns = columns
            for text in self.legend.get_texts():
                text.set_fontsize(legend_font)
            self.footnote.set_visible(width/scale >= 1300 and height/scale >= 460)
            for _, label in self.beam_dimensions.values():
                label.set_fontsize(8 if self.small else 9)
            self.delta_h_label.set_fontsize(8 if self.small else 9)
            self.gap_label.set_fontsize(8 if self.small else 9)
            self.gap_label.set_position((12, -20))
            self._layout_key = (width, height, fig.dpi)
        finally:
            self._layout_busy = False

    def _on_resize(self, event):
        if self.ax not in self.ax.figure.axes:
            return
        self._apply_layout()
        if self.state and self.state.get("physical"):
            self.update(self.state)

    def _on_draw(self, event):
        if self.ax not in self.ax.figure.axes or self._drawing:
            return
        # The locators already performed layout before the render. This event
        # is intentionally not used to change title placement after drawing.
        self._layout_key = (self.ax.figure.bbox.width, self.ax.figure.bbox.height, self.ax.figure.dpi)

    def _on_limits(self, ax):
        if self.state and self.valid_display and not self._drawing:
            self.update(self.state)

    def show_error(self, message):
        self.valid_display = False
        for artist in self.dynamic:
            artist.set_visible(False)
        self.info.set_visible(False)
        self.alert.set_visible(False)
        self.empty.set_visible(True)
        self.empty.set_text(message)
        self.ax.figure.canvas.draw_idle()

    def _update_beam_dimensions(self, renderer=None):
        s = self.state
        xlo, xhi = self.ax.get_xlim()
        ylo, yhi = self.ax.get_ylim()
        span = xhi-xlo
        margin = .018*span
        # Place brackets strictly before/after the finite optics, never across
        # an optic. On a zoomed crop they may disappear, like the ray segment;
        # numerical values remain in the header.
        mirror_left = min(float(np.min(s['mirror_segment'][:, 0])),
                          float(np.min(s['grating_segment'][:, 0])))
        grating_right = float(np.max(s['grating_segment'][:, 0]))
        locations = {"input": .5*(xlo+min(mirror_left, xhi)),
                     "output": .5*(max(grating_right, xlo)+xhi)}
        bounds = {"input": s['beam_y_bounds'], "output": s['output_y_bounds']}
        for key, (line, label) in self.beam_dimensions.items():
            x = locations[key]
            low, high = bounds[key]
            visible = (xlo+margin < x < xhi-margin and high >= ylo and low <= yhi
                       and (mirror_left > xlo+2*margin if key == 'input'
                            else grating_right < xhi-2*margin))
            line.set_visible(visible)
            label.set_visible(visible)
            if not visible:
                continue
            line.set_data([x, x], [low, high])
            center = .5*(low+high)
            label.xy = (x, center)
            is_kinematic = key == 'output' and bool(s['angle_warnings'])
            value = s['input_height_mm'] if key == 'input' else s['output_kinematic_height_mm']
            name = 'h_in' if key == 'input' else 'h_out (kin.)' if is_kinematic else 'h_out'
            label.set_text(f"{name} = {value:.3f} mm")
            color = '#26658b' if key == 'input' else '#ba850f' if is_kinematic else '#16875d'
            line.set_color(color)
            label.set_color(color)
            label.arrow_patch.set_edgecolor(color)
            # Put the label above the actual upper edge (or below near top).
            # Offset is in display points; the bracket itself remains exact.
            px, py = self.ax.transData.transform((x, center))
            top_py = self.ax.transData.transform((x, high))[1]
            points_per_pixel = 72.0/self.ax.figure.dpi
            raster_scale = self.ax.figure.dpi/100.
            box_height = label.get_fontsize()*self.ax.figure.dpi/72.*1.75
            room_above = self.ax.bbox.y1-top_py
            if room_above >= box_height+6*raster_scale:
                leader_gap = min(18./points_per_pixel, room_above-box_height-3*raster_scale)
                offset = (top_py-py+leader_gap)*points_per_pixel
                label.set_va('bottom')
            else:
                low_py = self.ax.transData.transform((x, low))[1]
                room_below = low_py-self.ax.bbox.y0
                leader_gap = max(4*raster_scale, min(18./points_per_pixel, room_below-box_height-3*raster_scale))
                offset = (low_py-py-leader_gap)*points_per_pixel
                label.set_va('top')
            label.set_position((0, offset))
            # Keep the label box within the horizontal plot bounds.
            active_renderer = renderer if renderer is not None else self.ax.figure.canvas.get_renderer()
            half = active_renderer.get_text_width_height_descent(label.get_text(), label.get_fontproperties(), False)[0]/2+8
            shift = max(0., self.ax.bbox.x0+half-px)-max(0., px+half-self.ax.bbox.x1)
            label.set_position((shift*points_per_pixel, offset))

        # Signed central-ray position error.  h_out remains above the output
        # beam; delta_h is anchored below its lower edge and reuses this
        # persistent artist on every Energy/c/Height slider update.
        output_line, _ = self.beam_dimensions["output"]
        visible = output_line.get_visible()
        self.delta_h_label.set_visible(visible)
        if visible:
            x = locations["output"]
            low, high = bounds["output"]
            center = .5 * (low + high)
            self.delta_h_label.xy = (x, center)
            delta_h_um = float(s["delta_h_um"])
            # Avoid a visually misleading signed zero after rounding.
            if abs(delta_h_um) < 0.0005:
                delta_h_um = 0.0
            is_kinematic = bool(s["angle_warnings"])
            suffix = " (kin.)" if is_kinematic else ""
            self.delta_h_label.set_text(f"delta_h{suffix} = {delta_h_um:+.3f} µm")
            color = "#ba850f" if is_kinematic else "#16875d"
            self.delta_h_label.set_color(color)
            self.delta_h_label.arrow_patch.set_edgecolor(color)

            px, py = self.ax.transData.transform((x, center))
            low_py = self.ax.transData.transform((x, low))[1]
            points_per_pixel = 72.0 / self.ax.figure.dpi
            raster_scale = self.ax.figure.dpi / 100.0
            box_height = (self.delta_h_label.get_fontsize()
                          * self.ax.figure.dpi / 72.0 * 1.75)
            room_below = low_py - self.ax.bbox.y0
            leader_gap = max(
                4 * raster_scale,
                min(18.0 / points_per_pixel,
                    room_below - box_height - 3 * raster_scale),
            )
            offset = (low_py - py - leader_gap) * points_per_pixel
            self.delta_h_label.set_position((0, offset))

            active_renderer = renderer if renderer is not None else self.ax.figure.canvas.get_renderer()
            half = (active_renderer.get_text_width_height_descent(
                self.delta_h_label.get_text(),
                self.delta_h_label.get_fontproperties(), False,
            )[0] / 2 + 8)
            shift = (max(0.0, self.ax.bbox.x0 + half - px)
                     - max(0.0, px + half - self.ax.bbox.x1))
            self.delta_h_label.set_position((shift * points_per_pixel, offset))

    def update(self, state):
        if self._drawing:
            return
        self._drawing = True
        try:
            self.state = state
            self.title.set_text("Live side view | Order 0 (specular)" if state["zero_order"]
                                else "Live side view | Geometry preview")
            self.valid_display = bool(state.get('physical'))
            self._apply_layout()
            if not self.valid_display:
                self.show_error(f"E = {state['energy_eV']:g} eV | c = {state['c']:g}\n\n{state['message']}")
                return
            for artist in self.dynamic:
                artist.set_visible(True)
            self.empty.set_visible(False)
            p = state['params']
            for artist, key in ((self.mirror, 'mirror_segment'), (self.grating, 'grating_segment')):
                points = state[key]
                artist.set_data(points[:, 0], points[:, 1])
            edges = []
            if p.edge_margin_mm > 0:
                for key in ('mirror', 'grating'):
                    full, active = state[key+'_segment'], state[key+'_active']
                    edges.extend([np.stack((full[0], active[0])), np.stack((active[1], full[1]))])
            self.edges.set_segments(edges)
            primitives = sideview_beam_primitives(state, (self.ax.get_xlim(), self.ax.get_ylim()))
            self.pass_band.set_verts(primitives['pass_polygons'])
            self.lost_band.set_verts(primitives['lost_polygons'])
            self.pass_rays.set_segments(primitives['pass_paths'])
            self.lost_rays.set_segments(primitives['lost_paths'])
            self.stops.set_offsets(np.asarray(primitives['stops']).reshape(-1, 2))
            self.hits.set_offsets(np.asarray(primitives['hits']).reshape(-1, 2))
            color = '#ba850f' if state['angle_warnings'] else '#16875d'
            self.pass_rays.set_color(color)
            self.pass_band.set_facecolor(color)
            self.legend.get_lines()[2].set_color(color)
            self.axes_points.set_offsets([[0., 0.], [p.mirror_axis_dx_mm, p.mirror_grating_axis_dy_mm]])
            points = state['clearance_points']
            self.gap.set_data(points[:, 0], points[:, 1])
            self.gap.set_color('#c73640' if state['collision'] else '#64748b')
            self.gap_label.xy = tuple(np.mean(points, axis=0))
            self.gap_label.set_text(f"d = {state['clearance_mm']:.4f} mm")
            self.gap_label.set_color('#a51e2c' if state['collision'] else '#43576a')
            self._update_beam_dimensions()
            self.ax.format_coord = lambda x, y: (
                f"x={x:.3f} mm, y={y:.3f} mm | E={state['energy_eV']:.3f} eV, c={state['c']:.5f} | "
                f"h_in={state['input_height_mm']:.3f} mm, h_out={state['output_height_mm']:.3f} mm, "
                f"delta_h={state['delta_h_um']:+.3f} um | "
                f"Pass={state['throughput_percent']:.2f}% | d={state['clearance_mm']:.4f} mm"
                + (' | collision warning!' if state['collision'] else '')
                + (' | kinematic preview; angle limits violated' if state['angle_warnings'] else ''))
        finally:
            self._drawing = False
        self.ax.figure.canvas.draw_idle()



class PlotPane(ttk.Frame if ttk is not None else object):
    def __init__(self, parent, hover_callback=None, *, design_palette=False):
        super().__init__(parent, style="Mono.Card.TFrame")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.figure = Figure(figsize=(11.2, 7.6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar_frame = ttk.Frame(self, style="Mono.Card.TFrame")
        self.design_palette = design_palette
        if not design_palette:
            self.toolbar_frame.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.toolbar_frame, pack_toolbar=False)
        self.toolbar.pack(side="left", fill="x", expand=True)
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.axes_map = {}
        self.result = None
        self.compact = True
        self.scales = dict(SINGLE_PLOT_DEFAULT_SCALES)
        self.scale_note = ""
        self.map_artists = {}
        self.live_sideview = None
        self.canvas.get_tk_widget().bind(
            "<Map>", lambda event: self.after_idle(self._sync_canvas_pixels), add="+")
        self.canvas.mpl_connect('resize_event',self._adapt_single_map_font)
        if hover_callback:
            self.canvas.mpl_connect("motion_notify_event", lambda e: self._hover(e, hover_callback))
        self.placeholder()

    def _sync_canvas_pixels(self):
        # A DPI change can change Figure.dpi without changing a packed widget's
        # allocated size. Resynchronise the physical raster to avoid clipping
        # the last colorbar (notably on fractional-DPI displays).
        from beamline_core.ui_scaling import fit_tk_canvas_to_widget

        fit_tk_canvas_to_widget(self.canvas, visible_only=False)

    def _adapt_single_map_font(self, _event=None):
        if self.compact or not self.map_artists:
            return
        height = self.figure.get_figheight()
        scale = np.clip(height/1.4,.48,1.)
        from matplotlib.layout_engine import ConstrainedLayoutEngine

        engine = self.figure.get_layout_engine()
        if isinstance(engine,ConstrainedLayoutEngine):
            engine.set(h_pad=.018 if height<1. else .04167)
        for axis,_,colorbar in self.map_artists.values():
            axis.title.set_fontsize(12*scale)
            axis.xaxis.label.set_fontsize(10*scale)
            axis.yaxis.label.set_fontsize(10*scale)
            axis.tick_params(labelsize=8*scale)
            colorbar.ax.yaxis.label.set_fontsize(8*scale)
            colorbar.ax.tick_params(labelsize=7*scale)

    def placeholder(self):
        self.live_sideview = None
        self.axes_map = {}
        self.result = None
        self.figure.clear()
        self.figure.set_layout_engine(None)
        self.figure.text(.5, .58, "Your PGM operating range", ha="center", va="center",
                         fontsize=23, weight="bold", color="#223b55")
        self.figure.text(.5, .46, "Set the scan and mechanical parameters, then start the calculation.", ha="center",
                         va="center", fontsize=12, color="#607489")
        self.canvas.draw_idle()

    def _hover(self, event, callback):
        if self.live_sideview is not None and self.live_sideview.valid_display:
            state=self.live_sideview.state
            callback(f"Live geometry | E = {state['energy_eV']:.3f} eV | c = {state['c']:.5f} | "
                     f"h_in = {state['input_height_mm']:.3f} mm | h_out = {state['output_height_mm']:.3f} mm | "
                     f"Pass = {state['throughput_percent']:.2f}% | Loss = {state['loss_percent']:.2f}% | "
                     f"Clearance = {state['clearance_mm']:.4f} mm" +
                     (" | collision warning!" if state['collision'] else "") +
                     (" | angle limit" if state['angle_warnings'] else ""))
            return
        point = map_point_readout(self.result, self.axes_map.get(event.inaxes),
                                  event.xdata, event.ydata)
        if point is None:
            callback("Move over an E/c map to read its Z value (nearest stored grid point).")
            return
        value = f"{point['value']:.4f}%" if np.isfinite(point["value"]) else "n/a"
        blocked = " | blocked by angle limits" if point["angle_masked"] else ""
        callback(f"{point['title']} | Nearest grid point: E = {point['energy_eV']:.3f} eV"
                 f" | c = {point['c']:.4f} | Z = {value}"
                 f" | Clearance = {point['clearance_mm']:.3f} mm{blocked}")

    def draw_result(self, result, selected=None, scales=None):
        self.live_sideview = None
        self.scales = _normalise_plot_scales(scales)
        self.scale_note = ""
        self.map_artists = {}
        self.result = result
        self.compact = selected is None
        self._sync_canvas_pixels()
        self.figure.clear()
        self.figure.set_layout_engine("constrained")
        self.axes_map = {}
        if selected is None:
            axes = self.figure.subplots(3, 2).ravel()
            indices = range(6)
        else:
            axes = [self.figure.add_subplot(111)]
            indices = [selected]
        for ax, index in zip(axes, indices):
            self._draw_panel(ax, index)
        self._adapt_single_map_font()
        self.toolbar.update()
        self._sync_canvas_pixels()
        self.canvas.draw()

    def _ensure_live_sideview(self):
        if self.live_sideview is not None and self.live_sideview.ax in self.figure.axes:
            return False
        self.result=None
        self.compact=False
        self.axes_map={}
        self.map_artists={}
        self.scale_note=""
        self.figure.clear()
        self.figure.set_layout_engine(None)
        grid=self.figure.add_gridspec(2,1,height_ratios=(.27,.73),hspace=.03)
        header=self.figure.add_subplot(grid[0]);header.axis("off")
        self.live_sideview=LiveSideViewArtists(self.figure.add_subplot(grid[1]),header_ax=header)
        self.toolbar.update()
        self._sync_canvas_pixels()
        return True

    def draw_live_sideview(self, p, energy_eV, c, fit_mode=None, *, zero_order_theta=None):
        new=self._ensure_live_sideview()
        state=live_sideview_state(energy_eV,c,p,zero_order_theta=zero_order_theta)
        ax=self.live_sideview.ax
        if new or fit_mode=="range":
            xlim,ylim=sideview_range_limits(p,zero_order_theta=zero_order_theta)
            ax.set_xlim(xlim);ax.set_ylim(ylim);self.toolbar.update()
        elif fit_mode=="current" and state["physical"]:
            points=np.vstack((state["mirror_segment"],state["grating_segment"],
                              [[p.mirror_axis_dx_mm,p.mirror_grating_axis_dy_mm],[0,0]]))
            xlim,ylim=_sideview_bounds(points,p.beam_offset_mm,p.beam_height_mm)
            ax.set_xlim(xlim);ax.set_ylim(ylim);self.toolbar.update()
        self.live_sideview.update(state)
        self._sync_canvas_pixels()
        return state

    def show_live_error(self, message):
        self._ensure_live_sideview()
        self.live_sideview.state=None
        self.live_sideview.show_error(message)

    def _draw_panel(self, ax, index):
        result = self.result
        p = result["p"]
        e, c = result["energies"], result["c_values"]
        geom, optics = result["geometry"], result["optics"]
        if index == 0:
            values = result["parameters"]
            try:
                state = _draw_side_view_on_axis(ax, values["example_energy_eV"], values["example_c"],
                                                p, show_optical_values=False)
                op = result["summary"].get("example_optics")
                if ax.texts:
                    text = ax.texts[0]
                    if self.compact:
                        description = (
                            f"E = {values['example_energy_eV']:g} eV  |  c = {values['example_c']:g}"
                            f"\nMirror grazing = {state['theta_grazing_deg']:.2f} deg"
                            f"\nGeometry = {state['throughput_percent']:.1f}%")
                        if op:
                            description += (f"\nR = {100*op['mirror_reflectivity']:.2f}%"
                                            f"  |  eta = {100*op['grating_efficiency']:.2f}%"
                                            f"\nTotal = {100*op['total_efficiency']:.2f}%")
                        text.set_text(description)
                        text.set_fontsize(6.5)
                    elif op:
                        text.set_text(text.get_text() + f"\nMirror R = {100*op['mirror_reflectivity']:.2f}%"
                                      + f"\nGrating eta = {100*op['grating_efficiency']:.2f}%"
                                      + f"\nTotal = {100*op['total_efficiency']:.2f}%")
                # Matplotlib's 'best' legend placement does not avoid text
                # boxes. Explicit placement prevents overlap with diagnostics.
                handles, labels = ax.get_legend_handles_labels()
                if ax.get_legend() is not None:
                    ax.get_legend().remove()
                if self.compact:
                    ax.legend(handles, labels, loc="lower right", fontsize=6,
                              ncol=2, framealpha=.90, borderpad=.35,
                              labelspacing=.35, columnspacing=.8, handlelength=1.7)
                else:
                    ax.legend(handles, labels, loc="lower right", fontsize=8)
            except ValueError as exc:
                ax.text(.5,.5,str(exc),ha="center",va="center",transform=ax.transAxes,wrap=True)
                ax.set_title("Side view - no physical solution")
            return
        geometry_label = ("Photons passed [%]" if result['summary'].get('incident_profile')
                          else "Beam height [%]")
        settings = {
            1: (geom["throughput_percent"], "Geometric throughput", geometry_label,
                {"discrete_geometry": True, "show_angle_legend": True, "show_critical_distance": True}),
            2: (100*optics["mirror_reflectivity"], "Mirror reflectivity", "Mirror R [%]", {}),
            3: (100*optics["grating_efficiency"], "Grating efficiency", "Grating efficiency [%]", {}),
            4: (optics["optical_percent"], "Mirror x grating", "Optical throughput [%]", {}),
            5: (optics["total_percent"], "Mirror x grating x geometry", "Total throughput [%]",
                {"blackout_angle_cut": True, "show_critical_distance": True}),
        }
        data, title, bar, options = settings[index]
        if self.design_palette:
            from matplotlib.colors import LinearSegmentedColormap
            options['cmap'] = LinearSegmentedColormap.from_list(
                'Workbench efficiency', ['#180e32', '#384397', '#0787bb', '#31c8a9', '#f2ed7c'])
        mesh, _cbar = _plot_map_on_axis(self.figure, ax, e, c, data, geom, p, title, bar, **options)
        if self.design_palette:
            ax.set_title('')
            ax.set_xlabel('Photon energy [eV]')
            ax.spines[:].set_color('#a3b2bf')
            _cbar.outline.set_edgecolor('#a3b2bf')
        if not self.compact:
            ax.set_ylabel("c")
            self.scale_note = _apply_single_map_scales(
                ax, mesh, _cbar, data, e, c, self.scales, geometry=(index == 1), cmap=options.get('cmap'))
            if self.design_palette:
                ax.grid(False, which='minor')
                ax.grid(True, which='major', color='white', alpha=.16, linewidth=.55)
        self.map_artists[index] = (ax, mesh, _cbar)
        # Default Matplotlib shows only X/Y; report this panel's Z explicitly.
        # Disable the mesh's extra raw-value suffix, since our value already
        # includes the correct percent scaling and grid-point qualification.
        mesh.set_mouseover(False)
        ax.format_coord = lambda x, y, idx=index: format_map_coordinates(self.result, idx, x, y)
        if self.compact:
            ax.set_ylabel(r"$c$", fontsize=9)
            ax.set_xlabel("Photon energy [eV]", fontsize=8)
        self.axes_map[ax] = index


# =====================================================================
# Independent material viewer (no geometry / RCWA calculation)
# =====================================================================
OPTICAL_CONSTANTS_DEFAULTS = {
    "material": "Au", "left_quantity": "delta", "right_quantity": "beta",
    "x_scale": "linear", "left_scale": "linear", "right_scale": "log",
    "density_auto": True, "density_g_cm3": None,
    "use_scan_range": True, "energy_min_eV": 100.0, "energy_max_eV": 2000.0,
}
OPTICAL_CONSTANTS_INPUT_KEYS = frozenset((
    "energy_min_eV", "energy_max_eV", "henke_cache_dir",
    "henke_allow_download", "b4c_density_g_cm3",
))
_OPTICAL_TABLE_LOCK = threading.Lock()


def optical_constants_view_settings(document=None):
    """Sanitise optional viewer preferences without modifying PGM parameters."""
    state = dict(OPTICAL_CONSTANTS_DEFAULTS)
    if not isinstance(document, dict):
        return state
    for key, choices in {
            "material": set(ELEMENT_DATA) | {"B4C"},
            "left_quantity": {"delta", "n"}, "right_quantity": {"beta", "k"},
            "x_scale": {"linear", "log"}, "left_scale": {"linear", "log"},
            "right_scale": {"linear", "log"}}.items():
        if document.get(key) in choices:
            state[key] = document[key]
    for key in ("density_auto", "use_scan_range"):
        if isinstance(document.get(key), bool):
            state[key] = document[key]
    for key in ("density_g_cm3", "energy_min_eV", "energy_max_eV"):
        try:
            value = float(document.get(key))
            if np.isfinite(value) and value > 0:
                state[key] = value
        except (TypeError, ValueError, OverflowError):
            pass
    if state["energy_max_eV"] <= state["energy_min_eV"]:
        for key in ("energy_min_eV", "energy_max_eV"):
            state[key] = OPTICAL_CONSTANTS_DEFAULTS[key]
    return state


def optical_constants_request(raw_inputs, view):
    """Validate only the material viewer inputs; unrelated PGM edits are allowed."""
    material = str(view.get("material", "Au")).strip()
    material = "B4C" if material.upper() == "B4C" else material.capitalize()
    if material not in set(ELEMENT_DATA) | {"B4C"}:
        raise ValueError(f"Unsupported material: {material!r}.")

    def positive(value, label):
        try:
            number = float(str(value).strip().replace(",", "."))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{label} must be a positive number.") from exc
        if not np.isfinite(number) or number <= 0:
            raise ValueError(f"{label} must be a finite positive number.")
        return number

    source = raw_inputs if view.get("use_scan_range", True) else view
    lo = positive(source.get("energy_min_eV"), "Energy minimum")
    hi = positive(source.get("energy_max_eV"), "Energy maximum")
    if hi <= lo:
        raise ValueError("Energy maximum must be greater than Energy minimum.")
    automatic = bool(view.get("density_auto", True))
    if automatic:
        density = (positive(raw_inputs.get("b4c_density_g_cm3", 2.52), "B4C density")
                   if material == "B4C" else float(ELEMENT_DATA[material]["density_g_cm3"]))
    else:
        density = positive(view.get("density_g_cm3"), "Density")
    cache_dir = raw_inputs.get("henke_cache_dir")
    if cache_dir is None or str(cache_dir).strip().lower() in ("", "none", "auto"):
        cache_dir = None
    else:
        cache_dir = str(cache_dir).strip()
    allow_download = _parse_parameter("henke_allow_download", raw_inputs.get("henke_allow_download", True))
    return {"material": material, "energy_min_eV": lo, "energy_max_eV": hi,
            "density_g_cm3": density, "density_auto": automatic,
            "henke_cache_dir": cache_dir, "henke_allow_download": allow_download}


def calculate_material_constants(request):
    """Use the unchanged layer material functions on a grid retaining every table knot.

    Executed in a dedicated I/O thread by the GUI. No Tk or Matplotlib calls,
    no RCWA call, and no mutation of calculation parameters/results occur here.
    """
    material = request["material"]
    lo, hi = request["energy_min_eV"], request["energy_max_eV"]
    density = request["density_g_cm3"]
    p = SX700Parameters(henke_cache_dir=request["henke_cache_dir"],
                        henke_allow_download=request["henke_allow_download"],
                        b4c_density_g_cm3=density if material == "B4C" else 2.52)
    elements = ("B", "C") if material == "B4C" else (material,)
    # Refresh only the viewer's material files. The numerical worker is a
    # separate process; its optical data and cache signature are untouched.
    with _OPTICAL_TABLE_LOCK:
        for element in elements:
            _HENKE_MEMORY_CACHE.pop(str(_henke_cache_path(element, p).resolve()), None)
        table = _load_required_tables([material], p)[material]
        elemental = table if material == "B4C" else {material: table}
        source_files = []
        for element in elements:
            path = _henke_cache_path(element, p).resolve()
            source_files.append({"element": element, "path": str(path),
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    data_min = max(float(t[0][0]) for t in elemental.values())
    data_max = min(float(t[0][-1]) for t in elemental.values())
    if lo < data_min or hi > data_max:
        raise ValueError(f"{material}: requested {lo:g}-{hi:g} eV; valid data range is "
                         f"{data_min:g}-{data_max:g} eV. Adjust the energy range; no extrapolation is performed.")
    knots = [t[0][(t[0] >= lo) & (t[0] <= hi)] for t in elemental.values()]
    energy = np.unique(np.concatenate([np.linspace(lo, hi, 1201),
                                       np.geomspace(lo, hi, 401)] + knots))
    index = np.asarray(_material_n(material, energy, p, table=table, density_override=density), complex)
    if not np.all(np.isfinite(index)):
        raise ValueError("Material data produced a non-finite refractive index.")
    return {"request": dict(request), "material": material, "density_g_cm3": density,
            "energy_eV": energy, "n": index.real.copy(), "k": index.imag.copy(),
            "delta": 1.0-index.real, "beta": index.imag.copy(),
            "valid_range_eV": (data_min, data_max), "sources": source_files,
            "parameters": p, "table": table}


def optical_constants_readout(data, energy):
    """Evaluate at cursor energy directly from the loaded f1/f2, not the plot grid."""
    if data is None or energy is None or not np.isfinite(energy):
        return ""
    energy = float(energy)
    if not data["energy_eV"][0] <= energy <= data["energy_eV"][-1]:
        return ""
    z = complex(_material_n(data["material"], energy, data["parameters"],
                           table=data["table"], density_override=data["density_g_cm3"]))
    return (f"E = {energy:.5g} eV | delta = {1-z.real:.7g} | beta = {z.imag:.7g}"
            f" | n = {z.real:.9g} | k = {z.imag:.7g}")


def optical_series_for_scale(values, scale):
    """Log-invalid points are gaps, never absolute values or artificial epsilons."""
    values = np.asarray(values, float)
    mask = ~np.isfinite(values)
    if scale == "log":
        mask = mask | (values <= 0)
    return np.ma.array(values, mask=mask, copy=True), int(np.count_nonzero(mask))


def export_optical_constants(data, filename):
    """Export all four quantities, independent of display selections and scales."""
    if data is None:
        raise ValueError("No optical constants are available for export.")
    header = ["SX700 material optical constants", f"Material: {data['material']}",
              f"Density_g_cm3: {data['density_g_cm3']:.17g}",
              "Convention: complex_index = n + i*k = 1 - delta + i*beta; k = beta.",
              "Signed physical values; no display masks or log transformations applied.",
              "Grid: linear + logarithmic support and all original in-range table energies."]
    for source in data["sources"]:
        header += [f"Source_{source['element']}: {source['path']}", f"SHA256: {source['sha256']}"]
    header.append("E_eV\tn\tk\tdelta\tbeta")
    np.savetxt(filename, np.column_stack([data[k] for k in ("energy_eV", "n", "k", "delta", "beta")]),
               delimiter="\t", fmt="%.17g", header="\n".join(header))
    return Path(filename)


def _pane_help_button(parent, text, tips):
    button = ttk.Button(parent, text="?", width=2, style="Mono.Help.TButton")
    tip = ToolTip(button, text)
    button.configure(command=tip.show)
    tips[str(button)] = tip
    return button


class OpticalConstantsPane(ttk.Frame if ttk is not None else object):
    """Independent material tab: worker performs I/O; GUI thread renders both axes."""
    def __init__(self, parent, inputs_callback, changed_callback, hover_callback):
        super().__init__(parent, style="Mono.Card.TFrame")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.inputs_callback = inputs_callback
        self.changed_callback = changed_callback
        self.hover_callback = hover_callback
        self.data = None
        self.dirty = True
        self._disposed = False
        self._suspend = True
        self._generation = 0
        self._running = False
        self._pending = None
        self._delay_job = None
        self._poll_job = None
        self._queue = queue.Queue()
        self.variables = {}
        self.editors = {}
        self.help_tips = {}
        for key, value in OPTICAL_CONSTANTS_DEFAULTS.items():
            self.variables[key] = (tk.BooleanVar(value=value) if isinstance(value, bool)
                                   else tk.StringVar(value="" if value is None else str(value)))
        self.status = tk.StringVar(value="Select a material. Uses your Henke files; Calc is not required.")
        self.notes = tk.StringVar(value="complex index = n + i k = 1 - delta + i beta; k and beta are the same quantity.")
        self._build_controls()
        self.status_label = ttk.Label(self, textvariable=self.status, style="Mono.Muted.TLabel",
                                      padding=(11,4,11,3), wraplength=780)
        self.status_label.pack(fill="x")
        self.note_label = ttk.Label(self, textvariable=self.notes, style="Mono.Muted.TLabel",
                                    padding=(11,0,11,5), wraplength=780)
        self.note_label.pack(fill="x")
        self.figure = Figure(figsize=(10,6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        toolbar_box = ttk.Frame(self, style="Mono.Card.TFrame")
        toolbar_box.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_box, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.axes = None
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("resize_event", lambda e:self._adapt_plot_layout())
        self.bind("<Configure>", self._resize, add="+")
        self.canvas.get_tk_widget().bind("<Map>", lambda e:self.after_idle(self._sync_pixels), add="+")
        self._placeholder("Optical constants", "Choose a material to inspect its refractive index.\nNo geometry or RCWA calculation is required.")
        self._suspend = False
        self._sync_controls()
        self._poll_job = self.after(70, self._poll)

    def _help(self, parent, text):
        return _pane_help_button(parent, text, self.help_tips)

    def _control_row(self, controls):
        row = ttk.Frame(controls, style="Mono.Card.TFrame")
        row.pack(fill="x", pady=(0,5))
        groups = []
        def reflow(event=None):
            width = max(1,row.winfo_width()-2)
            widths = tuple(max(1,g.winfo_reqwidth()) for g in groups)
            signature = (width,widths)
            if getattr(row,"_flow_signature",None)==signature:return
            row._flow_signature=signature
            r=0;c=0;used=0
            for group,w in zip(groups,widths):
                if c and used+w+8>width:
                    r+=1;c=0;used=0
                group.grid(row=r,column=c,sticky="w",padx=(0,8),pady=1)
                used+=w+8;c+=1
        row.bind("<Configure>",reflow,add="+")
        row.after_idle(reflow)
        return row,groups

    def _control_group(self, row, groups):
        group=ttk.Frame(row,style="Mono.Card.TFrame")
        groups.append(group)
        return group

    def _build_controls(self):
        shell=ttk.Frame(self,style="Mono.Card.TFrame")
        shell.pack(fill="x")
        self._control_scrollbar=ttk.Scrollbar(shell,orient="vertical")
        self._control_canvas=tk.Canvas(shell,height=145,highlightthickness=0,background="white",
                                       yscrollcommand=self._control_scrollbar.set)
        self._control_canvas.pack(side="left",fill="x",expand=True)
        self._control_scrollbar.configure(command=self._control_canvas.yview)
        controls = ttk.Frame(self._control_canvas, style="Mono.Card.TFrame", padding=(11,8,11,2))
        self._control_body=controls
        self._control_window=self._control_canvas.create_window((0,0),window=controls,anchor="nw")
        self._control_canvas.bind("<Configure>",self._control_canvas_resized,add="+")
        controls.bind("<Configure>",lambda e:self._size_controls(),add="+")
        row,groups=self._control_row(controls)
        group=self._control_group(row,groups)
        ttk.Label(group,text="Material",style="Mono.Card.TLabel").pack(side="left",padx=(0,5))
        combo=ttk.Combobox(group,textvariable=self.variables["material"],
                          values=sorted(set(ELEMENT_DATA)|{"B4C"}),width=6,state="readonly")
        combo.pack(side="left");combo.bind("<<ComboboxSelected>>",lambda e:self._input_changed("material"))
        self.editors["material"]=combo
        self._help(group,"MATERIAL\n\nSame materials as the coating layers. B4C uses b.nff and c.nff, never b4c.nff. None is not a material. This viewer does not change PGM settings.").pack(side="left",padx=(3,0))
        group=self._control_group(row,groups)
        ttk.Label(group,text="Density",style="Mono.Card.TLabel").pack(side="left",padx=(0,5))
        entry=ttk.Entry(group,textvariable=self.variables["density_g_cm3"],width=8,style="Mono.Preview.TEntry")
        entry.pack(side="left");self.editors["density_g_cm3"]=entry
        for event in ("<Return>","<FocusOut>"):
            entry.bind(event,lambda e:self._input_changed("density_g_cm3"))
        ttk.Label(group,text="g/cm3",style="Mono.Muted.TLabel").pack(side="left",padx=4)
        ttk.Checkbutton(group,text="Auto",variable=self.variables["density_auto"],style="Mono.Auto.Toolbutton",
                        command=lambda:self._input_changed("density_auto")).pack(side="left")
        self._help(group,"DENSITY\n\nAuto: ELEMENT_DATA density, or B4C density from the Mirror tab. Manual: positive density for this viewer only; it is retained when changing material. Mirror/Grating density overrides are NOT silently inherited. Use the same density for a layer comparison.").pack(side="left",padx=3)
        group=self._control_group(row,groups)
        self.update_button=ttk.Button(group,text="Update plot",style="Mono.Preview.TButton",command=self.request_plot)
        self.update_button.pack(side="left")

        row,groups=self._control_row(controls)
        group=self._control_group(row,groups)
        ttk.Checkbutton(group,text="Use scan range",variable=self.variables["use_scan_range"],
                        command=lambda:self._input_changed("use_scan_range")).pack(side="left")
        self._help(group,"ENERGY RANGE\n\nFollows Energy minimum/maximum on the Scan tab. Turn this off for an independent range without changing the PGM scan. All original table energy points are retained. No extrapolation is performed.").pack(side="left",padx=3)
        for key,label in (("energy_min_eV","E min"),("energy_max_eV","E max")):
            group=self._control_group(row,groups)
            ttk.Label(group,text=label,style="Mono.Card.TLabel").pack(side="left",padx=(0,5))
            edit=ttk.Entry(group,textvariable=self.variables[key],width=8,style="Mono.Preview.TEntry")
            edit.pack(side="left");self.editors[key]=edit
            ttk.Label(group,text="eV",style="Mono.Muted.TLabel").pack(side="left",padx=3)
            self._help(group,label.upper()+"\n\nPositive photon energy in eV. The maximum must exceed the minimum. This field follows the Scan tab while Use scan range is enabled. The requested interval must fit within the available Henke data.").pack(side="left",padx=3)
            for event in ("<Return>","<FocusOut>"):
                edit.bind(event,lambda e,k=key:self._input_changed(k))

        row,groups=self._control_row(controls)
        for side,label,qkey,skey,choices in (
                ("left","Left Y","left_quantity","left_scale",("delta","n")),
                ("right","Right Y","right_quantity","right_scale",("beta","k"))):
            group=self._control_group(row,groups)
            ttk.Label(group,text=label,style="Mono.Card.TLabel").pack(side="left",padx=(0,5))
            box=ttk.Combobox(group,textvariable=self.variables[qkey],values=choices,width=5,state="readonly")
            box.pack(side="left");self.editors[qkey]=box;box.bind("<<ComboboxSelected>>",self._display_changed)
            help_text=("LEFT QUANTITY\n\nDefault delta = 1 - Re(index); n = Re(index). The selection changes only the display; signed source values are retained."
                       if side=="left" else "RIGHT QUANTITY\n\nDefault beta = Im(index). k = beta: exactly the same extinction coefficient, only the label changes. This beta is NOT the PGM diffraction angle.")
            self._help(group,help_text).pack(side="left",padx=(3,5))
            scale=ttk.Combobox(group,textvariable=self.variables[skey],values=("linear","log"),width=7,state="readonly")
            scale.pack(side="left");self.editors[skey]=scale;scale.bind("<<ComboboxSelected>>",self._display_changed)
            self._help(group,label.upper()+" SCALE\n\nIndependent linear or logarithmic scale. Zero/negative values create gaps in Log; they are never made positive or clipped to an artificial floor. Export and mouse readout retain signed values. No material reload or RCWA is performed.").pack(side="left",padx=3)
        group=self._control_group(row,groups)
        ttk.Label(group,text="X: E",style="Mono.Card.TLabel").pack(side="left",padx=(0,5))
        scale=ttk.Combobox(group,textvariable=self.variables["x_scale"],values=("linear","log"),width=7,state="readonly")
        scale.pack(side="left");self.editors["x_scale"]=scale;scale.bind("<<ComboboxSelected>>",self._display_changed)
        self._help(group,"ENERGY AXIS\n\nLinear or logarithmic photon energy. Both Y curves share this X axis. Only the display changes; no material reload or PGM calculation is started.").pack(side="left",padx=3)

        # Wheel scrolling is local to this controls area, not the plot or
        # the left parameter notebook. It is needed only on small/high-DPI views.
        def bind_wheel(widget):
            for event in ("<MouseWheel>","<Button-4>","<Button-5>"):
                widget.bind(event,self._controls_wheel,add="+")
            for child in widget.winfo_children():bind_wheel(child)
        bind_wheel(controls)

    def _controls_wheel(self,event):
        if not self._control_scrollbar.winfo_manager():return
        step=(-1 if getattr(event,"num",None)==4 else 1 if getattr(event,"num",None)==5
              else -1 if getattr(event,"delta",0)>0 else 1)
        self._control_canvas.yview_scroll(step,"units")
        return "break"

    def _control_canvas_resized(self,event):
        self._control_canvas.itemconfigure(self._control_window,width=max(1,event.width))
        self._size_controls()

    def _size_controls(self):
        if self._disposed or not hasattr(self,"_control_body"):return
        requested=self._control_body.winfo_reqheight()
        panel_height=self.winfo_height()
        limit=max(110,int(panel_height*.35)) if panel_height>10 else 200
        target=min(requested,limit)
        if int(float(self._control_canvas.cget("height")))!=target:
            self._control_canvas.configure(height=target)
        if requested>target+2:
            if not self._control_scrollbar.winfo_manager():
                self._control_scrollbar.pack(side="right",fill="y",before=self._control_canvas)
        else:
            self._control_scrollbar.pack_forget()
            self._control_canvas.yview_moveto(0)
        self._control_canvas.configure(scrollregion=self._control_canvas.bbox("all"))

    def settings(self):
        return optical_constants_view_settings({k:v.get() for k,v in self.variables.items()})

    def apply_settings(self, document=None):
        state=optical_constants_view_settings(document)
        self._suspend=True
        try:
            for key,value in state.items():
                self.variables[key].set("" if value is None else value)
        finally:self._suspend=False
        self._sync_controls()
        self.invalidate("Viewer preferences changed.")

    def _sync_controls(self):
        raw=self.inputs_callback()
        material=self.variables["material"].get()
        automatic=self.variables["density_auto"].get()
        if automatic:
            value=(raw.get("b4c_density_g_cm3",2.52) if material=="B4C"
                   else ELEMENT_DATA[material]["density_g_cm3"])
            self.variables["density_g_cm3"].set(str(value))
        self.editors["density_g_cm3"].configure(state="disabled" if automatic else "normal")
        scan=self.variables["use_scan_range"].get()
        for key in ("energy_min_eV","energy_max_eV"):
            if scan:self.variables[key].set(str(raw.get(key,"")))
            self.editors[key].configure(state="disabled" if scan else "normal")

    def _input_changed(self, key=None):
        if self._suspend:return
        if key=="material" and not self.variables["density_auto"].get():
            # Keep an explicitly entered density; it is always visible.
            pass
        self._sync_controls()
        self.invalidate("Material inputs changed.")

    def notify_inputs_changed(self):
        self._sync_controls()
        self.invalidate("Material data or scan settings changed.")

    def invalidate(self, reason):
        if self._disposed:return
        self._generation+=1
        self._pending=None
        self.dirty=True
        self.data=None
        self.status.set(reason + " Waiting for current input.")
        self._placeholder("Optical constants", "Updating material view..." if self.winfo_viewable()
                          else "Open this tab to load the selected material.")
        self.changed_callback()
        if self._delay_job:
            self.after_cancel(self._delay_job);self._delay_job=None
        if self.winfo_viewable():
            self._delay_job=self.after(350,self.request_plot)

    def activate(self):
        if self.dirty and not self._running:
            self.request_plot()
        self._sync_pixels()

    def request_plot(self):
        if self._disposed:return
        if self._delay_job:
            self.after_cancel(self._delay_job);self._delay_job=None
        self._sync_controls()
        self._generation+=1
        token=self._generation
        try:
            request=optical_constants_request(self.inputs_callback(),{k:v.get() for k,v in self.variables.items()})
        except (ValueError,TypeError) as exc:
            self.data=None;self.dirty=False;self._pending=None
            self.status.set("Input error: "+str(exc))
            self._placeholder("Check material inputs",str(exc));self.changed_callback()
            return
        self.data=None;self.dirty=False
        self.status.set(f"Loading {request['material']} | {request['energy_min_eV']:g}-{request['energy_max_eV']:g} eV | no RCWA calculation")
        self._placeholder("Loading optical constants", "Reading Henke/CXRO tables...\nThe interface remains available.")
        self.changed_callback()
        if self._running:
            self._pending=(token,request)
        else:
            self._launch(token,request)

    def _launch(self, token, request):
        self._running=True
        def work():
            try:self._queue.put((token,calculate_material_constants(request),None))
            except Exception as exc:self._queue.put((token,None,str(exc)))
        threading.Thread(target=work, name="SX700-material-viewer", daemon=True).start()

    def _poll(self):
        self._poll_job=None
        if self._disposed:return
        try:
            while True:
                token,data,error=self._queue.get_nowait()
                self._running=False
                if token==self._generation:
                    if error:
                        self.data=None;self.dirty=False
                        self.status.set("Material data error: "+error)
                        self._placeholder("Material data unavailable",error)
                    else:
                        self.data=data
                        density_note="Auto" if data["request"]["density_auto"] else "Manual"
                        files=" + ".join(Path(s["path"]).name for s in data["sources"])
                        self.status.set(f"{data['material']} | density {data['density_g_cm3']:g} g/cm3 ({density_note}) | "
                                        f"{len(data['energy_eV']):,} points | {files}")
                        self.render()
                    self.changed_callback()
                if self._pending:
                    next_token,request=self._pending;self._pending=None
                    if next_token==self._generation:self._launch(next_token,request)
                elif self.dirty and self.winfo_viewable() and not self._delay_job:
                    self._delay_job=self.after(1,self.request_plot)
        except queue.Empty:pass
        if not self._disposed:self._poll_job=self.after(70,self._poll)

    def _display_changed(self, _event=None):
        if self.data is not None:self.render()

    def _reset_mouse_readout(self):
        self.toolbar.set_message("")
        if self.winfo_viewable():
            self.hover_callback("Optical constants | Move over the plot to read energy, delta, beta, n and k.")

    def _clear_axes(self):
        # Clear shared log axes only after restoring linear scales. Some
        # Matplotlib versions reset a twin to xlim=(0,1) during clear().
        for ax in list(self.figure.axes):
            ax.set_xscale("linear")
            ax.set_yscale("linear")
        self.figure.clear()

    def _placeholder(self, title, message):
        import textwrap
        self._clear_axes();self.axes=None
        self.figure.set_layout_engine("constrained")
        ax=self.figure.add_subplot(111);ax.axis("off")
        ax.text(.5,.65,title,ha="center",va="center",fontsize=17,weight="bold",transform=ax.transAxes)
        text="\n".join(textwrap.fill(line,78) for line in str(message).splitlines())
        ax.text(.5,.43,text,ha="center",va="center",fontsize=10,transform=ax.transAxes,wrap=True)
        self.toolbar.update();self._reset_mouse_readout();self.canvas.draw_idle()
        self.notes.set("complex index = n + i k = 1 - delta + i beta; k = beta. Signed values are retained.")

    def render(self):
        if self.data is None:return
        data=self.data;state=self.settings()
        self._clear_axes();self.figure.set_layout_engine("constrained")
        left=self.figure.add_subplot(111);right=left.twinx()
        self.axes=(left,right)
        self.series_artists={}
        symbols={"delta":r"$\delta = 1-n$", "n":r"$n = \mathrm{Re}(\tilde n)$",
                 "beta":r"$\beta = \mathrm{Im}(\tilde n)$", "k":r"$k = \mathrm{Im}(\tilde n)$"}
        notes=[];handles=[]
        for ax,quantity,scale,style in ((left,state["left_quantity"],state["left_scale"],"-"),
                                        (right,state["right_quantity"],state["right_scale"],"--")):
            series,masked=optical_series_for_scale(data[quantity],scale)
            # Separate axes start their colour cycles independently; advance
            # the right cycle once to keep the two default colours distinct.
            line_options = {}
            if ax is right:
                cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
                if len(cycle) > 1:
                    line_options["color"] = cycle[1]
            line,=ax.plot(data["energy_eV"],series,linestyle=style,linewidth=1.5,
                          label=symbols[quantity], **line_options)
            handles.append(line);self.series_artists[quantity]=line
            ax.set_ylabel(symbols[quantity]+" [1]",color=line.get_color(),fontsize=10)
            ax.tick_params(axis="y",labelcolor=line.get_color())
            ax.set_yscale(scale,**({"nonpositive":"mask"} if scale=="log" else {}))
            if scale=="linear":
                ax.ticklabel_format(axis="y",style="sci",scilimits=(-3,4),useOffset=False)
            if series.count()==0:
                ax.set_ylim((1e-8,1.) if scale=="log" else (-1.,1.))
                notes.append(f"{quantity}: no positive values to display on log axis.")
            elif masked:
                notes.append(f"{quantity}: {masked} nonpositive/non-finite points omitted in Log (gaps).")
            ax.format_coord=lambda x,y:optical_constants_readout(self.data,x)
        left.set_xscale(state["x_scale"])
        left.set_xlim(float(data["energy_eV"][0]),float(data["energy_eV"][-1]))
        left.set_xlabel("Photon energy E [eV]")
        left.grid(True,which="major",alpha=.25);right.grid(False)
        left.set_title(f"{data['material']} | Optical constants\nDensity = {data['density_g_cm3']:g} g/cm3",pad=10,fontsize=11)
        left.legend(handles=handles,loc="best",framealpha=.92)
        self.notes.set(" ".join(notes) if notes else
                       "n = 1 - delta; k = beta. Table energies retained; mouse values use loaded f1/f2. No RCWA.")
        self.toolbar.update();self._reset_mouse_readout();self._sync_pixels();self._adapt_plot_layout();self.canvas.draw_idle()

    def _adapt_plot_layout(self):
        if not getattr(self,"axes",None) or self.data is None:
            return
        height=self.canvas.get_tk_widget().winfo_height()
        compact=10 < height < 290
        # A tiny high-DPI canvas needs a shorter title and smaller decorations;
        # the density remains explicitly available in the status and export.
        factor=max(1.0,self.figure.dpi/100.0) if compact else 1.0
        for ax in self.axes:
            ax.tick_params(axis="both",labelsize=(7.5/factor if compact else 9))
            ax.yaxis.label.set_fontsize(8/factor if compact else 10)
            ax.xaxis.label.set_fontsize(8/factor if compact else 10)
            ax.xaxis.get_offset_text().set_fontsize(7/factor if compact else 9)
            ax.yaxis.get_offset_text().set_fontsize(7/factor if compact else 9)
        title=(f"{self.data['material']} | Optical constants" if compact else
               f"{self.data['material']} | Optical constants\nDensity = {self.data['density_g_cm3']:g} g/cm3")
        self.axes[0].set_title(title,fontsize=9/factor if compact else 11,pad=5 if compact else 10)
        legend=self.axes[0].get_legend()
        if legend:
            for text in legend.get_texts():text.set_fontsize(7/factor if compact else 9)

    def _hover(self,event):
        if self.axes is None or event.inaxes not in self.axes:return
        text=optical_constants_readout(self.data,event.xdata)
        if text:self.hover_callback(text)

    def _sync_pixels(self):
        from beamline_core.ui_scaling import fit_tk_canvas_to_widget

        if not self._disposed:
            fit_tk_canvas_to_widget(self.canvas, visible_only=False)

    def _resize(self,event):
        if event.widget is self:
            width=max(200,event.width-24)
            self.status_label.configure(wraplength=width)
            self.note_label.configure(wraplength=width)
            self._size_controls()

    def dispose(self):
        self._disposed=True
        for job in (self._delay_job,self._poll_job):
            if job:
                try:self.after_cancel(job)
                except tk.TclError:pass
        self._delay_job=self._poll_job=None


# ---------------------------------------------------------------------
# Cross sections of completed maps. These routines NEVER invoke a solver.
# ---------------------------------------------------------------------
CROSS_SECTION_SCALES = {"x": "linear", "y": "linear"}
CROSS_SECTION_COLUMNS = {
    1: "geometric_throughput_percent", 2: "mirror_reflectivity_percent",
    3: "grating_efficiency_percent", 4: "mirror_x_grating_percent",
    5: "mirror_x_grating_x_geometry_percent",
}
CROSS_SECTION_YLABELS = {
    1: "Geometric throughput [%]", 2: "Mirror R [%]",
    3: "Grating efficiency [%]", 4: "Optical throughput [%]",
    5: "Total throughput [%]",
}


def cross_section_view_settings(document=None):
    """JSON-safe display settings; absent state keeps older configs compatible."""
    state = {"panel": 5, "c": None,
             "scales": {str(i): dict(CROSS_SECTION_SCALES) for i in MAP_READOUT_FIELDS}}
    if document is None:
        return state
    if not isinstance(document, dict):
        raise ValueError("cross_section_view must be an object.")
    panel = document.get("panel", 5)
    if isinstance(panel, bool) or str(panel) not in tuple(map(str, MAP_READOUT_FIELDS)):
        raise ValueError("Cross section supports only the five result maps (1 to 5).")
    state["panel"] = int(panel)
    if document.get("c") is not None:
        value = float(document["c"])
        if not np.isfinite(value) or value <= 1.0:
            raise ValueError("Cross-section c must be finite and greater than 1.")
        state["c"] = value
    scales = document.get("scales", {})
    if not isinstance(scales, dict):
        raise ValueError("Cross-section scales must be an object.")
    for key, options in scales.items():
        if str(key) not in state["scales"] or not isinstance(options, dict):
            raise ValueError("Invalid cross-section plot or scale settings.")
        for axis, scale in options.items():
            if axis not in CROSS_SECTION_SCALES or scale not in ("linear", "log"):
                raise ValueError(f"Invalid cross-section scale: {axis}={scale!r}")
            state["scales"][str(key)][axis] = scale
    return state


def cross_section_data(result, panel_index, c_value):
    """Cut Z(E,c) at constant c using original map values (not display colors).

    Exactly at a stored row, return that row without interpolation arithmetic.
    Otherwise linearly interpolate the two bracketing c rows. The energy grid
    is unchanged; no extrapolation, smoothing, log transform or physics call.
    Products are sliced as stored, NOT recomputed from interpolated factors.
    """
    if result is None:
        raise ValueError("Run Calc or open a completed result first.")
    if panel_index not in MAP_READOUT_FIELDS:
        raise ValueError("Choose one of the five result maps.")
    e = np.asarray(result["energies"], float)
    cs = np.asarray(result["c_values"], float)
    if (e.ndim != 1 or cs.ndim != 1 or e.size < 2 or cs.size < 1
            or not np.isfinite(e).all() or not np.isfinite(cs).all()
            or np.any(e <= 0) or np.any(np.diff(e) <= 0) or np.any(np.diff(cs) <= 0)):
        raise ValueError("Result energy/c axes must be finite, ordered 1-D arrays.")
    value = float(c_value)
    if not np.isfinite(value) or value < cs[0] or value > cs[-1]:
        raise ValueError(f"c must lie inside the stored result: {cs[0]:g} to {cs[-1]:g}.")
    section, field, factor, short_name, title = MAP_READOUT_FIELDS[panel_index]
    matrix = np.asarray(result[section][field], float)
    if matrix.shape != (cs.size, e.size):
        raise ValueError(f"The stored {field} map has an inconsistent shape.")
    hi = int(np.searchsorted(cs, value, side="left"))
    if hi < cs.size and value == cs[hi]:
        lo = hi
        weight = 0.0
        z = matrix[lo].copy()
    else:
        lo = hi-1
        weight = float((value-cs[lo])/(cs[hi]-cs[lo]))
        # Both coefficients are nonzero here: missing data stay gaps.
        z = (1.0-weight)*matrix[lo] + weight*matrix[hi]
    z *= factor
    return {"energy_eV": e.copy(), "percent": z, "c": value,
            "panel": int(panel_index), "title": title, "short_name": short_name,
            "ylabel": CROSS_SECTION_YLABELS[panel_index],
            "column": CROSS_SECTION_COLUMNS[panel_index],
            "row_lower": lo, "row_upper": hi, "c_lower": float(cs[lo]),
            "c_upper": float(cs[hi]), "weight": weight,
            "interpolated": lo != hi,
            "source_directory": str(result.get("directory", "in-memory result")),
            "polarization": str(result.get("parameters", {}).get("polarization", "?"))}


def cross_section_readout(data, energy):
    """Read original percentages at the nearest stored energy in the cut."""
    if data is None or energy is None or not np.isfinite(energy):
        return ""
    e = data["energy_eV"]
    if not e[0] <= energy <= e[-1]:
        return ""
    i = int(np.searchsorted(e, energy))
    if i == len(e) or (i and energy-e[i-1] <= e[i]-energy):
        i -= 1
    value = data["percent"][i]
    value_text = f"{value:.6g}%" if np.isfinite(value) else "n/a"
    method = "linear c interpolation" if data["interpolated"] else "stored c row"
    return (f"E = {e[i]:.6g} eV | c = {data['c']:.7g} | {data['short_name']} = {value_text}"
            f" | nearest stored energy; {method}")


def export_cross_section(data, filename):
    """Export the selected slice, retaining zeros and untransformed percentages."""
    if data is None:
        raise ValueError("No cross section is available for export.")
    method = (f"Linear interpolation in c: {data['c_lower']:.17g} to {data['c_upper']:.17g}; "
              f"upper-row weight={data['weight']:.17g}" if data["interpolated"]
              else f"Original stored row at c={data['c']:.17g}")
    header = ["pgm_workbench cross section", f"Quantity: {data['title']}",
              f"Source result: {data['source_directory']}", f"Polarization: {data['polarization']}",
              f"c: {data['c']:.17g}", method,
              "Original stored energy grid; no new optical/geometry calculation.",
              "Values in percent. No display log transformation or artificial positive floor.",
              "Map values retained; mechanical clearance warnings do not add a cutoff.",
              f"E_eV\tc\t{data['column']}"]
    np.savetxt(filename, np.column_stack((data["energy_eV"],
               np.full(len(data["energy_eV"]), data["c"]), data["percent"])),
               delimiter="\t", fmt="%.17g", header="\n".join(header))
    return Path(filename)


class CrossSectionPane(ttk.Frame if ttk is not None else object):
    """Interactive 1-D result viewer. Only stored arrays are accessed here."""
    def __init__(self, parent, changed_callback, hover_callback):
        super().__init__(parent, style="Mono.Card.TFrame")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.changed_callback = changed_callback
        self.hover_callback = hover_callback
        self.result = None
        self.data = None
        self._disposed = False
        self._sync = False
        self._job = None
        self._state = cross_section_view_settings()
        self._c = None
        self._bounds = None
        self._initial_c = None
        self._axes_key = None
        self._clamp_note = ""
        self.help_tips = {}
        self.titles = [MAP_READOUT_FIELDS[i][4] for i in MAP_READOUT_FIELDS]
        self.panel_text = tk.StringVar(value=self.titles[-1])
        self.c_var = tk.DoubleVar(value=0.0)
        self.c_text = tk.StringVar(value="")
        self.scale_vars = {key: tk.StringVar(value="Linear") for key in ("x", "y")}
        self.source_text = tk.StringVar(value="Run Calc or open a completed result to display its energy cuts.")
        self.note_text = tk.StringVar(value="A constant-c slice of the selected map. No new RCWA calculation.")
        self._build_controls()
        self.source_label = ttk.Label(self, textvariable=self.source_text, style="Mono.Muted.TLabel",
                                      padding=(11,2,11,2), wraplength=900)
        self.source_label.pack(fill="x")
        self.note_label = ttk.Label(self, textvariable=self.note_text, style="Mono.Muted.TLabel",
                                    padding=(11,0,11,5), wraplength=900)
        self.note_label.pack(fill="x")
        self.figure = Figure(figsize=(10.5,6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        toolbar_box = ttk.Frame(self, style="Mono.Card.TFrame")
        toolbar_box.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_box, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax = self.figure.add_subplot(111)
        self.line, = self.ax.plot([], [], linewidth=1.7)
        self.ax.grid(True, which="major", alpha=.25)
        self.ax.set_xlabel("Photon energy E [eV]")
        self.empty = self.ax.text(.5,.5,"",ha="center",va="center",transform=self.ax.transAxes,
                                  fontsize=11,wrap=True)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("figure_leave_event", lambda e:self._reset_readout())
        self.canvas.mpl_connect("resize_event", lambda e:self._adapt_layout())
        self.canvas.get_tk_widget().bind("<Map>", lambda e:self.after_idle(self._sync_pixels), add="+")
        self.bind("<Configure>", self._resize, add="+")
        self._placeholder()

    def _help(self, parent, text):
        return _pane_help_button(parent, text, self.help_tips)

    def _build_controls(self):
        controls = ttk.Frame(self, style="Mono.Card.TFrame", padding=(11,7,11,3))
        controls.pack(fill="x")
        selection = ttk.Frame(controls, style="Mono.Card.TFrame")
        selection.pack(fill="x", pady=(0,4))
        ttk.Label(selection, text="View", style="Mono.Card.TLabel").pack(side="left", padx=(0,8))
        self.selector = ttk.Combobox(selection, textvariable=self.panel_text, values=self.titles,
                                    width=37, state="readonly")
        self.selector.pack(side="left")
        self.selector.bind("<<ComboboxSelected>>", self._panel_changed)
        self._help(selection, "CROSS SECTION\n\nThe same five quantities as Single plots, in percent versus photon energy at constant c. "
                   "Uses the last completed or loaded result, NOT edited inputs. Products are sliced directly from the stored maps; "
                   "no optical solver is called. Recalculate with Calc to apply changed physical parameters.").pack(side="left", padx=5)
        scales = ttk.Frame(controls, style="Mono.Card.TFrame")
        scales.pack(fill="x", pady=(0,4))
        self.scale_editors = {}
        for key, label in (("x", "X: Energy"), ("y", "Y: Value")):
            ttk.Label(scales, text=label, style="Mono.Card.TLabel").pack(side="left", padx=(0,5))
            editor = ttk.Combobox(scales, textvariable=self.scale_vars[key], values=("Linear", "Log"),
                                  state="readonly", width=7)
            editor.pack(side="left")
            editor.bind("<<ComboboxSelected>>", self._scales_changed)
            self.scale_editors[key] = editor
            self._help(scales, "DISPLAY SCALE\n\nLinear or logarithmic display only; no new calculation. "
                       "Each quantity remembers its own X/Y scales. Zero and nonpositive values are gaps on a log Y axis; "
                       "the original percentages remain in the readout and export.").pack(side="left", padx=(4,12))
        self.reset_button = ttk.Button(scales, text="Reset c", command=self.reset_c,
                                        style="Mono.Preview.TButton", state="disabled")
        self.reset_button.pack(side="left", padx=(0,7))
        ToolTip(self.reset_button, "Reset to Side-view c from the loaded result's parameters, clipped to that result's c range. "
                "Does not change the live Side view, input parameters or stored arrays.")
        self.reset_scales_button = ttk.Button(scales, text="Reset scales", command=self.reset_scales,
                                              style="Mono.Preview.TButton")
        self.reset_scales_button.pack(side="left")
        row = ttk.Frame(controls, style="Mono.Card.TFrame")
        self.slider_row = row
        row.pack(fill="x")
        row.columnconfigure(2, weight=1)
        ttk.Label(row, text="c", style="Mono.Card.TLabel", width=3).grid(row=0,column=0,sticky="w")
        self.minimum = ttk.Label(row,text="--",style="Mono.Muted.TLabel",width=8,anchor="e")
        self.minimum.grid(row=0,column=1,padx=(0,7))
        self.slider = ttk.Scale(row, from_=0., to=1., orient="horizontal", variable=self.c_var,
                                command=self._slider_changed, takefocus=True, state="disabled")
        self.slider.grid(row=0,column=2,sticky="ew",padx=3)
        self.maximum = ttk.Label(row,text="--",style="Mono.Muted.TLabel",width=8)
        self.maximum.grid(row=0,column=3,padx=(7,5))
        self.entry = ttk.Entry(row,textvariable=self.c_text,width=13,justify="right",
                               style="Mono.Preview.TEntry",state="disabled")
        self.entry.grid(row=0,column=4,padx=(5,4),pady=2)
        self.entry.bind("<Return>",self._commit_entry)
        self.entry.bind("<FocusOut>",self._commit_entry)
        self._help(row, "C VALUE\n\nBounds come from the STORED result's c grid. Start/reset uses its Side-view c. "
                   "At stored c values the original row is used; between rows, values are interpolated linearly in c "
                   "(not in log c or log efficiency). No extrapolation. The energy grid is unchanged. "
                   "Drag, enter a value, or use wheel/arrows. Shift: 10x step; Ctrl: 0.1x; Home/End: bounds.").grid(row=0,column=5,padx=(4,0))
        for sequence in ("<MouseWheel>","<Button-4>","<Button-5>","<Left>","<Right>","<Up>","<Down>","<Home>","<End>"):
            self.slider.bind(sequence,self._nudge)

    def settings(self):
        state = cross_section_view_settings(self._state)
        state["c"] = self._c if self._c is not None else self._state["c"]
        return state

    def apply_settings(self, document=None):
        self._state = cross_section_view_settings(document)
        self.panel_text.set(MAP_READOUT_FIELDS[self._state["panel"]][4])
        self._sync_scale_controls()
        if self.result is None:
            self._c = None
            self._placeholder()
        else:
            requested = self._state["c"]
            self._set_c(self._initial_c if requested is None else requested, note_clamp=True)
            self.flush()

    def set_result(self, result, *, geometry_only=False):
        self.selector.configure(values=self.titles[:1] if geometry_only else self.titles)
        if geometry_only:
            self.panel_text.set(self.titles[0])
            self._state["panel"] = 1
            self._sync_scale_controls()
        if result is None:
            self.result = None
            self._c = None
            self.data = None
            self._bounds = None
            self._placeholder()
            return
        # Validate the shared grid and selected map before replacing a usable view.
        cs = np.asarray(result["c_values"], float)
        if cs.ndim != 1 or cs.size == 0:
            raise ValueError("No c axis in this result.")
        cross_section_data(result, self._state["panel"], float(cs[0]))
        previous = self._c if self.result is not None else self._state["c"]
        self.result = result
        self._bounds = (float(cs[0]), float(cs[-1]))
        initial = float(result.get("parameters", {}).get("example_c", cs[0]))
        self._initial_c = float(np.clip(initial if np.isfinite(initial) else cs[0], *self._bounds))
        self._sync = True
        try:
            self.slider.configure(from_=cs[0], to=cs[-1], state="normal" if cs.size > 1 else "disabled")
            self.entry.configure(state="normal")
            self.reset_button.configure(state="normal")
            self.minimum.configure(text=f"{cs[0]:g}")
            self.maximum.configure(text=f"{cs[-1]:g}")
        finally:
            self._sync = False
        self._axes_key = None
        self._set_c(self._initial_c if previous is None else previous, note_clamp=True)
        self.flush()

    def _set_c(self, value, note_clamp=False):
        if self._bounds is None:
            return
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("c must be finite.")
        clipped = float(np.clip(value, *self._bounds))
        self._clamp_note = ("Requested c clipped to the stored result range. "
                            if note_clamp and clipped != value else "")
        self._c = clipped
        self._state["c"] = clipped
        self._sync = True
        try:
            self.c_var.set(clipped)
            self.c_text.set(f"{clipped:.10g}")
        finally:
            self._sync = False
        self._schedule()

    def _slider_changed(self, value):
        if not self._sync and not self._disposed and self.result is not None:
            self._set_c(float(value))

    def _commit_entry(self, _event=None):
        if self._sync or self.result is None or self._disposed:
            return "break"
        try:
            value = float(self.c_text.get().strip().replace(",", "."))
            if not np.isfinite(value) or not self._bounds[0] <= value <= self._bounds[1]:
                raise ValueError("outside stored range")
        except (ValueError, OverflowError):
            self.c_text.set(f"{self._c:.10g}")
            self.note_text.set(f"Invalid c: enter a number from {self._bounds[0]:g} to {self._bounds[1]:g}. Previous cut retained.")
            return "break"
        # Focus changes must not round a higher-precision slider state.
        if self.c_text.get().strip() != f"{self._c:.10g}" or value != float(f"{self._c:.10g}"):
            self._set_c(value)
            self.flush()
        return "break"

    def _nudge(self, event):
        if self.result is None or self._bounds is None:
            return None
        key = getattr(event, "keysym", "")
        if key in ("Home", "End"):
            self._set_c(self._bounds[key == "End"])
            return "break"
        if key in ("Left", "Down") or getattr(event,"num",None) == 5:
            direction = -1
        elif key in ("Right", "Up") or getattr(event,"num",None) == 4:
            direction = 1
        else:
            delta = getattr(event,"delta",0)
            if not delta:
                return None
            direction = 1 if delta > 0 else -1
        step = (self._bounds[1]-self._bounds[0])/500.0
        modifiers = getattr(event,"state",0)
        if modifiers & 0x0001: step *= 10.0
        if modifiers & 0x0004: step *= .1
        self._set_c(self._c+direction*step)
        return "break"

    def reset_c(self):
        if self.result is not None:
            self._set_c(self._initial_c)
            self.flush()

    def reset_scales(self):
        self._state["scales"][str(self._state["panel"])] = dict(CROSS_SECTION_SCALES)
        self._sync_scale_controls()
        self.flush()

    def _panel_changed(self, _event=None):
        self._state["panel"] = self.titles.index(self.panel_text.get())+1
        self._sync_scale_controls()
        self.flush()

    def _sync_scale_controls(self):
        values = self._state["scales"][str(self._state["panel"])]
        for key, var in self.scale_vars.items():
            var.set(values[key].title())

    def _scales_changed(self, _event=None):
        self._state["scales"][str(self._state["panel"])] = {
            key: var.get().lower() for key,var in self.scale_vars.items()}
        self.flush()

    def _schedule(self):
        # Throttle rather than debounce: redraw the latest value while dragging.
        if not self._disposed and self._job is None:
            self._job = self.after(35, self._render)

    def flush(self):
        if self._disposed:
            return
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self._render()

    def _placeholder(self):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self.data = None
        self._axes_key = None
        self.slider.configure(state="disabled")
        self.entry.configure(state="disabled")
        self.reset_button.configure(state="disabled")
        self.minimum.configure(text="--");self.maximum.configure(text="--")
        self.c_text.set("")
        self.ax.set_xscale("linear");self.ax.set_yscale("linear")
        self.ax.set_xlim(0,1);self.ax.set_ylim(0,1)
        self.line.set_data([],[])
        self.ax.set_axis_off()
        self.ax.set_title("Cross section")
        self.empty.set_text("Run Calc or open a completed result.\n\nSelect a map and move c to inspect its values versus energy.")
        self.empty.set_visible(True)
        self.source_text.set("No calculated result is loaded. The controls become available after Calc / Open result.")
        self.note_text.set("Stored map values only. No new RCWA calculation is triggered by this tab.")
        self.toolbar.update();self._reset_readout();self.canvas.draw_idle()
        self.changed_callback()

    def _render(self):
        self._job = None
        if self._disposed or self.result is None or self._c is None:
            return
        index = self._state["panel"]
        self.data = data = cross_section_data(self.result, index, self._c)
        scales = self._state["scales"][str(index)]
        key = (id(self.result), index, scales["x"], scales["y"])
        changed = key != self._axes_key
        self.ax.set_axis_on()
        z = data["percent"]
        masked = ~np.isfinite(z)
        if scales["y"] == "log":
            masked |= z <= 0
        series = np.ma.array(z, mask=masked, copy=True)
        self.line.set_data(data["energy_eV"], series)
        if changed:
            # Safe positive limits before switching to logarithmic axes.
            self.ax.set_xlim(data["energy_eV"][0], data["energy_eV"][-1])
            if scales["y"] == "log": self.ax.set_ylim(1e-6,1.)
            self.ax.set_xscale(scales["x"])
            self.ax.set_yscale(scales["y"], **({"nonpositive":"mask"} if scales["y"] == "log" else {}))
            self.ax.set_xlabel("Photon energy E [eV]")
            self.ax.set_ylabel(data["ylabel"])
            self.ax.grid(True,which="major",alpha=.25)
        valid = z[~masked]
        if scales["y"] == "linear":
            top = max(1e-6, float(np.max(valid))*1.06) if valid.size else 1.0
            bottom = min(0.0,float(np.min(valid))*1.06) if valid.size else 0.0
            self.ax.set_ylim((0.,100.) if index == 1 else (bottom,top))
            self.ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        elif valid.size:
            lo,hi = float(np.min(valid)),float(np.max(valid))
            self.ax.set_ylim(lo/1.15, hi*1.15 if hi > lo else lo*1.5)
        else:
            self.ax.set_ylim(1e-6,1.)
        self.empty.set_visible(not valid.size)
        self.empty.set_text("No positive values on log Y.\nSwitch Y to Linear to show zeros."
                            if scales["y"] == "log" else "No finite values in this slice.")
        self.ax.set_title(f"{data['title']} | c = {data['c']:.7g}",pad=10,fontsize=11)
        self.ax.format_coord = lambda x,y: cross_section_readout(self.data,x)
        source_name = Path(data["source_directory"]).name
        self.source_text.set(f"Stored result: {source_name} | {data['polarization']} polarization | "
                             f"{len(z):,} energy points | c = {self._c:.7g}")
        method = (f"Linear c interpolation between {data['c_lower']:.7g} and {data['c_upper']:.7g}."
                  if data["interpolated"] else f"Original stored row at c = {self._c:.7g}.")
        note = self._clamp_note+method+" No recalculation; uses the loaded result, not edited parameters."
        if np.any(masked):
            note += f" {np.count_nonzero(masked)} nonpositive/nonfinite values omitted from this display; exports retain original values."
        self.note_text.set(note)
        if changed:
            self.toolbar.update()
        self._axes_key = key
        self._reset_readout();self._sync_pixels();self._adapt_layout();self.canvas.draw_idle()
        self.changed_callback()

    def activate(self):
        self._sync_pixels()
        if self._job is not None:
            self.flush()
        else:
            self.canvas.draw_idle()
        self._reset_readout()

    def _reset_readout(self):
        self.toolbar.set_message("")
        if self.winfo_viewable():
            self.hover_callback("Cross section | Move over the curve to read energy, c and the original percentage (nearest stored energy).")

    def _hover(self,event):
        if self.data is not None and event.inaxes is self.ax:
            text = cross_section_readout(self.data,event.xdata)
            if text:
                self.hover_callback(text)
                return
        self._reset_readout()

    def _sync_pixels(self):
        from beamline_core.ui_scaling import fit_tk_canvas_to_widget

        if not self._disposed:
            fit_tk_canvas_to_widget(self.canvas, visible_only=False)

    def _adapt_layout(self):
        compact = self.figure.bbox.height < 280 * self.figure.dpi/100.
        self.ax.tick_params(labelsize=7.5 if compact else 9)
        self.ax.xaxis.label.set_fontsize(8 if compact else 10)
        self.ax.yaxis.label.set_fontsize(8 if compact else 10)
        self.ax.title.set_fontsize(9 if compact else 11)
        self.empty.set_fontsize(8 if compact else 11)

    def _resize(self,event):
        if event.widget is self and hasattr(self,"source_label"):
            width = max(200,event.width-24)
            self.source_label.configure(wraplength=width)
            self.note_label.configure(wraplength=width)

    def dispose(self):
        self._disposed = True
        if self._job is not None:
            try:self.after_cancel(self._job)
            except tk.TclError:pass
            self._job = None
        for tip in self.help_tips.values():
            tip.hide()


class SX700App:
    """Desktop controller; all Tk/Matplotlib interactions stay on the GUI thread."""
    BG = "#eef2f6"
    NAVY = "#13263d"
    BLUE = "#1767b0"
    INK = "#24394f"
    MUTED = "#65788a"

    def __init__(self, root, output_directory=None, *, energy_map=None, beam_profile_request=None,
                 worker_script=None, aperture_inputs=None, workbench=None):
        self.root = root
        self.workbench = workbench
        self.embedded = workbench is not None
        self._rml_ready = False
        self._active_rml_sha = None
        self.energy_map = energy_map
        self.beam_profile_request = beam_profile_request
        self._incident_aperture_inputs = aperture_inputs
        self._incident_aperture = None
        self._effective_aperture = None
        self._incident_aperture_editable = False
        self.worker_script = worker_script
        if not self.embedded:
            self.root.title("pgm_workbench 0.170")
            px, py = self.root.winfo_pointerxy()
            left, top, right, bottom = _tooltip_work_area(self.root, px, py)
            width = max(640, min(1660, right-left-40))
            height = max(480, min(1020, bottom-top-70))
            self.root.geometry(f"{width}x{height}+{left+20}+{top+25}")
            self.root.minsize(min(1180, width), min(700, height))
            self.root.configure(background=self.BG)
        self._suspend = True
        self._closing = False
        self.busy = False
        self.cancel_requested = False
        self.last_error = None
        self.result = None
        self.process = None
        self.event_queue = queue.Queue()
        self.run_id = 0
        self.run_dir = None
        self._map_check_temp = None
        self._map_check_result = None
        self._map_check_targets = ()
        self._poll_job = None
        self._timer_job = None
        self._started = None
        self._last_stage = "Ready"
        self._single_dirty = True
        self._side_job = None
        self._touch_job = None
        self._incident_fit_job = None
        self._grid_parameters = None
        self._touch_key = None
        self.touchdiff_details = None
        self.touchdiff_text = tk.StringVar(value="--")
        self._side_dirty = True
        self._side_sync = False
        self._side_valid = False
        self._side_state = None
        self._side_p = None
        self._side_current = {"energy": None, "c": None, "height": None}
        self._side_bounds = {}
        self._side_pending_inputs = set(SIDEVIEW_INPUT_KEYS)
        self._side_fit_mode = "range"
        self._side_notice = ""
        self.single_views = _single_plot_views()
        if self.embedded:
            for scales in self.single_views.values():
                scales['y'] = 'linear'
        self.variables = {key: tk.BooleanVar(value=DEFAULT_PARAMETERS[key])
                          for key in GEOMETRY_AUTO_FIELDS.values()}
        if self.embedded:
            self.variables.update({key:tk.StringVar(value=self._display_value(key, DEFAULT_PARAMETERS[key]))
                                   for key in RML_GEOMETRY_KEYS})
        self.geometry_auto_buttons = {}
        self.editors = {}
        self.field_labels = {}
        self.rows = {}
        self.config_buttons = []
        if not self.embedded:
            self.output_directory = tk.StringVar(value=str(output_directory or BASE_DIR / "beamline_results" / "monodesign" / "runs"))
        self.status_text = workbench.status if self.embedded else tk.StringVar(value="Ready")
        self.elapsed_text = workbench.elapsed if self.embedded else tk.StringVar(value="Elapsed  --")
        self.remaining_text = workbench.remaining if self.embedded else tk.StringVar(value="Stage remaining  --")
        self.hint_text = tk.StringVar(value="Change parameters, then press Calc. Current results remain tied to their calculation settings.")
        self.hover_text = tk.StringVar(value="Move over an E/c map: X = energy, Y = c, Z = this map's value in percent.")
        self.state_badge = tk.StringVar(value="READY")
        self.stack_text = tk.StringVar()
        self.grating_note = tk.StringVar()
        self.cpu_text = tk.StringVar()
        self.scan_text = tk.StringVar()
        self.optics_source = tk.StringVar(value='Geometry only' if self.embedded else 'Design model')
        self.beam_profile_source = tk.StringVar(value='RML profile' if self.embedded else 'Beam height')
        self.help_buttons = {}
        self.help_tips = {}
        self._make_styles()
        if self.embedded:
            self._build_workbench_layout()
        else:
            self._build_layout()
            self._use_pane_styles(self.root)
        self._suspend = False
        self._sync_geometry_fields()
        self._sync_states()
        self._update_descriptions()
        self._schedule_touchdiff()
        self._schedule_sideview()
        if not self.embedded:
            self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Configure>", self._window_resized, add="+")
        if not self.embedded:
            self.root.bind("<F5>", lambda e: self.start_calculation())
            self.root.bind("<Escape>", lambda e: self.cancel_calculation() if self.busy else None)
        self._poll_job = self.root.after(100, self._poll)
        if not self.embedded:
            self._timer_job = self.root.after(250, self._tick)

    def _make_styles(self):
        style = ttk.Style(self.root)
        if not self.embedded:
            style.theme_use("clam")
        font = self.workbench.font if self.embedded else ("Segoe UI" if sys.platform == "win32" else "DejaVu Sans")
        self.ui_font = font
        if self.embedded:
            style.layout('Design.Plot.TNotebook.Tab', [])
            style.configure('Design.Plot.TNotebook', background='white', borderwidth=0, tabmargins=0)
        if not self.embedded:
            style.configure(".", font=(font, 10), foreground=self.INK, background=self.BG)
        style.configure("Mono.Card.TFrame", background="white")
        style.configure("Mono.Card.TLabel", background="white", foreground=self.INK)
        style.configure("Mono.Muted.TLabel", background="white", foreground=self.MUTED, font=(font,9))
        style.configure("Mono.Section.TLabel", background="white", foreground=self.BLUE, font=(font,10,"bold"))
        style.configure("Mono.TNotebook", background=self.BG, borderwidth=0)
        style.configure("Mono.TNotebook.Tab", padding=(9,7), font=(font,9))
        style.map("Mono.TNotebook.Tab", background=[("selected","white")], foreground=[("selected",self.BLUE)])
        style.configure("Mono.TEntry", fieldbackground="white", padding=5, bordercolor="#d6dfe8")
        style.configure("Mono.TCombobox", padding=4, fieldbackground="white")
        style.map("Mono.TCombobox", fieldbackground=[("readonly","white"),("disabled","#f0f2f5")],
                  foreground=[("disabled","#9aa6b2")])
        style.map("Mono.TEntry", fieldbackground=[("disabled","#f0f2f5")], foreground=[("disabled","#9aa6b2")])
        style.configure("Mono.TCheckbutton", background="white", padding=3)
        style.configure("Mono.TButton", padding=(10,7), background="#f5f8fb", bordercolor="#d6dfe8")
        style.map("Mono.TButton", background=[("active","#e6eef7"),("disabled","#eef2f6")])
        style.configure("Mono.Auto.Toolbutton", padding=(5,3), font=(font,9))
        style.map("Mono.Auto.Toolbutton", background=[("selected", "#dceaf8"), ("disabled", "#eef2f6")],
                  foreground=[("disabled", "#97a4b0"), ("selected", self.BLUE)])
        style.configure("Mono.Preview.TEntry", padding=(5,2))
        style.configure("Mono.Preview.TButton", padding=(8,4))
        style.configure("Mono.Compact.Preview.TEntry", padding=(4,1), font=(font,8))
        style.configure("Mono.Compact.Preview.TButton", padding=(6,2), font=(font,8))
        style.configure("Mono.Help.TButton", padding=(2,1), font=(font,9,"bold"), foreground=self.BLUE)
        style.configure("Mono.Calc.TButton", background=self.BLUE, foreground="white", padding=(14,11),
                        font=(font,11,"bold"), borderwidth=0)
        style.map("Mono.Calc.TButton", background=[("disabled","#92aac1"),("active","#13578f")],
                  foreground=[("disabled","white")])
        style.configure("Mono.Stop.TButton", foreground="#a12c32", padding=(13,11))
        style.configure("Mono.Thin.Horizontal.TProgressbar", troughcolor="#e3eaf1", background=self.BLUE,
                        borderwidth=0, thickness=7)
        style.configure("Mono.Treeview", rowheight=32, font=(font,10), fieldbackground="white", background="white")
        style.configure("Mono.Treeview.Heading", font=(font,10,"bold"), background="#e8eef5", padding=7)

    def _use_pane_styles(self,parent):
        styled = {'TNotebook','TEntry','TCombobox','TButton','TCheckbutton','Treeview'}
        for widget in parent.winfo_children():
            name = widget.winfo_class()
            if name in styled and not widget.cget('style'):
                widget.configure(style='Mono.'+name)
            self._use_pane_styles(widget)

    def _build_workbench_layout(self):
        style = ttk.Style(self.root)
        style.layout('OpticPath.TRadiobutton', style.layout('Toolbutton'))
        style.configure('OpticPath.TRadiobutton', background='white', foreground='#24362d',
                        borderwidth=1, bordercolor='#d9e3d8', lightcolor='#d9e3d8',
                        darkcolor='#d9e3d8', padding=(8,7), anchor='center',
                        font=(self.ui_font,10,'bold'))
        style.map('OpticPath.TRadiobutton',
                  background=[('selected','#dfebdf'),('active','#edf3ec')],
                  foreground=[('disabled','#809485'),('selected','#21563b')],
                  bordercolor=[('focus','#246243'),('selected','#8aac95')])
        style.configure('OpticPath.TLabel', background=self.workbench.BG)
        style.configure('OpticPath.Caption.TLabel', background=self.workbench.BG,
                        foreground='#4c6154', font=(self.ui_font,9))
        style.configure('Inspector.Compact.TButton', anchor='w', font=(self.ui_font,9),
                        padding=(5,4))
        workspace = ttk.Frame(self.root, style='Design.Surface.TFrame', padding=(14,9,14,7))
        workspace.pack(fill='both', expand=True)
        heading = ttk.Frame(workspace, style='Design.Surface.TFrame')
        heading.pack(fill='x')
        ttk.Label(heading, text='MonoDesign', style='OpticPath.TLabel',
                  font=(self.ui_font,17,'bold')).pack(side='left')
        self.design_plot_caption = tk.StringVar(value='PGM · Geometrical limits and optical efficiency')
        ttk.Label(workspace, textvariable=self.design_plot_caption,
                  style='OpticPath.Caption.TLabel').pack(fill='x')
        self.design_plot_actions = tk.Frame(workspace, background=self.workbench.BG)
        self.design_plot_actions.pack(fill='x', pady=(8,8))
        connector = tk.Frame(self.design_plot_actions, background='#adc5b1', height=1)
        connector.place(relx=.02, rely=.5, relwidth=.96)

        self.main_paned = ttk.Panedwindow(workspace, orient='horizontal', style='Design.TPanedwindow')
        self.main_paned.pack(fill='both', expand=True)
        self.right = ttk.Frame(self.main_paned, style='Design.Card.TFrame')
        self.inspector = ttk.Frame(self.main_paned, style='Design.Card.TFrame')
        self.main_paned.add(self.inspector, weight=0)
        self.main_paned.add(self.right, weight=1)
        self.main_paned.bind('<Map>', lambda _event: self.root.after_idle(self._size_workbench_form), add='+')
        self._build_optics_inspector()
        self.param_view = tk.StringVar(value='')
        self.param_body = ttk.Frame(self.inspector, style='Card.TFrame')
        self.pages = {name: ScrollPage(self.param_body, compact=True)
                      for name in ('Scan settings','PGM','Profile')}
        scan = self.pages['Scan settings'].body
        pgm = self.pages['PGM'].body
        self.optics_hint = tk.StringVar()
        ttk.Label(scan, text='Grid detail', style='Mono.Muted.TLabel').pack(anchor='w')
        self.design_grid_detail = tk.StringVar(value=self.workbench.scan_grid_detail.get())
        self.grid_detail_editor = ttk.Combobox(scan, textvariable=self.design_grid_detail,
            values=('Quick','Standard','Fine','Precise','Custom'), state='readonly')
        self.grid_detail_editor.pack(fill='x', pady=(3,7))
        self.grid_detail_editor.bind('<<ComboboxSelected>>',self._grid_detail_changed)
        ToolTip(self.grid_detail_editor,'Quick, Standard and Fine set the shared Energy Maps grid steps. '
                'Precise calculates both optical components at every MonoDesign grid point. '
                'Edit the shared E/c range through the Energy Maps link.')
        ttk.Label(scan, text='Incident beam', style='Mono.Muted.TLabel').pack(anchor='w', pady=(6,0))
        self.beam_selector = ttk.Combobox(scan,textvariable=self.beam_profile_source,state='readonly',
            values=('RML profile','Beam height'))
        self.beam_selector.pack(fill='x',pady=(4,5))
        self.beam_selector.bind('<<ComboboxSelected>>',self._change_profile_source)
        ToolTip(self.beam_selector,'RML profile uses a saved beam before the premirror at the matching '
            'reference point and AU1 opening. The configured beam height is used when no matching profile is available.')
        self.beam_input = ttk.Frame(scan,style='Card.TFrame')
        self.beam_input.pack(fill='x')
        self._create_editor(self.beam_input,PARAMETER_SPECS['beam_height_mm'])
        self.au1_design_caption = tk.StringVar()
        if self._incident_aperture_inputs:
            self._build_incident_aperture_inputs(self.beam_input)
            self._workbench_form_note(scan, textvariable=self.au1_design_caption)
        self.grid_caption = tk.StringVar()
        self._workbench_form_note(scan, textvariable=self.grid_caption)
        self.grid_settings_link = ttk.Button(scan,text='Grid settings…',style='Action.TButton',
                                             command=self.workbench._open_mono_design_grid_settings)
        self.grid_settings_link.pack(anchor='w', pady=(5,0))
        ToolTip(self.grid_settings_link, 'Edit the shared energy and c range in Energy Maps.')
        self.optics_note = self._workbench_form_note(scan, textvariable=self.optics_hint)
        self.rml_caption = tk.StringVar()
        ttk.Label(pgm,text='Active RML optics',style='Section.TLabel').pack(anchor='w')
        self._workbench_form_note(pgm,textvariable=self.rml_caption)
        self._workbench_form_note(pgm,text='Coating optics use the Workbench’s bundled CXRO (Henke) data.')
        ttk.Label(pgm,text='Mechanical dimensions',style='Section.TLabel').pack(anchor='w',pady=(10,0))
        self._workbench_form_note(pgm,text='Dimensions start from the RML where available. Other fields use editable '
                                  'model defaults. Changes apply only to MonoDesign and its Side view. '
                                  'All raytracing uses the RML.')
        for spec in PARAMETER_GROUPS['PGM']:
            key = spec[0]
            if key in RML_GEOMETRY_KEYS or key == 'beam_height_mm':
                continue
            title = {'theta_min_deg':'Travel limits', 'edge_margin_mm':'Clearance'}.get(key)
            if title:
                ttk.Label(pgm,text=title,style='Section.TLabel').pack(anchor='w',pady=(10,0))
            self._create_editor(pgm,spec)
            if key == 'crit_distance':
                self._create_touchdiff_field(pgm)
        self._show_parameter_page()
        self._build_right()

    def _grid_detail_changed(self, event):
        detail = self.design_grid_detail.get()
        if detail != 'Precise':
            self.workbench.scan_grid_detail.set(detail)
            self.workbench._apply_scan_grid_detail(event)
        self._sync_states()

    def _size_workbench_form(self):
        width = self.main_paned.winfo_width()
        if width > 1 and not getattr(self,'_form_sized',False):
            inspector_width = min(round(self.root.winfo_fpixels('1i') * 2.15), width * 3 // 10)
            self.main_paned.sashpos(0, inspector_width)
            self._form_sized = True

    def _build_optics_inspector(self):
        actions = ttk.Frame(self.inspector, style='Card.TFrame', padding=(9,4,9,7))
        actions.pack(side='bottom', fill='x')
        self.calc_button = ttk.Button(actions, text='Run Design', style='Run.TButton',
                                      command=self.start_calculation)
        self.calc_button.pack(fill='x')
        self.cancel_button = ttk.Button(actions, text='Stop', style='Stop.TButton',
                                        command=self.cancel_calculation, state='disabled')
        header = ttk.Frame(self.inspector, style='Card.TFrame', padding=(9,7,9,3))
        header.pack(fill='x')
        ttk.Label(header, text='Inspector', style='Section.TLabel').pack(anchor='w')
        self.inspector_title = tk.StringVar(value='Combined')
        ttk.Label(header, textvariable=self.inspector_title, style='Mono.Card.TLabel',
                  font=(self.ui_font,13,'bold')).pack(fill='x', pady=(3,0))
        self.inspector_readout = tk.StringVar()
        self._workbench_form_note(header,textvariable=self.inspector_readout)
        self.inspect_beam_button = ttk.Button(header, text='View incident beam',
            command=lambda: self.output_tabs.select(self.incident_frame))
        settings = ttk.Frame(self.inspector, style='Card.TFrame', padding=(9,4,9,5))
        settings.pack(fill='x')
        self.setup_page_buttons = {}
        for key, title in (('Scan settings','Scan settings'), ('PGM','Mechanical settings'),
                           ('Profile','RML profile settings')):
            button = ttk.Button(settings, style='Inspector.Compact.TButton',
                                command=lambda page=key: self._toggle_design_setup(page))
            button.pack(fill='x', pady=(0,3))
            self.setup_page_buttons[key] = (title,button)

    def _toggle_design_setup(self, page):
        self.param_view.set('' if self.param_view.get() == page else page)
        self._show_parameter_page()

    def _show_parameter_page(self):
        current = self.param_view.get()
        for name,page in self.pages.items():
            if name == current:
                page.pack(fill='both',expand=True)
            else:
                page.pack_forget()
        if not current:
            self.param_body.pack_forget()
        elif not self.param_body.winfo_manager():
            self.param_body.pack(fill='both',expand=True)
        for name, (title,button) in self.setup_page_buttons.items():
            button.configure(text=('▾  ' if name == current else '▸  ') + title)

    def _sync_optics_inspector(self, index):
        titles = {0:'Side view', 1:'Geometry & losses', 2:'Premirror M2', 3:'Grating', 5:'Combined'}
        self.inspector_title.set(titles[index])
        self.design_map_title.set(self.panel_names[index])
        result = self.result
        values = result['parameters'] if result else {}

        def display(key):
            value = values.get(key)
            if value is not None:
                return f'{value:g}'
            variable = self.variables.get(key)
            return (variable.get().strip() if variable else '') or '—'

        if index == 1:
            profile = (result['summary'].get('incident_profile') or {}) if result else {}
            beam = ('Saved RML profile' if profile else f"Uniform beam · {display('beam_height_mm')} mm") if result else self.beam_profile_source.get()
            readout = beam + '\nGeometrical transmission'
            self.inspect_beam_button.pack(fill='x', pady=(5,0))
        else:
            self.inspect_beam_button.pack_forget()
            if index == 0:
                readout = 'Live PGM geometry'
            elif index == 2:
                readout = f"Optic length · {display('mirror_length_mm')} mm\nM2 reflectivity"
            elif index == 3:
                readout = (f"Line density · {display('groove_density_l_mm')} lines/mm\n"
                           f"Diffraction order · {display('diffraction_order')}")
            else:
                readout = 'Geometry × M2 × Grating'
        self.inspector_readout.set(readout)

    @staticmethod
    def _workbench_form_note(parent, **content):
        note = ttk.Label(parent,style='Muted.TLabel',wraplength=275,justify='left',**content)
        note.pack(fill='x')
        note.bind('<Configure>',lambda event:note.configure(wraplength=max(80,event.width)))
        return note

    def _build_layout(self):
        header = tk.Frame(self.root, bg=self.NAVY, height=68)
        self.brand_header = header
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="SX700", font=(self.ui_font,23,"bold"), bg=self.NAVY, fg="white").pack(side="left",padx=(23,13))
        tk.Label(header, text="PGM WORKBENCH", font=(self.ui_font,12), bg=self.NAVY, fg="#a8bfd5").pack(side="left")
        tk.Label(header, text="0.170  /  Geometry + Optics + RCWA", font=(self.ui_font,10), bg=self.NAVY, fg="#c3d3e3").pack(side="right",padx=24)
        paned = ttk.Panedwindow(self.root, orient="horizontal")
        self.main_paned = paned
        paned.pack(fill="both",expand=True,padx=12,pady=(12,8))
        self.left = ttk.Frame(paned,style="Mono.Card.TFrame",width=480)
        self.right = ttk.Frame(paned,style="Mono.Card.TFrame")
        paned.add(self.left,weight=0)
        paned.add(self.right,weight=1)
        self.root.after_idle(lambda: paned.sashpos(0,480))
        title = ttk.Frame(self.left,style="Mono.Card.TFrame",padding=(16,14,16,8))
        title.pack(fill="x")
        ttk.Label(title,text="Parameters",font=(self.ui_font,15,"bold"),style="Mono.Card.TLabel").pack(side="left")
        ttk.Label(title,text=f"{len(DEFAULT_PARAMETERS)-len(GEOMETRY_AUTO_FIELDS)} inputs",style="Mono.Muted.TLabel").pack(side="right")
        controls = ttk.Frame(self.left,style="Mono.Card.TFrame",padding=(12,0,12,10))
        controls.pack(fill="x")
        for label, command in (("Load...",self.load_settings),("Save...",self.save_settings),("Defaults",self.reset_settings)):
            button = ttk.Button(controls,text=label,command=command)
            button.pack(side="left",expand=True,fill="x",padx=3)
            self.config_buttons.append(button)
        footer = ttk.Frame(self.left,style="Mono.Card.TFrame",padding=14)
        footer.pack(side="bottom",fill="x")
        self.calc_button = ttk.Button(footer,text="Calc",style="Mono.Calc.TButton",command=self.start_calculation)
        self.calc_button.pack(side="left",fill="x",expand=True,padx=(0,8))
        self.cancel_button = ttk.Button(footer,text="Cancel",style="Mono.Stop.TButton",command=self.cancel_calculation,state="disabled")
        self.cancel_button.pack(side="right")
        self.param_tabs = ttk.Notebook(self.left)
        self.param_tabs.pack(fill="both",expand=True,padx=6)
        self.pages = {}
        for category, rows in PARAMETER_GROUPS.items():
            page = ScrollPage(self.param_tabs)
            self.param_tabs.add(page,text=category)
            self.pages[category] = page
            introductions = {
                "Scan": "SCAN DOMAIN\nPlot grid and independent side-view state.",
                "PGM": "SX700 GEOMETRY\nTheta and |Beta| limits are NORMAL angles.\nAuto offsets follow b; edge a follows x and Lm.",
                "Mirror": "COATING STACK\nDisplayed from vacuum to substrate: L3 > L2 > L1.",
                "Grating": "PROFILE + COATING\nOnly relevant fields are enabled. Simple film thickness is active in finite-film mode.",
                "RCWA": "NUMERICAL RESOLUTION\nRCWA nodes and the final plot grid are independent.",
                "Files": "MATERIAL DATA + OUTPUT\nNo optical data are fabricated if a table is missing.",
            }
            ttk.Label(page.body,text=introductions[category],style="Mono.Muted.TLabel",wraplength=355,
                      justify="left").pack(fill="x",pady=(0,14))
            if category == "RCWA":
                ttk.Label(page.body, textvariable=self.cpu_text, style="Mono.Muted.TLabel",
                          wraplength=350, justify="left").pack(fill="x", pady=(0,12))
            for row in rows:
                self._create_editor(page.body,row)
                if row[0] == "crit_distance":
                    self._create_touchdiff_field(page.body)
            if category == "Mirror":
                ttk.Separator(page.body).pack(fill="x",pady=12)
                ttk.Label(page.body,textvariable=self.stack_text,style="Mono.Muted.TLabel",wraplength=350,justify="left").pack(fill="x")
            elif category == "Grating":
                ttk.Separator(page.body).pack(fill="x",pady=12)
                ttk.Label(page.body,textvariable=self.grating_note,style="Mono.Muted.TLabel",wraplength=350,justify="left").pack(fill="x")
            elif category == "Scan":
                ttk.Separator(page.body).pack(fill="x",pady=12)
                ttk.Label(page.body,textvariable=self.scan_text,style="Mono.Muted.TLabel",wraplength=350).pack(fill="x")
            elif category == "Files":
                ttk.Button(page.body,text="Choose Henke folder...",command=self.choose_henke).pack(fill="x",pady=(8,20))
                ttk.Label(page.body,text="OUTPUT DIRECTORY",style="Mono.Section.TLabel").pack(anchor="w")
                output_row = ttk.Frame(page.body,style="Mono.Card.TFrame")
                output_row.pack(fill="x",pady=(6,8))
                self.output_entry = ttk.Entry(output_row,textvariable=self.output_directory)
                self.output_entry.pack(side="left",fill="x",expand=True)
                output_help = ttk.Button(output_row,text="?",width=2,style="Mono.Help.TButton")
                output_help.pack(side="right",padx=(5,0))
                output_tip = ToolTip(output_help,"OUTPUT DIRECTORY\n\nRoot folder for calculation results. Every Calc creates a separate timestamped run folder. Your previous results are not overwritten. Henke tables and RCWA caches use separate folders.")
                output_help.configure(command=output_tip.show)
                self.output_choose = ttk.Button(page.body,text="Choose output folder...",command=self.choose_output)
                self.output_choose.pack(fill="x")
                self.config_buttons.append(self.output_choose)
                ttk.Label(page.body,text="Each Calc saves its result, settings and log in a separate run folder. Use Export data to write a text table.",style="Mono.Muted.TLabel",wraplength=350,justify="left").pack(fill="x",pady=16)
        self._build_right()
        bottom = ttk.Frame(self.root,padding=(17,0,17,7))
        # Reserve the footer BEFORE the expanding pane; otherwise Tk can
        # allocate the last few pixels to it and clip the coordinate readout.
        bottom.pack(side="bottom",fill="x",before=paned)
        self.hover_label=ttk.Label(bottom,textvariable=self.hover_text,font=(self.ui_font,9),foreground=self.MUTED,
                                  wraplength=1120,justify="left")
        self.hover_label.pack(side="left",fill="x",expand=True)
        bottom.bind("<Configure>",lambda event:self.hover_label.configure(wraplength=max(300,event.width-34)),add="+")

    def _build_incident_aperture_inputs(self, parent):
        row = ttk.Frame(parent,style='Card.TFrame',padding=(0,0,0,6))
        self._incident_aperture_row = row
        ttk.Label(row,text='Aperture AU1 [mm]',style='Mono.Muted.TLabel').pack(anchor='w')
        dims = ttk.Frame(row,style='Card.TFrame')
        dims.pack(fill='x')
        self._incident_aperture_entries = []
        for column,(title,variable) in enumerate(zip(('Width','Height'),self._incident_aperture_inputs),1):
            dims.columnconfigure(column,weight=1)
            label = ttk.Label(dims,text=title,style='Card.TLabel')
            label.grid(row=0,column=column,sticky='w',padx=(0,5))
            entry = ttk.Entry(dims,textvariable=variable,width=7,state='disabled')
            entry.grid(row=1,column=column,sticky='ew',padx=(0,5))
            self._incident_aperture_entries.append(entry)
            tip = ('Full clear entrance opening. Shared with Energy Plots, Heatload and Broadband. '
                   'Blank uses the RML opening. Zero closes the aperture.')
            ToolTip(label,tip)
            ToolTip(entry,tip)
        self._incident_aperture_caption = tk.StringVar()
        self._workbench_form_note(row,textvariable=self._incident_aperture_caption)

    def sync_incident_aperture(self,aperture,effective,*,editable):
        self._incident_aperture = aperture
        self._incident_aperture_editable = editable
        if effective != self._effective_aperture:
            self._effective_aperture = effective
            self._schedule_sideview()
        self._sync_incident_aperture_widgets()

    @staticmethod
    def _opening_values(opening):
        return (opening['name'],opening['width_mm'],opening['height_mm']) if opening else None

    def _sync_incident_aperture_widgets(self):
        if not hasattr(self,'_incident_aperture_row'):
            return
        row = self._incident_aperture_row
        if self.beam_profile_source.get()!='RML profile':
            row.pack_forget()
            opening = self._effective_aperture or self._incident_aperture
            self.au1_design_caption.set(
                f'Aperture AU1  {opening["width_mm"]:g} × {opening["height_mm"]:g} mm' if opening else '')
            return
        self.au1_design_caption.set('')
        if not row.winfo_manager():
            row.pack(fill='x')
        opening = self._incident_aperture
        state = 'normal' if opening and self._incident_aperture_editable and not self.busy else 'disabled'
        for entry in self._incident_aperture_entries:
            entry.configure(state=state)
        text = 'No adjustable entrance aperture in this RML.'
        if opening:
            name,width,height = self._opening_values(opening)
            text = f'{name} · RML opening {width:g} × {height:g} mm'
            profile = (self.result['summary'].get('incident_profile') or {}) if self.result else {}
            if (self._effective_aperture and profile.get('rml_sha256') == self._active_rml_sha
                    and self._opening_values(profile.get('aperture')) != self._opening_values(self._effective_aperture)):
                text += '\nRun Design looks for a saved profile at this opening. Otherwise it uses the beam height.'
        self._incident_aperture_caption.set(text)

    def _create_touchdiff_field(self, parent):
        row = ttk.Frame(parent,style="Mono.Card.TFrame")
        row.pack(fill="x",pady=4)
        row.columnconfigure(1,weight=1,minsize=76)
        ttk.Label(row,text="Clearance angle" if self.embedded else "Touchdiff",
                  style="Mono.Card.TLabel",width=19,anchor="w").grid(row=0,column=0,sticky="w",padx=(0,5))
        self.touchdiff_entry = ttk.Entry(row,textvariable=self.touchdiff_text,width=14,justify="right",
                                         state="disabled",takefocus=False)
        self.touchdiff_entry.grid(row=0,column=1,sticky="ew")
        ttk.Label(row,text="deg",style="Mono.Muted.TLabel",width=6).grid(row=0,column=2,sticky="w",padx=(6,0))
        button = ttk.Button(row,text="?",width=2,style="Mono.Help.TButton")
        button.grid(row=0,column=3,sticky="e",padx=(4,0))
        self._touch_help_base = ("TOUCHDIFF [deg]\n\nRead-only geometry diagnostic: abs(Theta - abs(beta)). "
            "Theta and beta are normal angles; signed beta is negative. This is the acute angle between "
            "the mirror and grating surfaces at d = Critical clearance, NOT the current Side view angle. "
            "The boundary is generally a curve, not a single universal angle. Shown: median of exact "
            "clearance crossings sampled across the current Energy/c scan. No RCWA or material files. "
            "Updates automatically after geometry, scan bounds or clearance edits. Output-grid density "
            "does not affect it. -- means no boundary in the scan or an incomplete input. "
            "Collision warnings always use the exact distance, not this representative angle.")
        self.touchdiff_tip = ToolTip(button,self._touch_help_base)
        button.configure(command=self.touchdiff_tip.show)
        ToolTip(self.touchdiff_entry,self._touch_help_base)
        self.touchdiff_row = row

    def _schedule_touchdiff(self):
        if self._closing or self._suspend or not hasattr(self,"touchdiff_entry"):
            return
        if self._touch_job is not None:
            self.root.after_cancel(self._touch_job)
        self._touch_job = self.root.after(80,self._update_touchdiff)

    def _live_geometry_inputs(self, keys):
        raw = {key:self.variables[key].get() for key in keys if key in self.variables}
        if self.embedded:
            if self._grid_parameters is None:
                raise ValueError(self.grid_caption.get())
            raw.update({key:self._grid_parameters[key] for key in keys if key not in raw})
        return raw

    def _update_touchdiff(self):
        self._touch_job = None
        keys = ("mirror_length_mm","grating_length_mm","optic_dx_mm","beam_offset_mm",
                "mirror_grating_axis_dy_mm","mirror_axis_dx_mm","mirror_surface_axis_offset_mm",
                "mirror_downstream_edge_offset_mm","groove_density_l_mm","diffraction_order",
                "energy_min_eV","energy_max_eV","c_min","c_max","crit_distance")
        try:
            values = {key:_parse_parameter(key,value) for key,value in self._live_geometry_inputs(keys).items()}
            signature = tuple(values[key] for key in keys)
            if signature == self._touch_key:
                return
            p = SX700Parameters(**values)
            detail = calculate_touch_diff_details(p)
            value = detail["value_deg"]
            self.touchdiff_text.set(f"{value:.3f}" if np.isfinite(value) else "--")
            self.touchdiff_details = detail
            self._touch_key = signature
            extra = (f"\n\nCurrent range along boundary: {detail['min_deg']:.4f} to {detail['max_deg']:.4f} deg; "
                     f"{detail['crossings']} crossings." if np.isfinite(value) else "\n\n"+detail["status"])
            self.touchdiff_tip.text = self._touch_help_base+extra
        except (ValueError,TypeError,OverflowError,ArithmeticError):
            self._touch_key = None
            self.touchdiff_details = None
            self.touchdiff_text.set("--")
            self.touchdiff_tip.text = self._touch_help_base+"\n\nCurrent inputs are incomplete or invalid."

    def _create_editor(self, parent, spec):
        key,label,kind,unit,tip = spec
        row = ttk.Frame(parent,style="Mono.Card.TFrame")
        row.pack(fill="x",pady=3 if self.embedded else 4)
        row.columnconfigure(1,weight=1,minsize=52 if self.embedded else 76)
        if self.embedded:
            label = {'example_energy_eV':'Profile energy','example_c':'Profile c',
                     'n_energy':'Energy points','n_c':'c points',
                     'crit_distance':'Minimum gap'}.get(key,label)
        stacked = self.embedded
        lab = ttk.Label(row, text=label, style="Mono.Muted.TLabel" if stacked else "Mono.Card.TLabel",
                        width=0 if stacked else 19, anchor="w")
        lab.grid(row=0, column=0, columnspan=3 if stacked else 1, sticky="w", padx=(0,5))
        control_row = 1 if stacked else 0
        control_column = 0 if stacked else 1
        control_span = 2 if stacked else 1
        default = DEFAULT_PARAMETERS[key]
        var = tk.BooleanVar(value=default) if kind == "bool" else tk.StringVar(value=self._display_value(key,default))
        self.variables[key]=var
        if kind == "bool":
            editor=ttk.Checkbutton(row,variable=var)
        elif kind == "workers":
            options = ["Auto"] + [str(i) for i in range(1, min(61, available_cpu_count()) + 1)]
            editor = ttk.Combobox(row, textvariable=var, values=options, state="normal", width=12)
        elif kind in ("material","optional_material","model","profile","direction","polarization"):
            options={
                "material": sorted(set(ELEMENT_DATA)|{"B4C"}),
                "optional_material": ["None"]+sorted(set(ELEMENT_DATA)|{"B4C"}),
                "model": ["simple","multilayer"], "profile": ["blazed","laminar"],
                "direction": ["+1","-1"], "polarization": ["s", "p"],
            }[kind]
            editor=ttk.Combobox(row,textvariable=var,values=options,state="readonly",width=12)
        else:
            if key in GEOMETRY_AUTO_FIELDS:
                holder = ttk.Frame(row, style="Mono.Card.TFrame")
                holder.columnconfigure(0, weight=1)
                holder.grid(row=control_row, column=control_column, columnspan=control_span, sticky="ew")
                editor=ttk.Entry(holder,textvariable=var,width=9,justify="right")
                editor.grid(row=0,column=0,sticky="ew")
                auto_key = GEOMETRY_AUTO_FIELDS[key]
                auto_var = self.variables[auto_key]
                button=ttk.Checkbutton(holder,text="Auto",variable=auto_var,
                                       style="Mono.Auto.Toolbutton",takefocus=True)
                button.grid(row=0,column=1,padx=(4,0))
                self.geometry_auto_buttons[key] = button
                ToolTip(button, tip + "\n\nAuto on: value follows its rule and is read-only. Auto off: start from the displayed value and edit manually. Auto mode is saved with settings.")
                auto_var.trace_add("write",lambda *args,k=auto_key:self._parameter_changed(k))
            else:
                editor=ttk.Entry(row,textvariable=var,width=14,justify="right" if kind != "path" else "left")
        if key not in GEOMETRY_AUTO_FIELDS:
            editor.grid(row=control_row, column=control_column, columnspan=control_span, sticky="ew")
        if unit:
            ttk.Label(row,text=unit,style="Mono.Muted.TLabel",width=4 if stacked or key in GEOMETRY_AUTO_FIELDS else 6,
                      anchor="w").grid(row=control_row,column=2,sticky="w",padx=(6,0))
        help_text = (f"{label}" + (f" [{unit}]" if unit else "") +
                     f"\n{key}\n\n{tip}\n\nDefault: {self._display_value(key,default)}" +
                     ("\n\nGrey with Auto selected: the displayed value is calculated and USED by both preview and Calc. Turn Auto off for manual input."
                      if key in GEOMETRY_AUTO_FIELDS else
                      "\n\nThis grey field is derived and USED by preview and Calc. Change Optics distance x or Mirror length instead."
                      if key == GEOMETRY_DERIVED_EDGE else
                      "\n\nGrey fields are not used in the selected mode. Stored values are retained when switching models."))
        ToolTip(lab,help_text)
        ToolTip(editor,help_text)
        if not self.embedded:
            help_button = ttk.Button(row,text="?",width=2,style="Mono.Help.TButton",takefocus=True)
            help_button.grid(row=0,column=3,sticky="e",padx=(4,0))
            help_tip = ToolTip(help_button,help_text)
            help_button.configure(command=help_tip.show)
            help_button.bind("<FocusIn>",help_tip.schedule,add="+")
            help_button.bind("<FocusOut>",help_tip.hide,add="+")
            help_button.bind("<Escape>",help_tip.hide,add="+")
            self.help_buttons[key] = help_button
            self.help_tips[key] = help_tip
        self.editors[key]=editor
        self.field_labels[key]=lab
        self.rows[key]=row
        var.trace_add("write",lambda *args,k=key:self._parameter_changed(k))

    @staticmethod
    def _display_value(key,value):
        if key == "rcwa_processes" and int(value) == 0:
            return "Auto"
        if value is None:
            return "None" if PARAMETER_SPECS[key][2] == "optional_material" else ""
        if key == "grating_blaze_direction":
            return f"{int(value):+d}"
        if isinstance(value,float):
            return f"{value:g}"
        return str(value)

    def _build_optic_plot_header(self):
        main = ttk.Frame(self.right, style='Mono.Card.TFrame', padding=(12,5,8,7))
        main.pack(fill='x')
        self.design_map_title = tk.StringVar(value='Mirror x grating x geometry')
        ttk.Label(main, textvariable=self.design_map_title, style='Mono.Card.TLabel',
                  font=(self.ui_font,11,'bold')).pack(side='left')
        self.inspector_toggle, _ = self.workbench._build_input_toggle(
            self.main_paned, self.inspector, main)
        self.design_menu_button = ttk.Menubutton(main, text='Views & tools')
        self.design_menu_button.pack(side='right')
        self.refine_button = ttk.Menubutton(main, text='Refine map…', state='disabled')
        self.refine_button.pack(side='right', padx=(0,5))
        from beamline_core.mono_design_grid import DESIGN_REFINEMENT

        levels = tk.Menu(self.refine_button, tearoff=False)
        for level, budget in DESIGN_REFINEMENT.items():
            levels.add_command(label=f'{level} · up to {budget} optical points',
                               command=lambda current=level: self.start_calculation(refine=current))
        self.refine_button.configure(menu=levels)
        ToolTip(self.refine_button, 'Refine areas flagged by Check Map or zoom into an area to refine it.')

        self.open_result_button = ttk.Button(main, text='Open result…', command=self.open_result)
        self.check_map_button = ttk.Button(main, text='Check Map', command=self.check_map, state='disabled')
        self.save_plot_button = ttk.Button(main, text='Export figure…', command=self.save_plot, state='disabled')
        self.export_button = ttk.Button(main, text='Export data…', command=self.export_data, state='disabled')
        self.design_result_caption = tk.StringVar(value='Run Design to calculate the E/c maps.')
        result = ttk.Label(self.right, textvariable=self.design_result_caption, style='Mono.Muted.TLabel',
                           padding=(14,4,12,6))
        result.pack(side='bottom', fill='x')
        self.design_result_tooltip = ToolTip(result, self.design_result_caption.get())

    def _build_optic_path(self):
        self.design_plot_buttons = {}
        self.optic_path_selection = tk.StringVar(value=self.selected_panel.get())
        for column, (index, name) in enumerate((
                (0,'Side view'), (1,'Geometry & losses'), (2,'Premirror M2'),
                (3,'Grating'), (5,'Combined'))):
            panel = self.panel_names[index]
            self.design_plot_actions.columnconfigure(column,weight=1,uniform='optic')
            button = ttk.Radiobutton(self.design_plot_actions, text=name, value=panel,
                variable=self.optic_path_selection, style='OpticPath.TRadiobutton',
                command=lambda selected=index: self._select_optic_view(selected))
            button.grid(row=0,column=column,sticky='ew',padx=(0,12 if index != 5 else 0))
            ToolTip(button, panel)
            if index:
                self.design_plot_buttons[panel] = button
            else:
                self.design_side_button = button

    def _select_optic_view(self, index):
        if index == 0:
            self.output_tabs.select(self.side_frame)
            return
        self.selected_panel.set(self.panel_names[index])
        self.output_tabs.select(self.single_frame)
        self._draw_single()

    def _build_optic_plot_menu(self):
        actions = (self.open_result_button, self.check_map_button, self.export_button, self.save_plot_button)
        menu = tk.Menu(self.design_menu_button, tearoff=False)
        self.design_menu_button.configure(menu=menu)
        for name, view in (
            ('Maps', self.single_frame), ('Side view', self.side_frame), ('Cross section', self.cross_section),
            ('Incident beam', self.incident_frame), ('Run details', self.details),
        ):
            menu.add_command(label=name, command=lambda target=view: self.output_tabs.select(target))
        menu.add_command(label='Plot controls', command=self._toggle_optic_plot_controls)
        menu.add_separator()
        action_items = []
        for button in actions:
            menu.add_command(label=button.cget('text'), command=button.invoke)
            action_items.append((menu.index('end'), button))
        menu.add_separator()
        menu.add_command(label='DCM design', command=lambda: self.workbench._show_mono_design_kind('dcm'))

        def update_menu():
            for index, button in action_items:
                menu.entryconfigure(index, state=button.cget('state'))

        menu.configure(postcommand=update_menu)

    def _toggle_optic_plot_controls(self):
        self.output_tabs.select(self.single_frame)
        toolbar = self.single_plot.toolbar_frame
        if self.scales_row.winfo_manager():
            self.scales_row.pack_forget()
            toolbar.pack_forget()
        else:
            self.scales_row.pack(fill='x', before=self.single_plot)
            toolbar.pack(side='bottom', fill='x', before=self.single_plot.canvas.get_tk_widget())

    def _build_right(self):
        if self.embedded:
            self._build_optic_plot_header()
        else:
            head=ttk.Frame(self.right,style="Mono.Card.TFrame",padding=(18,13,18,9))
            self.results_head = head
            head.pack(fill="x")
            ttk.Label(head,text="Results",font=(self.ui_font,15,"bold"),style="Mono.Card.TLabel").pack(side="left")
            ttk.Label(head,textvariable=self.state_badge,style="Mono.Section.TLabel").pack(side="left",padx=14)
            self.open_result_button=ttk.Button(head,text="Open result...",command=self.open_result)
            self.open_result_button.pack(side="right",padx=(8,0))
            self.save_plot_button=ttk.Button(head,text="Save plot...",command=self.save_plot,state="disabled")
            self.save_plot_button.pack(side="right",padx=(8,0))
            self.export_button=ttk.Button(head,text="Export data...",command=self.export_data,state="disabled")
            self.export_button.pack(side="right",padx=(8,0))
        self.metric_values={}
        self.metric_cards=[]
        self.metric_value_labels=[]
        if not self.embedded:
            self.metrics_frame=ttk.Frame(self.right,style="Mono.Card.TFrame",padding=(14,0,14,6))
            self.metrics_frame.pack(fill="x")
            for index,(key,label) in enumerate((("mirror_reflectivity","MIRROR MAX"),("grating_efficiency","GRATING MAX"),
                                               ("total_efficiency","TOTAL MAX"),("nodes","RCWA NODES"))):
                card=tk.Frame(self.metrics_frame,bg="#f3f6fa",padx=14,pady=9)
                self.metric_cards.append(card)
                card.grid(row=0,column=index,sticky="nsew",padx=4)
                self.metrics_frame.columnconfigure(index,weight=1)
                tk.Label(card,text=label,bg="#f3f6fa",fg=self.MUTED,font=(self.ui_font,8,"bold")).pack(anchor="w")
                value=tk.StringVar(value="--")
                self.metric_values[key]=value
                value_label=tk.Label(card,textvariable=value,bg="#f3f6fa",fg=self.INK,font=(self.ui_font,19,"bold"))
                value_label.pack(anchor="w",pady=(3,0))
                self.metric_value_labels.append(value_label)
        self.run_caption=tk.StringVar(value="Run a design to map the reachable energy and c range.")
        self.run_caption_label=ttk.Label(self.right,textvariable=self.run_caption,style="Mono.Muted.TLabel",padding=(19,3,10,9),
                  wraplength=1000)
        if not self.embedded:
            self.run_caption_label.pack(fill="x")
        if self.embedded:
            self.progress = self.workbench.progress
            self.run_caption_label.bind('<Configure>',lambda event:
                self.run_caption_label.configure(wraplength=max(140,event.width-28)))
        else:
            status=ttk.Frame(self.right,style="Mono.Card.TFrame",padding=(17,8,17,12))
            self.run_status_frame=status
            status.pack(side="bottom",fill="x")
            self.run_hint_label=ttk.Label(status,textvariable=self.hint_text,style="Mono.Muted.TLabel",wraplength=1050)
            self.run_hint_label.pack(fill="x",pady=(0,6))
            self.progress=ttk.Progressbar(status,mode="determinate",maximum=100,style="Mono.Thin.Horizontal.TProgressbar")
            self.progress.pack(fill="x",pady=4)
            line=ttk.Frame(status,style="Mono.Card.TFrame")
            self.run_time_line=line
            line.pack(fill="x",pady=(4,0))
            ttk.Label(line,textvariable=self.status_text,style="Mono.Card.TLabel").pack(side="left")
            ttk.Label(line,textvariable=self.remaining_text,style="Mono.Muted.TLabel").pack(side="right")
            ttk.Label(line,textvariable=self.elapsed_text,style="Mono.Muted.TLabel",padding=(10,0,22,0)).pack(side="right")
        self.output_tabs=ttk.Notebook(self.right, style="Design.Plot.TNotebook" if self.embedded else "Results.TNotebook")
        self.output_tabs.pack(fill="both",expand=True,padx=12)
        if not self.embedded:
            self.dashboard=PlotPane(self.output_tabs,self.hover_text.set)
            self.output_tabs.add(self.dashboard,text="Dashboard")
        self.side_frame=ttk.Frame(self.output_tabs,style="Mono.Card.TFrame")
        self.output_tabs.add(self.side_frame,text="Side view")
        self._build_side_controls(self.side_frame)
        self.side_controls.pack(fill="x")
        self.side_plot=PlotPane(self.side_frame,self.hover_text.set)
        self.side_plot.pack(fill="both",expand=True)
        single_frame=ttk.Frame(self.output_tabs,style="Mono.Card.TFrame")
        self.single_frame=single_frame
        if self.embedded:
            self.output_tabs.insert(0,single_frame,text="Plots")
            self.output_tabs.select(single_frame)
        else:
            self.output_tabs.add(single_frame,text="Single plots")
        self.panel_names=["Side view","Geometric throughput","Mirror reflectivity","Grating efficiency",
                          "Mirror x grating","Mirror x grating x geometry"]
        self.selected_panel=tk.StringVar(value=self.panel_names[-1])
        self.single_panel_names = self._design_panel_names() if self.embedded else self.panel_names[1:]
        if self.embedded:
            self._build_optic_path()
        else:
            selector = ttk.Frame(single_frame, style="Mono.Card.TFrame", padding=8)
            selector.pack(fill="x")
            ttk.Label(selector,text="View",style="Mono.Card.TLabel").pack(side="left",padx=(3,10))
            select = ttk.Combobox(selector,textvariable=self.selected_panel,
                                  values=self.single_panel_names,width=37,state="readonly")
            select.pack(side="left")
            select.bind("<<ComboboxSelected>>",lambda e:self._draw_single())
        # Two rows keep the controls legible at the minimum supported width.
        scales_row = ttk.Frame(single_frame, style="Mono.Card.TFrame", padding=(11,0,8,4))
        self.scales_row = scales_row
        if not self.embedded:
            scales_row.pack(fill="x")
        self.scale_variables = {}
        self.scale_editors = {}
        self.scale_labels = {"x": {"linear": "Linear", "log": "Log"},
                             "y": {"linear": "Linear", "log": "Log"},
                             "z": {"linear": "Linear", "power": "Power (0.5)", "log": "Log"}}
        for key, label in (("x", "X: Energy"), ("y", "Y: c"), ("z", "Z: Color")):
            ttk.Label(scales_row, text=label, style="Mono.Card.TLabel").pack(side="left", padx=(0,5))
            var = tk.StringVar(value=self.scale_labels[key][SINGLE_PLOT_DEFAULT_SCALES[key]])
            editor = ttk.Combobox(scales_row, textvariable=var,
                                 values=list(self.scale_labels[key].values()),
                                 width=11 if key == "z" else 7, state="readonly")
            editor.pack(side="left", padx=(0,15))
            editor.bind("<<ComboboxSelected>>", self._single_scale_changed)
            self.scale_variables[key] = var
            self.scale_editors[key] = editor
            ToolTip(editor, "Display only: changes the selected map without recalculating. "
                    + ("Power keeps gamma=0.5. Log excludes zero values and marks them grey; the hover readout still shows the original percentage."
                       if key == "z" else "Linear and logarithmic axes use exactly the same calculated coordinates and values."))
        self.scale_reset_button = ttk.Button(scales_row, text="Reset scales", command=self._reset_single_scales)
        self.scale_reset_button.pack(side="left")
        self.scale_note_text = tk.StringVar(value="Display only. Each map remembers its own scales; no new calculation.")
        self.scale_note_label=ttk.Label(single_frame, textvariable=self.scale_note_text, style="Mono.Muted.TLabel",
                  wraplength=950, padding=(11,0,10,5))
        if not self.embedded:
            self.scale_note_label.pack(fill="x")
        self.single_plot=PlotPane(single_frame,self.hover_text.set,design_palette=self.embedded)
        self.single_plot.pack(fill="both",expand=True)
        self.cross_section = CrossSectionPane(
            self.output_tabs, self._sync_plot_save_state, self.hover_text.set)
        self.output_tabs.add(self.cross_section, text="Cross section")
        if not self.embedded:
            self.optical_constants = OpticalConstantsPane(
                self.output_tabs, self._material_inputs, self._sync_plot_save_state, self.hover_text.set)
            self.output_tabs.add(self.optical_constants, text="Optical constants")
        if self.embedded:
            from matplotlib.figure import Figure
            from beamline_core.ui_scaling import WorkbenchFigureCanvasTkAgg

            self.incident_frame = ttk.Frame(self.output_tabs,style='Mono.Card.TFrame')
            self.output_tabs.add(self.incident_frame,text='Incident beam')
            profile_page = self.pages['Profile'].body
            for key in ('example_energy_eV','example_c'):
                self._create_editor(profile_page,PARAMETER_SPECS[key])
            self.trace_profile_button = ttk.Button(profile_page,
                text='Trace RML profile',style='Run.TButton',
                command=lambda:self.start_calculation(trace_incident=True))
            self.trace_profile_button.pack(fill='x',pady=(5,0))
            ToolTip(self.trace_profile_button,'Trace the incident beam at this reference point and update the design.')
            self._workbench_form_note(profile_page,
                text='The reference profile determines geometric clipping across the map.')
            self.incident_figure = Figure(figsize=(7,4.2),layout='constrained')
            self.incident_figure.get_layout_engine().set(rect=(.02,.01,.92,.98))
            self.incident_canvas = WorkbenchFigureCanvasTkAgg(self.incident_figure,master=self.incident_frame)
            widget = self.incident_canvas.get_tk_widget()
            widget.pack(fill='both',expand=True)
            for event in ('<Map>','<Configure>'):
                widget.bind(event,self._queue_incident_canvas_fit,add='+')
            self._draw_incident_profile(None)
        self.details=ttk.Frame(self.output_tabs,style="Mono.Card.TFrame",padding=15)
        self.output_tabs.add(self.details,text="Details" if self.embedded else "Run details")
        self.peak_table=ttk.Treeview(self.details,columns=("quantity","maximum","energy","c"),show="headings",height=5)
        for key,title,width in (("quantity","Quantity",190),("maximum","Maximum [%]",102),("energy","Energy [eV]",98),("c","c",66)):
            self.peak_table.heading(key,text=title)
            self.peak_table.column(key,width=width,anchor="w" if key=="quantity" else "e")
        self.peak_table.pack(fill="x",pady=(0,15))
        details_body = ttk.Frame(self.details,style='Mono.Card.TFrame')
        details_body.pack(fill='both',expand=True)
        details_scroll = ttk.Scrollbar(details_body,orient='vertical')
        details_scroll.pack(side='right',fill='y')
        self.details_text=tk.Text(details_body,wrap="word",font=("Consolas",10),bg="white",fg=self.INK,
                                  relief="flat",padx=8,pady=8,state="disabled")
        self.details_text.configure(yscrollcommand=details_scroll.set)
        details_scroll.configure(command=self.details_text.yview)
        self.details_text.pack(fill="both",expand=True)
        details_buttons=ttk.Frame(self.details,style="Mono.Card.TFrame")
        details_buttons.pack(fill="x",pady=(8,0))
        self.open_folder_button=ttk.Button(details_buttons,text="Open run folder",command=self.open_run_folder,state="disabled")
        self.open_folder_button.pack(side="left")
        if not self.embedded:
            log_frame=ttk.Frame(self.output_tabs,style="Mono.Card.TFrame",padding=(0,0,0,5))
            self.log_frame=log_frame
            self.output_tabs.add(log_frame,text="Calculation log")
            log_bar=ttk.Scrollbar(log_frame,orient="vertical")
            log_bar.pack(side="right",fill="y")
            self.log=tk.Text(log_frame,wrap="word",font=("Consolas",10),bg="#17283b",fg="#d9e5f0",
                             insertbackground="white",relief="flat",padx=14,pady=12,state="disabled",
                             yscrollcommand=log_bar.set)
            self.log.pack(fill="both",expand=True)
            log_bar.configure(command=self.log.yview)
        self.output_tabs.bind("<<NotebookTabChanged>>",self._tab_changed)
        if self.embedded:
            self._build_optic_plot_menu()
        else:
            self.output_tabs.bind("<Configure>", self._fit_result_tabs, add="+")
            self.root.after_idle(self._fit_result_tabs)

    def _build_side_controls(self, parent):
        self.side_controls = ttk.Frame(parent, style="Mono.Card.TFrame", padding=(11,4,11,5))
        self.side_controls.columnconfigure(2, weight=1)
        self.side_scale_values={};self.side_entries={};self.side_entry_text={}
        self.side_sliders={};self.side_min_labels={};self.side_max_labels={}
        for row,(key,label,unit) in enumerate((("energy","Energy","eV"),("c","c",""),("height","Height","mm"))):
            ttk.Label(self.side_controls,text=label,style="Mono.Card.TLabel",width=8).grid(row=row,column=0,sticky="w")
            low=ttk.Label(self.side_controls,text="--",style="Mono.Muted.TLabel",width=9,anchor="e")
            low.grid(row=row,column=1,sticky="e",padx=(0,7))
            var=tk.DoubleVar(value=0.)
            slider=ttk.Scale(self.side_controls,from_=0.,to=1.,orient="horizontal",variable=var,
                             command=lambda value,k=key:self._side_slider_changed(k,value),takefocus=True)
            slider.grid(row=row,column=2,sticky="ew",padx=3,pady=2)
            high=ttk.Label(self.side_controls,text="--",style="Mono.Muted.TLabel",width=9)
            high.grid(row=row,column=3,sticky="w",padx=(7,5))
            text=tk.StringVar(value="")
            entry=ttk.Entry(self.side_controls,textvariable=text,width=12,justify="right",style="Mono.Preview.TEntry")
            entry.grid(row=row,column=4,padx=(5,5),pady=2)
            entry.bind("<Return>",lambda event,k=key:self._side_entry_commit(k))
            entry.bind("<FocusOut>",lambda event,k=key:self._side_entry_commit(k))
            ttk.Label(self.side_controls,text=unit,style="Mono.Muted.TLabel",width=3).grid(row=row,column=5,sticky="w")
            question=ttk.Button(self.side_controls,text="?",style="Mono.Help.TButton",width=2)
            question.grid(row=row,column=6,padx=(3,0))
            limits_help = {
                "energy": f"The live preview covers {SIDEVIEW_MIN_ENERGY_EV:g} eV to the scan maximum. ",
                "c": "At c = 1 the grating reflects in order 0. The premirror angle comes from the reference Energy and c. ",
                "height": "The height slider changes the preview. Calculations use the selected incident beam. ",
            }
            tip=ToolTip(question,
                        f"LIVE SIDE-VIEW {label.upper()}\n\n"
                        "Geometry preview of the current inputs. " + limits_help[key] +
                        "Drag, type a value and press Enter, or use the mouse wheel/arrow keys. "
                        "Shift = 10x step; Ctrl = 0.1x step; Home/End = range limits. "
                        "Slider changes are temporary: saved calculations and the configured start values are not overwritten.")
            question.configure(command=tip.show)
            for sequence in ("<MouseWheel>","<Button-4>","<Button-5>","<Left>","<Right>","<Up>","<Down>","<Home>","<End>"):
                slider.bind(sequence,lambda event,k=key:self._side_nudge(k,event))
            self.side_sliders[key]=slider;self.side_scale_values[key]=var
            self.side_entry_text[key]=text;self.side_entries[key]=entry
            self.side_min_labels[key]=low;self.side_max_labels[key]=high
        actions=ttk.Frame(self.side_controls,style="Mono.Card.TFrame")
        actions.grid(row=3,column=0,columnspan=7,sticky="ew",pady=(3,4))
        self.side_reset_button=ttk.Button(actions,text="Reset preview",command=self._reset_sideview,style="Mono.Preview.TButton")
        self.side_reset_button.pack(side="left",padx=(0,6))
        self.side_fit_button=ttk.Button(actions,text="Fit view",command=lambda:self._fit_sideview("current"),style="Mono.Preview.TButton")
        self.side_fit_button.pack(side="left",padx=(0,6))
        self.side_range_button=ttk.Button(actions,text="Fit preview range",command=lambda:self._fit_sideview("range"),style="Mono.Preview.TButton")
        self.side_range_button.pack(side="left",padx=(0,10))
        self.side_lock=tk.BooleanVar(value=True)
        ttk.Checkbutton(actions,text="Lock view while moving",variable=self.side_lock,
                        command=lambda:self._schedule_sideview()).pack(side="left")
        ToolTip(self.side_reset_button,"Restore Energy/c from the Scan inputs and Height from PGM > Beam height (default 1 mm). Values outside their slider ranges are limited with an explicit notice; the input fields and saved results are not changed.")
        ToolTip(self.side_fit_button,"Fit the current physical optics and incident beam. Subsequent motion preserves this view while Lock view is checked.")
        ToolTip(self.side_range_button,"Fit the full energy and c range of the live preview. Pan and zoom are also available in the Matplotlib toolbar.")
        self.side_status=tk.Label(self.side_controls,text="Geometry preview is available before Calc.",anchor="w",justify="left",
                                   bg="#f1f6fb",fg="#365571",padx=8,pady=5,font=(self.ui_font,9),wraplength=850)
        self.side_status.grid(row=4,column=0,columnspan=7,sticky="ew")
        self.side_controls.bind("<Configure>",lambda event:self.side_status.configure(wraplength=max(300,event.width-32)),add="+")

    @staticmethod
    def _side_number(value):
        return f"{float(value):.8f}".rstrip("0").rstrip(".")

    def _schedule_sideview(self, changed_key=None):
        if self._closing or self._suspend or not hasattr(self,"side_controls"):
            return
        if changed_key is not None:
            self._side_pending_inputs.add(changed_key)
            if changed_key in SIDEVIEW_GEOMETRY_KEYS or changed_key in ("energy_min_eV","energy_max_eV","c_min","c_max"):
                self._side_fit_mode="range"
        self._side_dirty=True
        # Coalesce bursts, do not continually reset the timer during a drag.
        if self._side_job is None:
            self._side_job=self.root.after(35,self._refresh_sideview)

    def _side_slider_changed(self, key, value):
        if self._side_sync or self._suspend or self._closing:
            return
        number=float(value)
        if not math.isfinite(number):
            return
        if key in self._side_bounds:
            number=float(np.clip(number,*self._side_bounds[key]))
        self._side_current[key]=number
        self.side_entry_text[key].set(self._side_number(number))
        self._side_notice=""
        self._schedule_sideview()

    def _side_entry_commit(self, key):
        if self._side_sync or self._suspend or self._closing:
            return "break"
        try:
            value=float(self.side_entry_text[key].get().strip().replace(",","."))
            low,high=self._side_bounds[key]
            if not math.isfinite(value) or not low<=value<=high:
                raise ValueError(f"{key}: enter a value from {low:g} to {high:g}.")
        except (ValueError,KeyError) as exc:
            self.side_status.configure(text=str(exc) or "Enter a valid number.",bg="#fff0f0",fg="#a51e2c")
            if self._side_current.get(key) is not None:
                self.side_entry_text[key].set(self._side_number(self._side_current[key]))
            return "break"
        self._side_sync=True
        try:self.side_scale_values[key].set(value)
        finally:self._side_sync=False
        self._side_current[key]=value
        self._side_notice=""
        self._schedule_sideview()
        return "break"

    def _side_nudge(self, key, event):
        if key not in self._side_bounds or not self._side_valid:return "break"
        low,high=self._side_bounds[key]
        value=self._side_current[key]
        keysym=getattr(event,"keysym","")
        if keysym=="Home":value=low
        elif keysym=="End":value=high
        else:
            if keysym in ("Left","Down"):direction=-1
            elif keysym in ("Right","Up"):direction=1
            elif getattr(event,"num",None)==4:direction=1
            elif getattr(event,"num",None)==5:direction=-1
            else:
                delta=getattr(event,"delta",0)
                direction=1 if delta>0 else -1 if delta<0 else 0
            step=(high-low)/1000.
            modifiers=getattr(event,"state",0)
            if modifiers & 1:step*=10.
            if modifiers & 4:step*=.1
            value=float(np.clip(value+direction*step,low,high))
        self._side_sync=True
        try:self.side_scale_values[key].set(value)
        finally:self._side_sync=False
        self._side_slider_changed(key,value)
        return "break"

    def _reset_sideview(self):
        self._side_pending_inputs.update(("example_energy_eV","example_c","beam_height_mm"))
        self._side_notice=""
        self._schedule_sideview()

    def _fit_sideview(self, mode):
        self._side_fit_mode=mode
        self._schedule_sideview()

    def _refresh_sideview(self):
        if self._side_job is not None:
            try:self.root.after_cancel(self._side_job)
            except tk.TclError:pass
        self._side_job=None
        if self._closing:return
        visible=self._sideview_is_visible()
        changes=set(self._side_pending_inputs)
        try:
            if self.embedded and not self._rml_ready:
                raise ValueError(self.rml_caption.get())
            raw = self._live_geometry_inputs(SIDEVIEW_INPUT_KEYS)
            p,values=sideview_parameters_from_inputs(raw)
            profile = None
            rml_beam = self.beam_profile_source.get()=='RML profile'
            if rml_beam:
                saved = self.result['summary'].get('incident_profile') if self.result else None
                if (saved and saved.get('rml_sha256') == self._active_rml_sha
                        and self._opening_values(saved.get('aperture')) == self._opening_values(self._effective_aperture)
                        and saved['energy_eV'] == values['example_energy_eV'] and saved['c'] == values['example_c']
                        and self.result['parameters']['groove_density_l_mm'] == values['groove_density_l_mm']):
                    profile = saved
                if profile:
                    values['beam_height_mm'] = 2.*max(abs(profile['y_mm'][0]),abs(profile['y_mm'][-1]))
        except (ValueError,tk.TclError,TypeError) as exc:
            self._side_valid=False
            self._side_state=None
            message="Preview paused: "+str(exc)
            self.side_status.configure(text=message,bg="#fff0f0",fg="#a51e2c")
            for widget in (*self.side_sliders.values(),*self.side_entries.values()):widget.configure(state="disabled")
            if visible:
                self.side_plot.show_live_error(message)
                self.save_plot_button.configure(state="disabled")
            return
        self._side_valid=True;self._side_p=p
        self._side_pending_inputs.clear()
        energy_range = SIDEVIEW_MIN_ENERGY_EV,max(SIDEVIEW_MIN_ENERGY_EV,p.energy_max_eV)
        self._side_bounds={"energy":energy_range,"c":(1.,p.c_max),
                           "height":(0.,max(10.,values['beam_height_mm']))}
        notices=[]
        try:
            focused_widget = self.root.focus_get()
        except (KeyError, tk.TclError):
            # An open Tcl-only Combobox popdown need not have a Python widget.
            focused_widget = None
        self._side_sync=True
        try:
            for key,example_key in (("energy","example_energy_eV"),("c","example_c"),("height","beam_height_mm")):
                low,high=self._side_bounds[key]
                value=(float(values[example_key]) if self._side_current[key] is None or example_key in changes
                       else self._side_current[key])
                if key=='height' and profile:
                    value = values['beam_height_mm']
                clipped=float(np.clip(value,low,high))
                if clipped!=value:
                    notices.append(f"{key} {value:g} outside slider range; preview limited to {clipped:g}.")
                self._side_current[key]=clipped
                state = 'disabled' if key=='height' and profile else 'normal'
                self.side_sliders[key].configure(from_=low,to=high,state=state)
                self.side_scale_values[key].set(clipped)
                # Do not interrupt a partially typed manual input while focus is there.
                if focused_widget!=self.side_entries[key] or changes:
                    self.side_entry_text[key].set(self._side_number(clipped))
                self.side_entries[key].configure(state=state)
                self.side_min_labels[key].configure(text=f"{low:g}")
                self.side_max_labels[key].configure(text=f"{high:g}")
        finally:self._side_sync=False
        if notices:self._side_notice=" ".join(notices)
        if not visible:
            self._side_dirty=True
            return
        # Use the preview bounds and height without editing the scan inputs.
        from dataclasses import replace
        p = replace(p, energy_min_eV=energy_range[0], energy_max_eV=energy_range[1],c_min=1.,
                    beam_height_mm=self._side_current["height"])
        if profile:
            p.incident_profile = profile
        self._side_p = p
        mode=self._side_fit_mode
        if not self.side_lock.get() and mode is None:mode="current"
        alpha,beta = solve_alpha_beta(values["example_energy_eV"],values["example_c"],p)
        reference_theta = .5*(alpha-beta)
        state=self.side_plot.draw_live_sideview(p,self._side_current["energy"],self._side_current["c"],
                                                fit_mode=mode,zero_order_theta=reference_theta)
        self._side_state=state
        self._side_fit_mode=None;self._side_dirty=False
        if not state["physical"]:
            status=state["message"]
            bg,fg="#fff0f0","#a51e2c"
        elif state["collision"]:
            status=(f"collision warning!   d = {state['clearance_mm']:.4f} mm < crit_distance = {p.crit_distance:.4f} mm. "
                    "Mechanically inadmissible; displayed Geometry % does not include a clearance cut.")
            if state["angle_warnings"]:status+="  ANGLE LIMIT: "+"; ".join(state["angle_warnings"])
            bg,fg="#fff0f0","#a51e2c"
        elif state["angle_warnings"]:
            status="ANGLE LIMIT: "+"; ".join(state["angle_warnings"])+". Geometry throughput = 0%."
            bg,fg="#fff5e4","#8a5309"
        else:
            status=(f"Live geometry: {state['throughput_percent']:.2f}% pass / {state['loss_percent']:.2f}% loss. "
                    f"Clearance {state['clearance_mm']:.4f} mm >= {p.crit_distance:g} mm. "
                    f"h_in {state['input_height_mm']:.3f} / h_out {state['output_height_mm']:.3f} mm. "
                    "Preview only; Calc uses PGM inputs.")
            bg,fg=("#edf7f1","#216249") if state['throughput_percent']>=100-1e-8 else ("#fff5e4","#8a5309")
        notice = 'Uniform beam preview until a matching incident profile is loaded.' if rml_beam and not profile else self._side_notice
        if notice:status+="  "+notice
        self._side_status_text = status
        if not state.get("physical",False):
            compact_status = state.get("message","No physical solution")
        elif state["collision"]:
            compact_status = (f"collision warning!  d {state['clearance_mm']:.4f} < {p.crit_distance:g} mm"
                              + (" | ANGLE LIMIT" if state["angle_warnings"] else ""))
        elif state["angle_warnings"]:
            compact_status = "ANGLE LIMIT | " + "; ".join(state["angle_warnings"])
        else:
            compact_status = (f"Pass {state['throughput_percent']:.2f}% | Loss {state['loss_percent']:.2f}% | "
                              f"d {state['clearance_mm']:.3f} mm | Geometry preview only")
        if notice:
            compact_status += " | " + notice
        if state['zero_order'] and state['physical']:
            status = "Order 0 at the reference premirror angle. " + status
            compact_status = "Order 0 | " + compact_status
        self._side_compact_status = compact_status
        self.side_status.configure(text=compact_status if getattr(self,"_chrome_compact",False) else status,bg=bg,fg=fg)
        self.save_plot_button.configure(state="normal")

    def _fit_result_tabs(self, _event=None):
        """Keep all seven full tab labels legible at narrow window widths."""
        if self.embedded or self._closing or not hasattr(self,"output_tabs"):
            return
        from tkinter import font as tkfont
        width = self.output_tabs.winfo_width()
        if width < 100:
            return
        labels = [self.output_tabs.tab(t,"text") for t in self.output_tabs.tabs()]
        selected = (7,2)
        for size, padding in ((9,9),(9,4),(8,4),(8,2),(7,2)):
            font = tkfont.Font(root=self.root, family=self.ui_font, size=size)
            required = sum(font.measure(label)+2*padding+8 for label in labels)+12
            if required <= width:
                selected = (size,padding)
                break
        if selected != getattr(self,"_result_tab_style",None):
            size,padding = selected
            ttk.Style(self.root).configure("Results.TNotebook.Tab",
                font=(self.ui_font,size),padding=(padding,7))
            self._result_tab_style = selected

    def _window_resized(self, event):
        if event.widget is self.root and not self._closing:
            self._sync_preview_chrome()

    def _sync_preview_chrome(self):
        """Fixed Results area in every tab; compactness depends ONLY on window size."""
        if not hasattr(self,"output_tabs") or not hasattr(self,"run_caption_label"):
            return
        compact = self.root.winfo_height() < 900
        if self.embedded:
            if compact != getattr(self,'_chrome_compact',None):
                self._chrome_compact = compact
                if hasattr(self,'_side_status_text'):
                    self.side_status.configure(text=self._side_compact_status if compact else self._side_status_text)
            return
        if compact and self.brand_header.winfo_manager():
            self.brand_header.pack_forget()
        elif not self.embedded and not compact and not self.brand_header.winfo_manager():
            self.brand_header.pack(fill="x",before=self.main_paned)
        if not self.metrics_frame.winfo_manager():
            self.metrics_frame.pack(fill="x",before=self.output_tabs)
        if not self.run_caption_label.winfo_manager():
            self.run_caption_label.pack(fill="x",before=self.output_tabs)
        if not self.run_status_frame.winfo_manager():
            self.run_status_frame.pack(side="bottom",fill="x",before=self.output_tabs)
        if compact != getattr(self,"_chrome_compact",None):
            self._chrome_compact = compact
            self.results_head.configure(padding=(18,6,18,4) if compact else (18,13,18,9))
            for card,label in zip(self.metric_cards,self.metric_value_labels):
                card.configure(pady=3 if compact else 9)
                label.configure(font=(self.ui_font,15 if compact else 19,"bold"))
            self.metrics_frame.configure(padding=(14,0,14,3 if compact else 6))
            self.run_caption_label.configure(padding=(19,2,10,4) if compact else (19,3,10,9))
            self.run_status_frame.configure(padding=(17,3,17,5) if compact else (17,8,17,12))
            self.progress.pack_configure(pady=2 if compact else 4)
            self.run_time_line.pack_configure(pady=(2 if compact else 4,0))
            for entry in self.side_entries.values():
                entry.configure(style="Mono.Compact.Preview.TEntry" if compact else "Mono.Preview.TEntry",
                                font=(self.ui_font,8 if compact else 10))
                entry.grid_configure(pady=1 if compact else 2)
            for button in (self.side_reset_button,self.side_fit_button,self.side_range_button):
                button.configure(style="Mono.Compact.Preview.TButton" if compact else "Mono.Preview.TButton")
            self.side_status.configure(font=(self.ui_font,8 if compact else 9),pady=3 if compact else 5)
            if hasattr(self,"_side_status_text"):
                self.side_status.configure(text=self._side_compact_status if compact else self._side_status_text)
            if compact:
                self.run_hint_label.pack_forget()
            elif not self.run_hint_label.winfo_manager():
                self.run_hint_label.pack(fill="x",pady=(0,6),before=self.progress)

    def _sync_geometry_fields(self):
        previous = self._suspend
        self._suspend = True
        def parsed(key):
            value = _parse_parameter(key, self.variables[key].get())
            if value is None:
                raise ValueError(key)
            return value
        try:
            rules = {
                "mirror_grating_axis_dy_mm": lambda: parsed("beam_offset_mm")/2.0,
                "mirror_axis_dx_mm": lambda: 0.0,
                "mirror_surface_axis_offset_mm": lambda: parsed("beam_offset_mm"),
                GEOMETRY_DERIVED_EDGE: lambda: parsed("optic_dx_mm")-parsed("mirror_length_mm")/2.0,
            }
            for key, rule in rules.items():
                if key in GEOMETRY_AUTO_FIELDS and not self.variables[GEOMETRY_AUTO_FIELDS[key]].get():
                    continue
                try:
                    text = format(rule(), ".15g")
                except (ValueError, TypeError, OverflowError):
                    text = ""
                if self.variables[key].get() != text:
                    self.variables[key].set(text)
                    self._side_pending_inputs.add(key)
        finally:
            self._suspend = previous

    def _set_editor_enabled(self,key,enabled):
        editor=self.editors[key]
        state="readonly" if isinstance(editor,ttk.Combobox) and key != "rcwa_processes" else "normal"
        editor.configure(state=state if enabled and not self._controls_busy() else "disabled")
        self.field_labels[key].configure(foreground=self.INK if enabled else "#97a4b0")

    def _controls_busy(self):
        return self.busy or (self.embedded and (self.workbench.busy or self.workbench._cooling_running))

    def sync_rml(self, parameters, caption, optics_unavailable=(), rml_sha=None):
        self._rml_ready = parameters is not None
        new_rml = rml_sha != self._active_rml_sha
        self._active_rml_sha = rml_sha
        self._optics_unavailable = tuple(optics_unavailable)
        self.rml_caption.set(caption)
        if parameters is not None:
            self._suspend = True
            try:
                if new_rml:
                    for key in ('optic_dx_mm','beam_offset_mm'):
                        self.variables[key].set(self._display_value(key,DEFAULT_PARAMETERS[key]))
                for key,value in parameters.items():
                    if new_rml or key in RML_GEOMETRY_KEYS:
                        self.variables[key].set(self._display_value(key,value))
            finally:
                self._suspend = False
        self._sync_geometry_fields()
        self._schedule_touchdiff()
        self._schedule_sideview()

    def _sync_states(self):
        active = parameter_activity({key: var.get() for key,var in self.variables.items()})
        busy = self._controls_busy()
        if self.embedded:
            self._sync_incident_aperture_widgets()
            show_profile = self.beam_profile_source.get() == 'RML profile'
            profile_button = self.setup_page_buttons['Profile'][1]
            if show_profile and not profile_button.winfo_manager():
                profile_button.pack(fill='x', pady=(0,3))
            elif not show_profile:
                profile_button.pack_forget()
                if self.param_view.get() == 'Profile':
                    self._toggle_design_setup('Profile')
            controls_state = 'disabled' if busy else 'readonly'
            if self.design_grid_detail.get() != 'Precise':
                shared_detail = self.workbench.scan_grid_detail.get()
                if self.design_grid_detail.get() != shared_detail:
                    self.design_grid_detail.set(shared_detail)
            self.grid_detail_editor.configure(state=controls_state)
            self.beam_selector.configure(state=controls_state)
            error = '\n'.join(self._optics_unavailable) if self._rml_ready else None
            grid_error = self._update_workbench_grid()
            self.optics_hint.set(error or ('' if self._rml_ready else self.rml_caption.get()))
            if self.optics_hint.get() and not self.optics_note.winfo_manager():
                self.optics_note.pack(fill='x', pady=(5,0))
            elif not self.optics_hint.get():
                self.optics_note.pack_forget()
            if busy and self.busy:
                if not self.cancel_button.winfo_manager():
                    self.cancel_button.pack(fill='x', pady=(4,0))
            else:
                self.cancel_button.pack_forget()
            self.calc_button.configure(state='normal' if self._rml_ready and not busy and not error and not grid_error else 'disabled')
            self.trace_profile_button.configure(state=self.calc_button.cget('state'))
            has_design = not busy and self._matching_design_result(refinable=True)
            self.refine_button.configure(state='normal' if has_design else 'disabled')
            self.check_map_button.configure(state='normal' if has_design and not error else 'disabled')
        for key in self.editors:
            self._set_editor_enabled(key, active[key])
        for button in self.geometry_auto_buttons.values():
            button.configure(state="disabled" if busy else "normal")
        if not self.embedded:
            self.output_entry.configure(state="disabled" if busy else "normal")
        for button in self.config_buttons:
            button.configure(state="disabled" if busy else "normal")
        self.open_result_button.configure(state="disabled" if busy else "normal")
        self._sync_preview_chrome()

    def _change_profile_source(self,_event=None):
        self._sync_states()
        self._schedule_sideview('beam_height_mm')

    def _parameter_changed(self,key):
        if self._suspend:
            return
        if key.startswith("mirror_simple_material") and self.variables[key].get().strip().lower() in ("none", ""):
            index=key[-1]
            self._suspend=True
            self.variables["mirror_simple_thickness"+index+"_nm"].set("0")
            self._suspend=False
        self._sync_geometry_fields()
        self._sync_states()
        self._update_descriptions()
        if key in SIDEVIEW_INPUT_KEYS:
            self._schedule_sideview(key)
            self._schedule_touchdiff()
        if key in OPTICAL_CONSTANTS_INPUT_KEYS and hasattr(self, "optical_constants"):
            self.optical_constants.notify_inputs_changed()
        if self.result is not None and not self.busy:
            self.state_badge.set("EDITED")
            self.hint_text.set("Parameters changed. Displayed results still belong to the previous calculation; press Calc to update.")

    def _update_descriptions(self):
        if self.embedded:
            return
        try:
            ne=int(float(self.variables["n_energy"].get()))
            nc=int(float(self.variables["n_c"].get()))
            self.scan_text.set(f'{ne:,} energy × {nc:,} c points')
        except (ValueError,TypeError):
            self.scan_text.set("Enter the desired final plot-grid dimensions.")
        try:
            from types import SimpleNamespace
            cpu_p = SimpleNamespace(
                rcwa_processes=_parse_parameter("rcwa_processes", self.variables["rcwa_processes"].get()),
                rcwa_auto_max_processes=int(self.variables["rcwa_auto_max_processes"].get()),
                rcwa_harmonics=int(self.variables["rcwa_harmonics"].get()),
                rcwa_c_nodes=int(self.variables["rcwa_c_nodes"].get()),
                rcwa_conformal_z_slices=int(self.variables["rcwa_conformal_z_slices"].get()),
                rcwa_blaze_slices=int(self.variables["rcwa_blaze_slices"].get()))
            info = resolve_rcwa_processes(cpu_p)
            self.cpu_text.set(
                f"Detected: {info['available_logical_cpus']} usable logical CPUs.\n"
                f"{info['mode']}: up to {info['processes']} RCWA processes.\n"
                "Each process handles independent energies; 1 BLAS thread per process.\n"
                "Cache hits need no process pool. Manual: enter a number (1 = serial).")
        except (ValueError, TypeError, OverflowError):
            self.cpu_text.set("Processes: Auto or a positive integer. Auto limit must be >= 1.")
        stack=[]
        for index in (3,2,1):
            material=self.variables[f"mirror_simple_material{index}"].get()
            thick=self.variables[f"mirror_simple_thickness{index}_nm"].get()
            if material.lower() not in ("none",""):
                stack.append(f"L{index}: {material} ({thick} nm)")
        if self.variables["mirror_model"].get() == "multilayer":
            self.stack_text.set("Mirror ML, vacuum to substrate:\nVacuum\n[" +
                self.variables["mirror_ml_material1"].get()+" ("+self.variables["mirror_ml_thickness1_nm"].get()+" nm) / "+
                self.variables["mirror_ml_material2"].get()+" ("+self.variables["mirror_ml_thickness2_nm"].get()+" nm)] x "+
                self.variables["mirror_ml_periods"].get()+"\n"+self.variables["mirror_substrate"].get()+
                " (semi-infinite)\nMirror convention retained: material 1 is the top layer.")
        else:
            self.stack_text.set("Simple stack, vacuum to substrate:\nVacuum\n"+"\n".join(stack)+
                                "\n"+self.variables["mirror_substrate"].get()+" (semi-infinite)")
        if self.variables["grating_model"].get()=="simple":
            if self.variables["grating_simple_finite"].get():
                self.grating_note.set("Simple FINITE film: Vacuum -> coating (specified nm) -> substrate. Thickness and substrate affect RCWA. Interfaces are vertical profile translations, not a deposition model. Simple blazed uses a sawtooth/vertical reset; the antiblaze input is unused.")
            else:
                self.grating_note.set("Simple BULK: semi-infinite coating. Thickness and substrate are unused. Enable Finite Simple film to calculate a finite layer on the substrate.")
        else:
            self.grating_note.set("Multilayer: corrected two-facet RCWA. Vacuum -> [material 2 / material 1] x N -> substrate. Thicknesses are vertical profile offsets; not a deposition model. Increase ML x/z resolution until local checks converge. No ML-optimum search.")

    def collect_parameters(self, overrides=None):
        raw={key:var.get() for key,var in self.variables.items()}
        raw.update(overrides or {})
        if self.embedded:
            order = _parse_parameter('diffraction_order',raw['diffraction_order'])
            raw['rcwa_harmonics'] = max(DEFAULT_PARAMETERS['rcwa_harmonics'],abs(order)+1)
        return validate_configuration(raw)[0]

    def apply_parameters(self,values):
        parameters,notes=validate_configuration(values)
        self.last_geometry_migration_notes = [n for n in notes if n.startswith("GEOMETRY MIGRATION:")]
        self._suspend=True
        try:
            for key,value in parameters.items():
                if key in self.variables and (not self.embedded or key not in RML_GEOMETRY_KEYS):
                    self.variables[key].set(value if PARAMETER_SPECS[key][2]=="bool" else self._display_value(key,value))
        finally:
            self._suspend=False
        self._sync_geometry_fields()
        self._sync_states()
        self._update_descriptions()
        self._schedule_touchdiff()
        self._side_pending_inputs.update(SIDEVIEW_INPUT_KEYS)
        self._side_fit_mode="range"
        self._side_notice=""
        self._schedule_sideview()
        if hasattr(self, "optical_constants"):
            self.optical_constants.notify_inputs_changed()

    def show_error(self,title,message):
        self.last_error=str(message)
        messagebox.showerror(title,str(message),parent=self.root)

    def load_settings(self):
        path=filedialog.askopenfilename(parent=self.root,title="Load parameter configuration",filetypes=[("JSON configuration","*.json")])
        if not path:return
        try:
            params,out=load_configuration(path)
            view_doc=json.loads(Path(path).read_text(encoding="utf-8-sig"))
            view_state=_single_plot_views(view_doc.get("single_plot_views"))
            self.apply_parameters(params)
            self.single_views=view_state
            self.optical_constants.apply_settings(view_doc.get("optical_constants_view"))
            self.cross_section.apply_settings(view_doc.get("cross_section_view"))
            self._draw_single()
            if out:self.output_directory.set(out)
            self._parameter_changed("energy_min_eV")
            self.status_text.set("Configuration loaded")
            migration = geometry_configuration_notes(_canonical_c_keys(view_doc.get("parameters", view_doc)), params)
            if migration:
                messagebox.showwarning("Derived geometry in pgm_workbench 0.170", "\n".join(migration), parent=self.root)
        except Exception as exc:
            self.show_error("Cannot load settings",exc)

    def save_settings(self):
        try:values=self.collect_parameters()
        except ValueError as exc:
            self.show_error("Invalid parameters",exc);return
        path=filedialog.asksaveasfilename(parent=self.root,title="Save parameter configuration",defaultextension=".json",
                                         initialfile="sx700_parameters.json",filetypes=[("JSON configuration","*.json")])
        if path:
            try:
                save_configuration(path,values,self.output_directory.get(),self.single_views,
                                   self.optical_constants.settings(), self.cross_section.settings(),
                                   calculation=dict(optics=self.optics_source.get(),beam=self.beam_profile_source.get()))
                self.status_text.set("Configuration saved")
            except Exception as exc:self.show_error("Cannot save settings",exc)

    def reset_settings(self):
        if messagebox.askyesno("Restore defaults","Restore the pgm_workbench 0.170 defaults, including all three geometry Auto modes?",parent=self.root):
            self.apply_parameters(DEFAULT_PARAMETERS)
            self.optical_constants.apply_settings()
            self.cross_section.apply_settings()
            self._parameter_changed("energy_min_eV")

    def choose_henke(self):
        if self.busy:return
        path=filedialog.askdirectory(parent=self.root,title="Choose folder containing .nff files")
        if path:self.variables["henke_cache_dir"].set(path)

    def choose_output(self):
        path=filedialog.askdirectory(parent=self.root,title="Choose result output folder")
        if path:self.output_directory.set(path)

    def _append_log(self,text):
        if self.embedded:
            for line in text.splitlines():
                if line.strip():
                    self.workbench._append_log(line)
            return
        self.log.configure(state="normal")
        self.log.insert("end",_display_c_text(text))
        self.log.see("end")
        self.log.configure(state="disabled")

    def _energy_map_data(self):
        bundle,_,_ = self.energy_map()
        fields = bundle['fields']
        c = bundle['c_values']
        refined = bundle.get('refined_c_fields',{})
        optical = ('premirror_reflectivity_percent','grating_efficiency_percent')
        if all(key in refined and np.any(np.isfinite(refined[key])) for key in optical):
            c,fields = bundle['refined_c'],refined
        return bundle,bundle['energies'],c,tuple(fields[key] for key in optical)

    @staticmethod
    def _grid_settings(energies, c):
        return dict(energy_min_eV=float(energies[0]),energy_max_eV=float(energies[-1]),n_energy=len(energies),
                    c_min=float(c[0]),c_max=float(c[-1]),n_c=len(c))

    def _matching_design_result(self, *, refinable=False):
        if self.result is None or not self._rml_ready:
            return None
        saved = self.result['summary']
        rml = saved.get('rml') or {}
        values = self.result['parameters']
        if (rml.get('rml_sha256') != self._active_rml_sha or
                float(self.variables['groove_density_l_mm'].get()) != values['groove_density_l_mm'] or
                int(self.variables['diffraction_order'].get()) != values['diffraction_order']):
            return None
        if refinable and not saved.get('design_grid'):
            return None
        return self.result

    def _workbench_grid_data(self, *, precise=False):
        energies,cs = self.workbench._mono_design_scan_grid()
        if precise:
            from beamline_core.mono_design_grid import precise_design_grid

            return precise_design_grid(energies, cs)
        adaptive = self.workbench._mono_design_adaptive_map()
        step = self.workbench._mono_design_adaptive_step()
        if step is not None:
            if adaptive is None:
                additional = self.workbench._mono_design_bragg_rows(energies,cs,step)
            else:
                fine = adaptive['refined_c']
                additional = fine[(fine>=cs[0]) & (fine<=cs[-1])]
                if additional.size:
                    bins = np.floor((additional-additional[0])/step+1.e-9)
                    _,index = np.unique(bins,return_index=True)
                    additional = additional[index]
            if additional.size:
                combined = np.unique(np.round(np.r_[cs,additional],12))
                if len(combined)*len(energies)<=2_000_000:
                    cs = combined
        return energies,cs

    def _workbench_optics_seed(self, level):
        from beamline_core.mono_design_grid import DESIGN_SUPPORT

        multilayer = self.workbench._mono_design_is_multilayer()
        try:
            bundle,energy,c,fields = self._energy_map_data()
            if multilayer and c is not bundle.get('refined_c'):
                raise ValueError('The stored component maps do not resolve the Bragg band.')
        except ValueError:
            result = self._matching_design_result()
            if result is None:
                return None,None,False
            summary = result['summary']
            grid = summary.get('design_grid') or {}
            resolved = bool(grid.get('grating_sampling') or (summary.get('energy_map') or {}).get('adaptive_grid'))
            enough = grid.get('direct_optics') or DESIGN_SUPPORT.get(grid.get('level'),(0,0))[0]>=DESIGN_SUPPORT[level][0]
            if multilayer and (not resolved or not enough):
                return None,None,False
            mirror,grating = (result['optics'][name] for name in ('mirror_reflectivity','grating_efficiency'))
            if not np.isfinite(mirror).any() or not np.isfinite(grating).any():
                return None,None,False
            return dict(energy=result['energies'],c=result['c_values'],mirror=mirror,grating=grating),None,resolved
        mirror,grating = (np.asarray(field)/100. for field in fields)
        beamline = bundle['metadata']['beamline']
        return (dict(energy=energy,c=c,mirror=mirror,grating=grating),
                dict(rml=beamline['summary']['filename'],rml_sha256=beamline['rml_sha256'],
                     adaptive_grid=c is bundle.get('refined_c')),False)

    @staticmethod
    def _grid_step(axis):
        steps = np.diff(axis)
        low,high = steps.min(),steps.max()
        return f'{high:g}' if math.isclose(low,high,rel_tol=1.e-9) else f'{low:g}–{high:g}'

    def _update_workbench_grid(self):
        try:
            precise = self.design_grid_detail.get() == 'Precise'
            energies,cs = self._workbench_grid_data(precise=precise)
            parameters = self._grid_settings(energies,cs)
            caption = (f'{energies[0]:g}–{energies[-1]:g} eV · c {cs[0]:g}–{cs[-1]:g}\n'
                       f'{len(energies):,} energy × {len(cs):,} c points · '
                       f'ΔE {self._grid_step(energies)} eV · Δc {self._grid_step(cs)}')
            if precise:
                caption += f'\n{len(energies)*len(cs):,} direct optical positions · large ranges can take hours'
        except ValueError as error:
            parameters = None
            caption = str(error)
        self.grid_caption.set(caption)
        if parameters != self._grid_parameters:
            self._grid_parameters = parameters
            self._side_fit_mode = 'range'
            self._schedule_sideview()
            self._schedule_touchdiff()
        return parameters is None

    def check_map(self):
        if self._controls_busy() or self._closing:
            return
        temporary = None
        try:
            result = self._matching_design_result(refinable=True)
            if result is None:
                raise ValueError('Open or run a design for the active RML before checking its map.')
            context = self.workbench._mono_design_inputs()
            config = self.workbench._mono_design_worker_config(context)
            temporary = tempfile.TemporaryDirectory(prefix='beamline-map-check-', ignore_cleanup_errors=True)
            run_dir = Path(temporary.name)
            _write_json(run_dir / 'request.json', dict(check_map=str(result['directory']),
                        rml=context['rml'], workbench_config=config, check_window=self._map_check_window(result)))
        except Exception as error:
            if temporary is not None:
                temporary.cleanup()
            self.show_error('Cannot check map', error)
            return
        self._map_check_temp = temporary
        self._map_check_result = None
        self._map_check_targets = ()
        self._launch_calculation(run_dir)

    def _map_check_window(self, result):
        if self.output_tabs.select() != str(self.single_frame):
            return None
        axis = next(iter(self.single_plot.axes_map), None)
        if axis is None or self.single_plot.result is not result:
            return None
        full = np.asarray([(values[0], values[-1]) for values in (result['energies'], result['c_values'])])
        visible = np.sort([axis.get_xlim(), axis.get_ylim()], axis=1)
        visible[:, 0] = np.maximum(visible[:, 0], full[:, 0])
        visible[:, 1] = np.minimum(visible[:, 1], full[:, 1])
        if np.all(np.diff(visible, axis=1) > 0.) and not np.allclose(visible, full):
            return visible.ravel().tolist()
        return None

    def _plan_design_refinement(self, previous, level):
        from beamline_core.mono_design_grid import (
            DESIGN_REFINEMENT, checked_refinement_patches, extend_refinement_patches, patch_grid,
            refine_design_grid, refinement_priorities, window_refinement_patch,
        )

        energy, c = previous['energies'], previous['c_values']
        directory = previous['directory']
        budget = DESIGN_REFINEMENT[level]
        plan = dict(directory=str(directory), budget=budget)
        grid = previous['summary']['design_grid']
        window = self._map_check_window(previous)
        flagged = self._map_check_targets if self._map_check_result is previous else ()
        if window is not None:
            e_min, e_max, c_min, c_max = window
            flagged = [point for point in flagged if e_min <= point['energy_eV'] <= e_max
                       and c_min <= point['c'] <= c_max]
        if flagged:
            patches = checked_refinement_patches(energy, c, flagged, budget,
                                                 'Fine' if grid.get('direct_optics') else grid['level'])
            source = 'check'
        else:
            record = grid.get('checked_refinement') or {}
            patches = record.get('patches')
            old_window = record.get('window')
            if record and not patches:
                # The 0.700 release kept the local meshes in the worker request.
                try:
                    saved_request = json.loads((directory / 'request.json').read_text(encoding='utf-8-sig'))
                    patches = (saved_request.get('refinement') or {}).get('checked_patches')
                except (OSError, ValueError, AttributeError):
                    pass
            if patches and (window is None or (old_window is not None and np.allclose(window, old_window))):
                patches = extend_refinement_patches(patches, budget)
                if not patches:
                    raise ValueError('This refinement level cannot add another row or column in the saved regions. '
                                     'Choose a finer level or zoom into a smaller area.')
                source, window = record.get('source', 'check'), old_window
            elif window is not None:
                patches = [window_refinement_patch(window, budget)]
                source = 'zoom'
        if patches:
            energy,c = patch_grid(energy, c, patches)
            plan.update(checked_patches=patches, patch_source=source, patch_window=window)
        else:
            priorities = refinement_priorities(previous['optics']['total_efficiency'])
            energy,c = refine_design_grid(energy, c, level=level, priorities=priorities)
        return energy,c,plan

    def start_calculation(self, *, refine=None, trace_incident=False):
        if self._controls_busy() or self._closing:return
        try:
            context = self.workbench._mono_design_inputs() if self.embedded else None
            if context is not None:
                self.sync_rml(context['parameters'],context['caption'],context['models']['unavailable'].values(),
                              context['rml']['rml_sha256'])
            source = 'PGM design' if self.embedded else self.optics_source.get()
            profile_request = None
            energy_map = None
            scan_grid = None
            seed = None
            config = None
            incident_from = None
            refinement = None
            grid_detail = None
            seed_bragg_resolved = False
            rebuild_refinement = False
            if self.embedded:
                config = self.workbench._mono_design_worker_config(context)
                grid_detail = self.design_grid_detail.get()
                previous = self._matching_design_result(refinable=bool(refine))
                if refine:
                    if previous is None:
                        raise ValueError('Run a design for the active RML before refining its map.')
                    grid_detail = previous['summary']['design_grid']['level']
                    energies,c,refinement = self._plan_design_refinement(previous, refine)
                    values = dict(previous['parameters'],**self._grid_settings(energies,c))
                    energy_map = previous['summary'].get('energy_map')
                    rebuild_refinement = self.workbench._mono_design_is_multilayer() and not (
                        previous['summary']['design_grid'].get('grating_sampling') or
                        (energy_map or {}).get('adaptive_grid'))
                    if rebuild_refinement:
                        grid_detail = 'Fine'
                        seed,energy_map,seed_bragg_resolved = self._workbench_optics_seed(grid_detail)
                else:
                    precise = grid_detail == 'Precise'
                    energies,c = self._workbench_grid_data(precise=precise)
                    values = self.collect_parameters(self._grid_settings(energies,c))
                    if not precise:
                        seed,energy_map,seed_bragg_resolved = self._workbench_optics_seed(grid_detail)
                    if self.beam_profile_source.get()=='RML profile':
                        profile_request = self.beam_profile_request()
                        if previous is not None:
                            incident_from = str(previous['directory'])
                scan_grid = dict(energy_eV=energies.tolist(),c=c.tolist())
            else:
                values = self.collect_parameters()
            cells = values["n_energy"]*values["n_c"]
            if cells>1_500_000:
                if not messagebox.askyesno("Large plot grid","This grid may need more than 1 GB of memory. Continue?",parent=self.root):
                    return
            output = (self.workbench._mono_design_output() if self.embedded else
                      Path(self.output_directory.get().strip() or BASE_DIR/"beamline_results"/"monodesign"/"runs"))
            output=output.expanduser().resolve()
            output.mkdir(parents=True,exist_ok=True)
            run_dir=output/(datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:6])
            run_dir.mkdir()
            if values["henke_cache_dir"]:
                values["henke_cache_dir"]=str(Path(values["henke_cache_dir"]).expanduser().resolve())
            if seed is not None:
                _atomic_npz(run_dir/'workbench_optics.npz',**seed)
            _write_json(run_dir/"request.json",dict(schema="sx700-gui-request",version=APP_VERSION,
                        parameters=values,optics_source=source,energy_map=energy_map,incident_profile=profile_request,
                        rml=context['rml'] if context is not None else None,workbench_config=config,scan_grid=scan_grid,
                        refinement=refinement,grid_detail=grid_detail,incident_from=incident_from,
                        seed_bragg_resolved=seed_bragg_resolved,rebuild_refinement=rebuild_refinement,
                        trace_incident=trace_incident))
        except Exception as exc:
            self.show_error("Cannot start calculation",exc)
            return
        self._launch_calculation(run_dir)

    def _launch_calculation(self, run_dir):
        self.run_id+=1
        rid=self.run_id
        self.run_dir=run_dir
        self.last_error=None
        self.pending_result=None
        self.cancel_requested=False
        self._started=time.perf_counter()
        self.busy=True
        self.state_badge.set("RUNNING")
        self.hint_text.set("Calculation runs in a separate process. You can inspect previous plots or cancel safely.")
        self.calc_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self._sync_states()
        if not self.embedded:
            self.status_text.set("Starting worker")
            self.remaining_text.set("Stage remaining  --")
            self.progress.configure(mode="indeterminate")
            self.progress.start(14)
            self.log.configure(state="normal");self.log.delete("1.0","end");self.log.configure(state="disabled")
        env=os.environ.copy()
        env.update({"MPLBACKEND":"Agg","PYTHONIOENCODING":"utf-8","PYTHONUNBUFFERED":"1"})
        env['BEAMLINE_MONODESIGN_CACHE'] = str(run_dir.parent/'cache')
        # Apply only to this numerical driver and its children, not the GUI.
        for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
            env[key]="1"
        executable=Path(sys.executable)
        if executable.name.lower()=="pythonw.exe" and executable.with_name("python.exe").exists():
            executable=executable.with_name("python.exe")
        try:
            options={"creationflags":subprocess.CREATE_NO_WINDOW} if sys.platform=="win32" else {"start_new_session": True}
            command = (workbench_command(self.worker_script,"--pgm-worker",str(run_dir/"request.json"))
                       if self.embedded else [str(executable),"-u","-m","beamline_core.mono_design","--worker",str(run_dir/"request.json")])
            self.process=subprocess.Popen(command,
                                          cwd=str(BASE_DIR),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          text=True,encoding="utf-8",errors="replace",bufsize=1,**options)
        except Exception as exc:
            self.busy=False
            if self._map_check_temp is not None:
                self._map_check_temp.cleanup()
                self._map_check_temp = None
            if not self.embedded:
                self.progress.stop();self.progress.configure(mode="determinate",value=0)
            self.calc_button.configure(state="normal");self.cancel_button.configure(state="disabled")
            self._sync_states();self.state_badge.set("ERROR")
            self.show_error("Cannot launch Python worker",exc)
            return
        process=self.process
        if self.embedded:
            self.workbench._mono_design_started(process,run_dir/'cancel.requested')
        if self._map_check_temp is None:
            self._append_log(f"MonoDesign run directory: {run_dir}\n")
        def reader():
            try:
                with (run_dir/"execution.log").open("w",encoding="utf-8",buffering=1) as log_file:
                    for line in process.stdout:
                        log_file.write(line)
                        self.event_queue.put((rid,"line",line))
            except Exception as exc:
                self.event_queue.put((rid,"reader_error",str(exc)))
            finally:
                if process.stdout:process.stdout.close()
                self.event_queue.put((rid,"exit",process.wait()))
        threading.Thread(target=reader,daemon=True,name=f"SX700-log-{rid}").start()

    def cancel_calculation(self):
        if not self.busy or self.process is None or self.cancel_requested:return
        self.cancel_requested=True
        self.cancel_button.configure(state="disabled")
        self.status_text.set("MonoDesign · Stopping…" if self.embedded else "Cancelling")
        if self.embedded:
            self.workbench.cancel_requested=True
            self.workbench._event_log('MonoDesign cancellation requested')
        self.hint_text.set("Stopping the numerical worker. Existing completed results remain available.")
        proc=self.process
        try:
            (self.run_dir / "cancel.requested").touch()
        except OSError:
            pass
        # Give the driver time to terminate/join its pool cooperatively.
        # A stuck numerical call is stopped as a complete process tree.
        def ensure_stopped():
            if proc.poll() is None:
                threading.Thread(target=_terminate_calculation_tree, args=(proc,), daemon=True).start()
        self.root.after(2500, ensure_stopped)

    def _tick(self):
        if self._closing:return
        if self.busy and self._started is not None:
            self.elapsed_text.set("Elapsed  "+_fmt_duration_static(time.perf_counter()-self._started))
        self._timer_job=self.root.after(250,self._tick)

    def _poll(self):
        if self._closing:return
        for _ in range(300):
            try:rid,kind,payload=self.event_queue.get_nowait()
            except queue.Empty:break
            if rid!=self.run_id:continue
            try:
                if kind=="line":self._handle_line(payload)
                elif kind=="reader_error":self._append_log("Log reader error: "+payload+"\n")
                elif kind=="exit":self._worker_finished(payload)
            except Exception as exc:
                self._append_log(traceback.format_exc()+"\n")
                self.last_error=str(exc)
                if not self.busy:self.show_error("Interface error",exc)
        self._poll_job=self.root.after(100,self._poll)

    def _handle_line(self,line):
        if line.startswith(EVENT_PREFIX):
            event=json.loads(line[len(EVENT_PREFIX):])
            if self.embedded and event['type'] in ('stage','progress'):
                name = event['name']
                detail = event.get('detail','')
                if event['type'] == 'stage':
                    self.workbench._mono_design_stage(name,detail)
                elif not self.cancel_requested:
                    self.workbench._last_activity = time.monotonic()
                    self.progress['value'] = event['percent']
                    self.status_text.set(f'MonoDesign · {name} · {detail}')
                    seconds = event.get('eta_seconds')
                    if seconds is not None:
                        self.remaining_text.set('Stage remaining  ≈ '+_fmt_duration_static(seconds))
                return
            if event["type"]=="stage":
                self._last_stage=event["name"]
                self.status_text.set(event["name"])
                self.hint_text.set(event.get("detail",""))
                self.remaining_text.set("Stage remaining  --")
                self.progress.stop();self.progress.configure(mode="indeterminate");self.progress.start(14)
            elif event["type"]=="execution":
                self.hint_text.set(f"{event['mode']}: {event['processes']} RCWA processes | "
                                   f"{event['available_logical_cpus']} usable logical CPUs | "
                                   "1 BLAS thread/process. Cache hits skip the pool.")
            elif event["type"]=="cancelled" and not self.embedded:
                self.status_text.set("Calculation cancelled")
            elif event["type"]=="done":
                self.pending_result=Path(event["directory"])
            elif event["type"]=="error":
                self.last_error=event["message"]
            return
        self._append_log(line)
        if self.embedded:
            return
        if line.startswith("RCWA adaptive seed:"):
            self._last_stage="RCWA initial grid"
        elif line.startswith("Adaptive RCWA refinement"):
            self._last_stage=line.split(":",1)[0].strip()
        elif line.startswith("RCWA cache used"):
            self.status_text.set("Using matching RCWA cache")
            self.remaining_text.set("Stage remaining  cached")
        elif line.startswith("RCWA convergence"):
            self._last_stage="Convergence check"
            self.status_text.set(self._last_stage)
            self.remaining_text.set("Stage remaining  --")
        match=re.search(r"^\s*RCWA\s+(\d+)%",line)
        if match:
            percent=int(match.group(1))
            self.progress.stop();self.progress.configure(mode="determinate",value=percent)
            self.status_text.set(f"{self._last_stage}  |  {percent}%")
            rem=re.search(r"remaining\s+([^|\n]+)",line)
            if rem:self.remaining_text.set("Stage remaining  ~"+rem.group(1).strip())

    def _worker_finished(self,return_code):
        self.busy=False
        self.process=None
        self.cancel_button.configure(state="disabled")
        if self.embedded:
            self._finish_workbench_run(return_code)
            return
        self.progress.stop();self.progress.configure(mode="determinate")
        self.calc_button.configure(state="normal")
        self._sync_states()
        self.elapsed_text.set("Elapsed  "+_fmt_duration_static(time.perf_counter()-self._started))
        self.remaining_text.set("Stage remaining  --")
        if self.cancel_requested:
            self.state_badge.set("STOPPED")
            self.status_text.set("Calculation cancelled")
            self.progress["value"]=0
            self.hint_text.set("Cancelled. No incomplete result was loaded; press Calc to start a new run.")
            return
        if return_code!=0:
            self.state_badge.set("ERROR")
            self.status_text.set("Calculation failed")
            self.progress["value"]=0
            self.hint_text.set("See Calculation log for the complete error. Previously completed results are unchanged.")
            self.output_tabs.select(self.log_frame)
            self.show_error("Calculation failed",self.last_error or f"Python worker exited with code {return_code}. See calculation log.")
            return
        directory=self.pending_result or self.run_dir
        try:
            self.status_text.set("Loading result")
            self.root.update_idletasks()
            self.show_result(read_result(directory))
        except Exception as exc:
            self.state_badge.set("ERROR")
            self.status_text.set("Cannot load result")
            self.show_error("Cannot load result",exc)
            return
        self.progress["value"]=100
        self.status_text.set("Complete")
        self.hint_text.set(f"Saved the design result in {directory.name}.")
        self.state_badge.set("COMPLETE")

    def _finish_workbench_run(self, return_code):
        if self._map_check_temp is not None:
            self._finish_map_check(return_code)
            return
        complete = False
        warning = None
        if self.cancel_requested:
            status = 'Cancelled'
        elif return_code != 0:
            status = 'Calculation failed · see Run log'
            warning = self.last_error or f'Worker exited with code {return_code}. See Run log.'
        else:
            try:
                self.show_result(read_result(self.pending_result or self.run_dir))
            except Exception as error:
                status = 'Could not load result'
                warning = str(error)
            else:
                status = 'Calculation complete'
                complete = True
        self.workbench._mono_design_finished(status,complete=complete)
        if warning and not self.workbench.closing:
            self.show_error('MonoDesign',warning)

    def _finish_map_check(self, return_code):
        temporary, self._map_check_temp = self._map_check_temp, None
        try:
            if self.cancel_requested:
                self.workbench._mono_design_finished('Map check cancelled')
                return
            if return_code:
                raise RuntimeError(self.last_error or f'Worker exited with code {return_code}. See Run log.')
            report = json.loads((self.run_dir / 'map_check.json').read_text(encoding='utf-8'))
        except Exception as error:
            self.workbench._mono_design_finished('Map check failed · see Run log')
            if not self.workbench.closing:
                self.show_error('Check Map', error)
            return
        finally:
            temporary.cleanup()
        flagged = report['above_limit'] > 0
        self._map_check_result = self.result
        self._map_check_targets = report['flagged']
        message = [
            f"{report['sampled']} of {report['requested']} positions checked with direct optics calculations.",
            f"{report['above_limit']} positions exceeded {report['limit']:g} percentage point.",
            '',
        ]
        if report['check_window'] is not None:
            e_min, e_max, c_min, c_max = report['check_window']
            message[:0] = [f"Visible range  {e_min:g}–{e_max:g} eV · c = {c_min:g}–{c_max:g}"]
        for key, label in (('grating_efficiency', 'Grating efficiency'), ('mirror_reflectivity', 'M2 reflectivity')):
            data = report['metrics'][key]
            message.append(f"{label}\n90th-percentile deviation {data['p90']:.2f} pp. "
                           f"Largest deviation {data['maximum']:.2f} pp at "
                           f"{data['energy_eV']:.2f} eV, c = {data['c']:.4f}.\n"
                           f"Map {data['map_percent']:.2f} %. Direct calculation {data['direct_percent']:.2f} %.\n")
        message.append('Refine map will use the flagged E/c positions to target its optical calculations.' if flagged else
                       'The check covers only the sampled positions.')
        report_text = '\n'.join(message)
        self._append_log('MonoDesign map check\n' + report_text + '\n')
        self.workbench._mono_design_finished('Map check complete', complete=True)
        if not self.workbench.closing:
            show = messagebox.showwarning if flagged else messagebox.showinfo
            show('Check Map', report_text, parent=self.root)

    def _design_panel_names(self):
        return [self.panel_names[index] for index in (1,2,3,5)]

    def show_result(self,result):
        self._map_check_result = None
        self._map_check_targets = ()
        self.result=result
        summary=result["summary"]
        values=result["parameters"]
        for key,var in self.metric_values.items():
            if key=="nodes":
                a,b=summary["rcwa_nodes"];var.set(f"{a} x {b}")
            else:
                val=summary["peaks"][key]["percent"]
                var.set("--" if val is None else f"{val:.2f}%")
        stack="/".join(m for m,_ in _mirror_simple_layers(result["p"])) if values["mirror_model"]=="simple" else values["mirror_ml_material1"]+"/"+values["mirror_ml_material2"]+" ML"
        grating_model_text = values["grating_model"]
        if grating_model_text == "simple":
            grating_model_text += " finite" if values["grating_simple_finite"] else " bulk"
        source = summary.get('optics_source','Design model')
        optics_caption = (f"Polarization {values['polarization']}  |  Mirror {stack}  |  Grating {values['grating_profile']}/{grating_model_text}"
                          if source == 'Design model' else source)
        grid = summary.get('design_grid')
        if grid:
            optics_caption += f" · {grid['level']}"
            if grid.get('refined_from'):
                local = grid.get('checked_refinement')
                if local:
                    optics_caption += ' · refined from Check Map' if local.get('source') != 'zoom' else ' · locally refined'
                else:
                    optics_caption += ' · refined'
        if (summary.get('energy_map') or {}).get('adaptive_grid'):
            optics_caption += ' · adaptive grid'
        saved_rml = (summary.get('rml') or summary.get('energy_map') or {})
        name = saved_rml.get('filename') or saved_rml.get('rml') or (summary.get('incident_profile') or {}).get('rml')
        beamline = f'{name}  |  ' if name else ''
        caption = (f"{beamline}{values['groove_density_l_mm']:g} l/mm  |  m = {values['diffraction_order']}  |  "
                   f"{optics_caption}  |  "
                   f"{values['energy_min_eV']:g}–{values['energy_max_eV']:g} eV  |  "
                   f"{len(result['energies'])} × {len(result['c_values'])} grid")
        reachable = summary.get('reachable_energy_intervals_eV')
        ranges = [] if reachable is None else [f'{start:g}–{end:g} eV' if start!=end else f'{start:g} eV'
                                              for start,end in reachable]
        if self.embedded and reachable is not None:
            extent = ', '.join(ranges[:2]) or 'None on this grid'
            if len(ranges)>2:
                extent += f' · {len(ranges)-2} more in Details'
            caption += '\nFull beam with clearance · '+extent
            if grid and not summary.get('incident_profile'):
                caption += f"  |  Uniform beam height {values['beam_height_mm']:g} mm"
        self.run_caption.set(caption)
        if self.embedded:
            self.design_result_tooltip.text = caption
        geometry_only = self.embedded and source == 'Geometry only'
        if not self.embedded:
            self.dashboard.draw_result(result)
        self.cross_section.set_result(result,geometry_only=geometry_only)
        if self.embedded:
            self._draw_incident_profile(result)
            self.single_panel_names = self.panel_names[1:2] if geometry_only else self._design_panel_names()
            for name, button in self.design_plot_buttons.items():
                button.configure(state='normal' if name in self.single_panel_names else 'disabled')
            self.design_plot_caption.set(
                f"PGM · {values['groove_density_l_mm']:g} lines/mm · Order {values['diffraction_order']:+d}")
            self.design_result_caption.set(
                f"{grid['level'] if grid else source} result loaded · {len(result['energies'])} × {len(result['c_values'])} grid")
            self._schedule_sideview('beam_height_mm')
        self._single_dirty=True
        if self.output_tabs.select()==str(self.single_frame):self._draw_single()
        self.peak_table.delete(*self.peak_table.get_children())
        if geometry_only:
            self.peak_table.pack_forget()
        elif not self.peak_table.winfo_manager():
            self.peak_table.pack(fill='x',pady=(0,15),before=self.details_text.master)
        labels={"mirror_reflectivity":"Mirror reflectivity","grating_efficiency":"Grating efficiency",
                "optical_efficiency":"Mirror x grating","total_efficiency":"Mirror x grating x geometry"}
        if self.embedded:
            del labels['optical_efficiency']
        for key,label in labels.items():
            peak=summary["peaks"][key]
            fmt=lambda v,n:"--" if v is None else f"{v:.{n}f}"
            self.peak_table.insert("","end",values=(label,fmt(peak["percent"],4),fmt(peak["energy_eV"],3),fmt(peak["c"],5)))
        details=["RUN INFORMATION",str(result["directory"]),"",f"Created: {summary['created']}",
                 f"Grating solver: {summary.get('grating_solver', 'saved older version')}",
                 f"Calculation time: {_fmt_duration_static(summary['elapsed_seconds'])}",
                 ("touch_diff: " + f"{summary['touch_diff_deg']:.3f} deg" if summary.get("touch_diff_deg") is not None
                  else "touch_diff: n/a (clearance boundary outside this scan)"), "", "MODEL NOTES"]
        if reachable is not None:
            details.insert(4,'Full beam with clearance on the selected E/c grid: '+(', '.join(ranges) or 'none'))
        details.extend("- "+_display_c_text(s) for s in summary.get("notes",[]))
        execution = summary.get("execution", {})
        if execution:
            details += ["", "PARALLEL EXECUTION",
                        f"Mode: {execution['mode']}; selected processes: {execution['processes']}",
                        f"Usable logical CPUs: {execution['available_logical_cpus']}",
                        f"Process pool started: {execution.get('pool_started', False)}",
                        f"Worker PIDs that returned results: {execution.get('worker_pids', [])}",
                        "Start method: spawn; BLAS threads/process: 1"]
        details += ["", "CONVERGENCE (absolute percentage points)"]
        convergence = summary.get("convergence") or {}
        for k,v in convergence.items():
            if k.endswith("_max_diff") and isinstance(v,(int,float)):
                details.append(f"{k}: {100*v:.6f}")
        if "local_checks_passed" in convergence:
            details.append("Local convergence checks: " + ("passed" if convergence["local_checks_passed"] else "WARNING: increase resolution"))
        for point in convergence.get("sample_points",[]):
            details.append(f"Checked E={point['energy_eV']:g} eV, c={point['c']:.6g}, base eta={100*point['base_efficiency']:.6g}%")
        if not summary.get("convergence"):details.append("Disabled for this run.")
        if grid:
            details += ["", "OPTICAL GRID", f"Detail: {grid['level']}",
                        f"Grid points covered by stored efficiencies: {grid['reused']:,}"]
            if grid.get('direct_optics'):
                details.append(f"Direct optical positions, including cached values: {grid['evaluated']:,}")
            else:
                details += [f"New optical evaluations: {grid['evaluated']:,}",
                            "Efficiencies between computed points are interpolated."]
            if grid.get('additional_bragg_evaluations'):
                details.append(f"Additional grating evaluations near Bragg: {grid['additional_bragg_evaluations']:,}")
            if checked := grid.get('checked_refinement'):
                label = 'Visible area' if checked.get('source') == 'zoom' else 'Check Map'
                details.append(f"{label} refinement: {checked['calculated']} optical positions "
                               f"in {checked['regions']} E/c regions.")
            if grid.get('refined_from'):
                details.append(f"Refined from: {grid['refined_from']}")
        if source in ('RML optics','PGM design'):
            details += ["", "COATING MATERIAL DATA",
                        "CXRO atomic scattering factors (Henke, Gullikson and Davis), bundled in the Workbench.",
                        "Material, layer thickness and specified density come from the RML.",
                        "Pure elements use the reference density when the RML leaves it unset."]
        elif source == 'Energy Map':
            details += ["", "COATING MATERIAL DATA", "Uses the stored component efficiencies from the Energy Map."]
        elif summary.get("materials"):
            details += ["", "MATERIAL FILES (SHA256)"]
            for entry in summary["materials"]:
                details += [entry["element"]+": "+entry["path"],"  "+entry["sha256"]]
        details += ["", "CALCULATION PARAMETERS",json.dumps(values,indent=2)]
        self.details_text.configure(state="normal");self.details_text.delete("1.0","end")
        self.details_text.insert("end","\n".join(details));self.details_text.configure(state="disabled")
        self.open_folder_button.configure(state="normal")
        self._sync_plot_save_state()
        self._sync_states()

    def _draw_incident_profile(self,result):
        figure = self.incident_figure
        figure.clear()
        profile = result['summary'].get('incident_profile') if result else None
        spatial = profile.get('spatial') if profile else None
        if spatial:
            image,axis = figure.subplots(1,2)
            x,y = np.asarray(spatial['x_edges_mm']),np.asarray(spatial['y_edges_mm'])
            area = np.diff(y)[:,None]*np.diff(x)[None,:]
            mesh = image.pcolormesh(x,y,np.asarray(spatial['photon_fraction'])/area,cmap='viridis',
                                   shading='flat',norm=PowerNorm(.5))
            image.set(xlabel='Horizontal [mm]',ylabel='Vertical [mm]',title='Transverse profile')
            image.xaxis.set_major_locator(MaxNLocator(nbins=5,prune='both'))
            figure.colorbar(mesh,ax=image,label='Fraction / mm²')
        else:
            axis = figure.add_subplot()
        if profile:
            edges = np.asarray(profile['y_mm'])
            axis.stairs(np.diff(profile['cdf'])/np.diff(edges),edges,color='#1767b0')
            setting = f"{profile['energy_eV']:g} eV · c={profile['c']:g}"
            opening = profile.get('aperture')
            if opening:
                setting += f" · AU1 {opening['width_mm']:g} × {opening['height_mm']:g} mm"
            figure.suptitle(f"Before {profile['premirror']} · {setting}",fontsize=10)
            axis.set_title(f"Vertical profile · RMS {profile['rms_y_mm']:.3g} mm")
        elif result:
            height = float(result['parameters']['beam_height_mm'])
            if height>0.:
                axis.stairs([1./height],[-height/2.,height/2.],color='#1767b0')
                axis.set_title(f'Uniform beam · height {height:g} mm')
            else:
                axis.axvline(0.,color='#1767b0')
                axis.set_title('Zero-height central ray')
            note = next((note for note in result['summary'].get('notes',())
                         if note.startswith(('No saved RML profile','No matching saved incident beam'))),None)
            if note:
                figure.suptitle(note.split('. Uniform')[0]+'.',fontsize=10)
        else:
            axis.text(.5,.5,'Calculate a design to view its incident beam.',transform=axis.transAxes,ha='center',va='center')
            axis.set_axis_off()
        if result:
            axis.set(xlabel='Vertical [mm]',ylabel='Fraction / mm')
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6,prune='both'))
        self._queue_incident_canvas_fit()

    def _queue_incident_canvas_fit(self, _event=None):
        if not self._closing and self._incident_fit_job is None:
            self._incident_fit_job = self.root.after_idle(self._fit_incident_canvas)

    def _fit_incident_canvas(self):
        from beamline_core.ui_scaling import fit_tk_canvas_to_widget

        self._incident_fit_job = None
        canvas = self.incident_canvas
        widget = canvas.get_tk_widget()
        if not widget.winfo_viewable() or min(widget.winfo_width(),widget.winfo_height()) <= 10:
            return
        canvas._update_device_pixel_ratio()
        fit_tk_canvas_to_widget(canvas)
        width,height = canvas.get_width_height()
        size = min(10.,max(6.,min(width/46.,height/18.)))
        figure = self.incident_figure
        if (title := figure.get_suptitle()):
            figure.suptitle(title,fontsize=size)
        for axis in figure.axes:
            axis.title.set_fontsize(size)
            axis.xaxis.label.set_fontsize(size)
            axis.yaxis.label.set_fontsize(size)
            axis.tick_params(labelsize=size*.9)
        canvas.draw_idle()

    def refresh_display_dpi(self):
        from beamline_core.ui_scaling import fit_tk_canvas_to_widget

        for pane in (self.side_plot,self.single_plot,self.cross_section):
            canvas,toolbar = pane.canvas,pane.toolbar
            if canvas.get_tk_widget().winfo_viewable():
                canvas._update_device_pixel_ratio()
                toolbar._rescale()
                fit_tk_canvas_to_widget(canvas)
        self._queue_incident_canvas_fit()

    def _tab_changed(self, _event=None):
        self._sync_preview_chrome()
        if self.embedded and (tab := self.output_tabs.select()):
            if self._sideview_is_visible():
                self.optic_path_selection.set(self.panel_names[0])
                self._sync_optics_inspector(0)
            elif tab == str(self.single_frame):
                self.optic_path_selection.set(self.selected_panel.get())
                self._sync_optics_inspector(self.panel_names.index(self.selected_panel.get()))
            else:
                self.optic_path_selection.set('')
                self.design_map_title.set(self.output_tabs.tab(tab,'text'))
        if self._sideview_is_visible():
            self._refresh_sideview()
        elif self._cross_is_visible():
            self.cross_section.activate()
        elif self._optical_is_visible():
            self.optical_constants.activate()
        elif self._incident_is_visible():
            self._queue_incident_canvas_fit()
        elif hasattr(self,"single_plot") and self.output_tabs.select()==str(self.single_frame):
            if self._single_dirty:
                self._draw_single()
        self._sync_plot_save_state()


    def _sideview_is_visible(self):
        return (hasattr(self,"side_frame") and
                self.output_tabs.select()==str(self.side_frame))

    def _incident_is_visible(self):
        return hasattr(self,'incident_frame') and self.output_tabs.select()==str(self.incident_frame)


    def _sync_plot_save_state(self):
        if not hasattr(self,"save_plot_button"):
            return
        if self._cross_is_visible():
            enabled = self.cross_section.data is not None
            can_export = enabled
        elif self._optical_is_visible():
            enabled = self.optical_constants.data is not None
            can_export = enabled
        elif self.embedded and self.output_tabs.select()==str(getattr(self,'details','')):
            enabled = False
            can_export = self.result is not None
        else:
            enabled = self._side_valid if self._sideview_is_visible() else self.result is not None
            can_export = self.result is not None
        self.save_plot_button.configure(state="normal" if enabled else "disabled")
        self.export_button.configure(state="normal" if can_export else "disabled")

    def _cross_is_visible(self):
        return (hasattr(self, "cross_section") and
                self.output_tabs.select() == str(self.cross_section))

    def _material_inputs(self):
        return {key: self.variables[key].get() if key in self.variables else DEFAULT_PARAMETERS[key]
                for key in OPTICAL_CONSTANTS_INPUT_KEYS}

    def _optical_is_visible(self):
        return (hasattr(self, "optical_constants") and
                self.output_tabs.select() == str(self.optical_constants))

    def _sync_single_scale_controls(self, index):
        scales = self.single_views[index]
        for key, editor in self.scale_editors.items():
            self.scale_variables[key].set(self.scale_labels[key][scales[key]])
            editor.configure(state="readonly")
        self.scale_reset_button.configure(state="normal")
        self.scale_note_text.set("Display only. Each map remembers its own scales; no new calculation.")

    def _single_scale_changed(self, _event=None):
        index = self.panel_names.index(self.selected_panel.get())
        if index not in MAP_READOUT_FIELDS:
            self._sync_single_scale_controls(index)
            return
        scales = {key: next(k for k, label in self.scale_labels[key].items() if label == var.get())
                  for key, var in self.scale_variables.items()}
        self.single_views[index] = _normalise_plot_scales(scales)
        self._draw_single()

    def _reset_single_scales(self):
        index = self.panel_names.index(self.selected_panel.get())
        if index in MAP_READOUT_FIELDS:
            self.single_views[index] = dict(SINGLE_PLOT_DEFAULT_SCALES)
            if self.embedded:
                self.single_views[index]['y'] = 'linear'
        self._draw_single()

    def _draw_single(self):
        # The live Side view has its own tab and its own permanent canvas.
        if self.selected_panel.get() not in self.single_panel_names:
            self.selected_panel.set(self.single_panel_names[-1])
        index = self.panel_names.index(self.selected_panel.get())
        self._sync_single_scale_controls(index)
        if self.embedded:
            self.optic_path_selection.set(self.selected_panel.get())
            self._sync_optics_inspector(index)
        if self.result is None:
            self.single_plot.placeholder()
            self._sync_plot_save_state()
            return
        self.single_plot.draw_result(self.result, index, self.single_views.get(index))
        if self.single_plot.scale_note:
            self.scale_note_text.set(self.single_plot.scale_note + " Original values remain unchanged.")
        if self.embedded:
            if self.single_plot.scale_note and not self.scale_note_label.winfo_manager():
                self.scale_note_label.pack(fill='x',before=self.single_plot)
            elif not self.single_plot.scale_note:
                self.scale_note_label.pack_forget()
        self._single_dirty = False
        self._sync_plot_save_state()

    def open_result(self):
        if self.embedded:
            folder = self.workbench._choose_mono_design_result()
        else:
            folder = filedialog.askdirectory(parent=self.root,title="Open a completed PGM Workbench run directory")
        if not folder:return
        try:
            result=read_result(folder)
            restored = self.workbench._restore_mono_design_rml(result['summary'],folder) if self.embedded else True
            self.apply_parameters(result["parameters"])
            self.show_result(result)
            self.state_badge.set("LOADED")
            if self.embedded:
                self.status_text.set('MonoDesign · Saved result loaded' +
                                     ('' if restored else ' · matching RML unavailable'))
            else:
                self.status_text.set("Saved result loaded")
            self.elapsed_text.set("Elapsed  "+_fmt_duration_static(result["summary"]["elapsed_seconds"]))
            self.hint_text.set("Loaded a completed result without recalculating RCWA.")
            if self.last_geometry_migration_notes:
                self.hint_text.set("Saved result retained unchanged. Live Side view and the next Calc use a = x - Lm/2.")
                messagebox.showwarning("Saved geometry retained", "\n".join(self.last_geometry_migration_notes), parent=self.root)
            log=Path(folder)/"execution.log"
            if log.exists() and not self.embedded:
                self.log.configure(state="normal");self.log.delete("1.0","end");self.log.configure(state="disabled")
                self._append_log(log.read_text(encoding="utf-8",errors="replace"))
        except Exception as exc:self.show_error("Cannot open result",exc)

    def save_plot(self):
        is_preview = self._sideview_is_visible()
        if self._incident_is_visible():
            if self.result is None:
                return
            figure = self.incident_figure
        elif self._cross_is_visible():
            self.cross_section._commit_entry()
            self.cross_section.flush()
            if self.cross_section.data is None:
                return
            figure = self.cross_section.figure
        elif self._optical_is_visible():
            if self.optical_constants.data is None:
                return
            figure = self.optical_constants.figure
        elif is_preview:
            if not self._side_valid:
                return
            # Flush a pending slider/input update before exporting the current view.
            self._refresh_sideview()
            if not self._side_valid:
                return
            figure = self.side_plot.figure
        else:
            if self.result is None:
                return
            if self.output_tabs.select()==str(self.single_frame):
                figure = self.single_plot.figure
            elif not self.embedded:
                figure = self.dashboard.figure
            else:
                return
        path=ask_save_file(parent=self.root,title="Save displayed plot",defaultextension=".png",
                                         initialfile="monodesign_pgm.png",filetypes=[("PNG image","*.png"),("SVG vector image","*.svg")])
        if not path:
            return
        try:
            figure.savefig(path,dpi=200,bbox_inches=None if is_preview else "tight",facecolor="white")
            self._export_notification("Figure exported")
        except Exception as exc:
            self.show_error("Cannot save plot",exc)

    def export_data(self):
        if self._incident_is_visible() and self.result is not None:
            path = ask_save_file(parent=self.root,title='Export incident beam profile',
                defaultextension='.txt',initialfile='incident_beam_profile.txt',filetypes=[('Tab-separated text','*.txt')])
            if path:
                profile = self.result['summary'].get('incident_profile')
                height = self.result['parameters']['beam_height_mm']
                bounds = np.asarray(profile['y_mm'] if profile else [-height/2.,height/2.])
                fraction = np.diff(profile['cdf']) if profile else np.ones(1)
                try:
                    np.savetxt(path,np.column_stack((bounds[:-1],bounds[1:],fraction)),delimiter='\t',
                               header='y low [mm]\ty high [mm]\tphoton fraction',comments='')
                    self._export_notification('Incident beam profile exported')
                except OSError as error:
                    self.show_error('Cannot export incident beam profile',error)
            return
        if self._cross_is_visible():
            self.cross_section._commit_entry()
            self.cross_section.flush()
            data = self.cross_section.data
            if data is None:
                return
            path = ask_save_file(
                parent=self.root, title="Export current cross section", defaultextension=".txt",
                initialfile=f"cross_section_{data['column']}_c{data['c']:.6g}.txt",
                filetypes=[("Tab-separated text", "*.txt")])
            if path:
                try:
                    export_cross_section(data, path)
                    self._export_notification("Cross section exported")
                except Exception as exc:
                    self.show_error("Cannot export cross section", exc)
            return
        if self._optical_is_visible():
            data = self.optical_constants.data
            if data is None:
                return
            path = ask_save_file(
                parent=self.root, title="Export optical constants", defaultextension=".txt",
                initialfile=f"optical_constants_{data['material']}.txt",
                filetypes=[("Tab-separated text", "*.txt")])
            if path:
                try:
                    export_optical_constants(data, path)
                    self._export_notification("Optical constants exported")
                except Exception as exc:
                    self.show_error("Cannot export optical constants", exc)
            return
        if self.result is None:return
        path=ask_save_file(parent=self.root,title="Export plot data",defaultextension=".txt",
                           initialfile="monodesign_pgm.txt",filetypes=[("Tab-separated text","*.txt")])
        if path:
            try:
                export_design_data(self.result["energies"], self.result["c_values"],
                                   self.result["geometry"], self.result["optics"], path)
                self._export_notification("Data exported")
            except Exception as exc:self.show_error("Cannot export data",exc)

    def _export_notification(self, message):
        if self.embedded:
            message = 'MonoDesign · '+message
            if self.workbench.busy:
                self.workbench._event_log(message)
                return
        self.status_text.set(message)

    def open_run_folder(self):
        if self.result is None:return
        folder=str(self.result["directory"])
        try:
            if sys.platform=="win32":os.startfile(folder)
            elif sys.platform=="darwin":subprocess.Popen(["open",folder])
            else:subprocess.Popen(["xdg-open",folder],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except Exception as exc:self.show_error("Cannot open folder",exc)

    def close(self, *, confirm=True):
        if self._closing:
            return
        if self.busy:
            if confirm and not messagebox.askyesno("Exit","A calculation is running. Stop it and close the application?",parent=self.root):return
            if self.process is not None and self.process.poll() is None:
                try:
                    (self.run_dir / "cancel.requested").touch()
                except OSError:
                    pass
                try:
                    self.process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    _terminate_calculation_tree(self.process)
        self._closing=True
        if self._map_check_temp is not None:
            self._map_check_temp.cleanup()
            self._map_check_temp = None
        self.cross_section.dispose()
        if not self.embedded:
            self.optical_constants.dispose()
        for job in (self._poll_job,self._timer_job,self._side_job,self._touch_job,self._incident_fit_job):
            if job:
                try:self.root.after_cancel(job)
                except tk.TclError:pass
        if not self.embedded:
            self.root.destroy()


def main(argv=None):
    parser=argparse.ArgumentParser(description="pgm_workbench 0.170")
    parser.add_argument("--worker",metavar="REQUEST_JSON",help=argparse.SUPPRESS)
    parser.add_argument("--config",type=str,help="Load a JSON parameter configuration at startup.")
    parser.add_argument("--output-dir",type=str,help="Root directory for calculation results.")
    parser.add_argument("--open-result",type=str,help="Display a saved PGM Workbench result without recalculating.")
    parser.add_argument("--run",action="store_true",help="Start a calculation after opening the window.")
    args,_unknown=parser.parse_known_args(argv)
    if args.worker:return run_worker(args.worker)
    if tk is None:
        raise SystemExit("Tkinter is missing. Install it in this Python environment (Conda: conda install tk).")
    if sys.platform=="win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root=tk.Tk()
    application=SX700App(root,args.output_dir)
    # Keep an explicit reference for interactive Spyder sessions.
    globals()["_SX700_APPLICATION"]=application
    try:
        if args.config:
            parameters,out=load_configuration(args.config)
            view_doc=json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
            application.single_views=_single_plot_views(view_doc.get("single_plot_views"))
            application.apply_parameters(parameters)
            application.optical_constants.apply_settings(view_doc.get("optical_constants_view"))
            application.cross_section.apply_settings(view_doc.get("cross_section_view"))
            application._draw_single()
            if out and not args.output_dir:application.output_directory.set(out)
            migration = geometry_configuration_notes(_canonical_c_keys(view_doc.get("parameters", view_doc)), parameters)
            if migration:
                messagebox.showwarning("Derived geometry in pgm_workbench 0.170", "\n".join(migration), parent=root)
        if args.open_result:
            result=read_result(args.open_result)
            application.apply_parameters(result["parameters"])
            application.show_result(result)
            application.state_badge.set("LOADED")
            if application.last_geometry_migration_notes:
                application.hint_text.set("Saved result retained unchanged. Live Side view and the next Calc use a = x - Lm/2.")
                messagebox.showwarning("Saved geometry retained", "\n".join(application.last_geometry_migration_notes), parent=root)
        if args.run:root.after(400,application.start_calculation)
    except Exception as exc:application.show_error("Startup error",exc)
    root.mainloop()
    return 0


if __name__=="__main__":
    mp.freeze_support()
    # Do not raise SystemExit after a GUI session: this also works with Spyder
    # %runfile without exiting its kernel.
    _exit_code=main()
    if "--worker" in sys.argv:
        raise SystemExit(_exit_code)
