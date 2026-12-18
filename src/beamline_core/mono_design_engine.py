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
from pathlib import Path
import hashlib
import urllib.request
import urllib.error
import ssl
import subprocess
import warnings
import time


from beamline_core.version import SCRIPT_VERSION as BEAMLINE_VERSION
from beamline_core.atomic_scattering import ATOMIC_INDEX, atomic_scattering_table
from beamline_core.rml import attach_result_rml
from beamline_core.runtime import CalculationCancelled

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
        if profile is not None and profile.get('bands'):
            from beamline_core.mono_dipole import transmission
            throughput_fraction = transmission(profile, energies, y_allowed_low-y_center, y_allowed_high-y_center)
        elif profile is not None:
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
    from beamline_core.paths import cache_dir
    return Path(os.environ.get('BEAMLINE_MONODESIGN_CACHE', cache_dir()/'monodesign'))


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
    # Use the same shipped scattering factors as the beamline tracers.
    if not p.henke_cache_dir and element in ATOMIC_INDEX:
        return atomic_scattering_table(element)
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



# =====================================================================
# Worker protocol and parameter persistence
# Simple finite/bulk and conformal multilayer models share the same geometry.
# Material-view I/O runs in a dedicated thread;
# all Tk/Matplotlib work stays on the GUI thread and never invokes RCWA.
# =====================================================================
import json
import math
import threading
import traceback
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
        shared = not p.henke_cache_dir and element in ATOMIC_INDEX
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
    cfg = request['config']
    signature = dict(version=4, rml=request['rml_sha256'], premirror=request['premirror'],
                     rays=cfg.get('rays_per_point'), current=cfg.get('current_mA'),
                     aperture=_incident_opening(request.get('aperture')),
                     width=cfg.get('front_width_mm'), height=cfg.get('front_height_mm'))
    if request.get('dipole_range'):
        from beamline_core.mono_dipole import MODEL
        signature.update(model=MODEL, scan=request['dipole_range'])
    else:
        signature.update(e=values['example_energy_eV'], c=values['example_c'],
            settings={key:cfg.get(key) for key in ('harmonics','optics_mode','undulator_sync',
                'undulator_offset_ev','grating_line_density_l_mm','exit_slit_height_mm','exit_slit_element')})
    key = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    return _default_cache_root()/'incident_profiles'/f'{key}.json'


def _load_incident_profile(request, values, *, document=None, fresh=False):
    from beamline_core.workbench_engine import trace_pgm_incident_profile
    from beamline_core.json_io import _atomic_json

    cache = _incident_profile_cache(request,values)
    e,c = values['example_energy_eV'],values['example_c']
    try:
        cached = None if fresh else json.loads(cache.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        cached = None
    if (isinstance(cached,dict) and cached.get('profile_key') == cache.stem
            and bool(cached.get('bands')) == bool(request.get('dipole_range'))):
        cached.setdefault('aperture',request.get('aperture'))
        return cached,True
    notify = lambda message,_fraction:_emit('stage',name='Incident RML beam',detail=message)
    if request.get('dipole_range'):
        from beamline_core.mono_dipole import trace
        profile = trace(request,document,*request['dipole_range'],cache.with_suffix('.npz'),
                        _check_calculation_cancelled,notify)
    else:
        profile = trace_pgm_incident_profile(request,e,c,_check_calculation_cancelled,notify)
    profile['profile_key'] = cache.stem
    try:
        _atomic_json(cache,profile)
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
        if not isinstance(profile,dict) or profile.get('bands'):
            continue
        if profile.get('profile_key') != cache.stem:
            if path == cache or 'profile_key' in profile:
                continue
            # A pre-v4 result has no embedded signature. Verify its saved
            # source settings before reusing a single-energy undulator trace.
            try:
                archived = json.loads(path.with_name('request.json').read_text(encoding='utf-8'))['incident_profile']
                if 'aperture' not in archived:
                    archived = dict(archived, aperture=incident.get('default_aperture'))
                if _incident_profile_cache(archived, values) != cache:
                    continue
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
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
    from beamline_core.workbench_engine import _mono_design_component_maps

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
    from beamline_core.workbench_engine import _mono_design_component_maps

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
            from beamline_core.workbench_engine import inspect_rml, source_kind
            incident = request['incident_profile']
            document = inspect_rml(incident['config']['rml_path'])
            if document['rml_sha256'] != incident['rml_sha256']:
                raise ValueError('The RML changed before calculating the incident profile.')
            if unified and source_kind(document['source']['type']) == 'dipole':
                grid = request['scan_grid']['energy_eV']
                incident = dict(incident, dipole_range=[float(grid[0]), float(grid[-1])])
                _emit('stage',name='Incident beam',detail='Energy-resolved dipole illumination before M2')
                profile,reused = _load_incident_profile(incident,values,document=document,
                                                        fresh=request.get('fresh_incident',False))
            elif unified:
                _emit('stage',name='Incident beam',detail='Look for a saved profile at the reference point')
                fresh = request.get('fresh_incident',False)
                profile,reused = (None,False) if fresh else (_saved_incident_beam(request,values,run_dir),True)
                if profile is None and request.get('trace_incident'):
                    _emit('stage',name='Incident beam',detail='Trace a single setting before the premirror')
                    profile,reused = _load_incident_profile(request['incident_profile'],values,fresh=fresh)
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
            if profile.get('bands'):
                rows = profile['bands']
                notes.append(f"Dipole broadband before {profile['premirror']} · "
                    f"{profile['edges_eV'][0]:g}–{profile['edges_eV'][-1]:g} eV · {len(rows)} bands. "
                    f"{sum(row['samples'] for row in rows):,} source rays, {profile['number_of_rays']:,} hits. "
                    f"Minimum effective rays per band {min(row['effective_rays'] for row in rows):,.0f}. "
                    f"Max. replicate standard error of cumulative fraction {100*max(row['cdf_se'] for row in rows):.3f} pp. "
                    "Clipping uses normalized vertical profiles interpolated in energy at the fixed RML entrance plane. "
                    + ('Cached profile.' if reused else 'New broadband trace.'))
            else:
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
                from beamline_core.workbench_engine import _mono_design_component_maps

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
