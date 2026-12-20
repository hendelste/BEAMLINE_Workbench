"""Tk interface and plots for MonoDesign."""

from beamline_core import theme as paint
from hashlib import sha256
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from beamline_core.plot_theme import Figure, map_cmap, map_control
import numpy as np
from matplotlib.colors import LogNorm, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.ticker import (
    AutoMinorLocator,
    FixedLocator,
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
)

from beamline_core.file_dialogs import ask_save_file
from beamline_core.json_io import _atomic_json
from beamline_core.mono_design_engine import (
    APP_VERSION,
    CROSS_SECTION_SCALES,
    DEFAULT_PARAMETERS,
    ELEMENT_DATA,
    EVENT_PREFIX,
    GEOMETRY_AUTO_FIELDS,
    GEOMETRY_DERIVED_EDGE,
    MAP_READOUT_FIELDS,
    OPTICAL_CONSTANTS_DEFAULTS,
    OPTICAL_CONSTANTS_INPUT_KEYS,
    PARAMETER_GROUPS,
    PARAMETER_SPECS,
    RML_GEOMETRY_KEYS,
    SIDEVIEW_GEOMETRY_KEYS,
    SIDEVIEW_INPUT_KEYS,
    SIDEVIEW_MIN_ENERGY_EV,
    SINGLE_PLOT_DEFAULT_SCALES,
    SX700Parameters,
    _atomic_npz,
    _canonical_c_keys,
    _display_c_text,
    _fmt_duration_static,
    _mirror_geometry_from_theta,
    _mirror_simple_layers,
    _normalise_plot_scales,
    _parse_parameter,
    _sideview_bounds,
    _single_plot_views,
    _terminate_calculation_tree,
    _write_json,
    available_cpu_count,
    calculate_material_constants,
    calculate_optical_efficiency,
    calculate_touch_diff_details,
    calculate_working_range,
    cross_section_data,
    cross_section_readout,
    cross_section_view_settings,
    export_cross_section,
    export_design_data,
    export_optical_constants,
    format_map_coordinates,
    geometry_configuration_notes,
    geometry_for_state,
    live_sideview_state,
    load_configuration,
    map_point_readout,
    normalized_polarization,
    optical_constants_readout,
    optical_constants_request,
    optical_constants_view_settings,
    optical_for_state,
    optical_series_for_scale,
    parameter_activity,
    read_result,
    resolve_rcwa_processes,
    save_configuration,
    sideview_beam_primitives,
    sideview_parameters_from_inputs,
    sideview_range_limits,
    solve_alpha_beta,
    validate_configuration,
)
from beamline_core.runtime import workbench_command, worker_environment
from beamline_core.version import BASE_DIR

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    tk = ttk = None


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
        optics += ["Mirror simple stack"]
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


# Fixed high-contrast ink and outline remain legible across all three maps.
_LIMIT_INK = '#faffff'
_CLEARANCE_INK = '#46ecff'
_LIMIT_STROKE = [withStroke(linewidth=3.4, foreground='#101827')]


def _map_limits_caption(result):
    """Describe the stored map, even while the next run's inputs are edited."""
    p, geom = result['p'], result['geometry']
    valid = np.asarray(geom['optical'], dtype=bool)
    allowed = np.asarray(geom['theta_ok']) & np.asarray(geom['beta_ok'])
    angles = (f'Θ {p.theta_min_deg:g}–{p.theta_max_deg:g}°   ·   '
              f'|β| {p.beta_min_deg:g}–{p.beta_max_deg:g}°')
    if not valid.any():
        return angles + '\nNo optical solution · Touchdiff unavailable'
    if np.all(allowed[valid]):
        status = 'Within angle limits'
    elif np.any(allowed[valid]):
        status = 'Angle limits crossed'
    else:
        status = 'Outside angle limits'
    distance = np.asarray(geom['mirror_grating_distance_mm'])
    d = distance[valid & np.isfinite(distance)]
    diagnostic = result['summary'].get('touch_diff_deg')
    if diagnostic is not None and np.isfinite(diagnostic):
        touch = f'Touchdiff (median) {diagnostic:.3f}°'
    elif p.crit_distance <= 0:
        touch = 'Touchdiff undefined at zero clearance'
    else:
        touch = 'Touchdiff · no crossing in scan'
    if not d.size:
        return f'{angles}   ·   {status}\nClearance unavailable'
    info = f'Gap {d.min():.2f}–{d.max():.2f} mm   ·   limit {p.crit_distance:g} mm'
    return f'{angles}   ·   {status}\n{info}   ·   {touch}'


def _label_limit(ax, contour, text, color, preferred_y):
    """Attach the label to a visible part of the actual contour after zooming."""
    segments = [seg for seg in contour.allsegs[0] if len(seg) >= 2]
    if not segments:
        return
    points = np.concatenate(segments)
    note = ax.annotate(text, xy=(0, 0), xytext=(0, 0), textcoords='axes fraction',
                       fontsize=8.5, color=color, va='center', zorder=12,
                       bbox=dict(boxstyle='round,pad=.28', fc='#101827', ec=color, alpha=.92),
                       arrowprops=dict(arrowstyle='->', color=color, lw=1.1,
                                       path_effects=_LIMIT_STROKE))
    note.set_in_layout(False)
    note.set_gid('mono-limit-label')

    def place(_axis):
        pos = ax.transAxes.inverted().transform(ax.transData.transform(points))
        visible = np.flatnonzero(((pos >= 0.) & (pos <= 1.)).all(axis=1))
        note.set_visible(bool(visible.size))
        if not visible.size:
            return
        i = visible[np.argmin(abs(pos[visible, 1] - preferred_y))]
        note.xy = points[i]
        x, y = pos[i]
        right = x < .5
        note.set_ha('left' if right else 'right')
        note.set_position((x + (.065 if right else -.065), preferred_y))

    place(ax)
    for event in ('xlim_changed', 'ylim_changed'):
        ax.callbacks.connect(event, place)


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
            colors=_LIMIT_INK,
            linewidths=1.4,
            linestyles=linestyle,
            zorder=8,
        )

        cs.set_path_effects(_LIMIT_STROKE)
        if not cs.allsegs or not cs.allsegs[0]:
            return
        if not any(len(seg) >= 2 for seg in cs.allsegs[0]):
            return

        name = 'M2 Θ' if field == 'theta_deg' else 'Grating |β|'
        bound = 'min' if 'min' in label else 'max'
        _label_limit(ax, cs, f'{name} {bound} = {level:g}°', _LIMIT_INK,
                     (.20, .36, .52, .87)[len(limit_handles)])
        limit_handles.append(
            Line2D(
                [0], [0],
                color=_LIMIT_INK, path_effects=_LIMIT_STROKE,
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
            fontsize=9,
            title_fontsize=9,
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
    level = float(p.crit_distance)
    finite = np.asarray(data["optical"], dtype=bool) & np.isfinite(distance)
    if not np.any(finite & (distance < level)):
        return None
    # Draw both the hatching and its edge from the same physical distance
    # field. A contour of the binary warning mask would shift the boundary
    # to the midpoint between samples, particularly on coarse c grids.
    gap = np.ma.masked_where(~finite, distance)
    hatch = ax.contourf(energies, c_values, gap, levels=[float(gap.min())-1., level],
                        colors='none', hatches=['///'], antialiased=True, zorder=5)
    hatch.set_edgecolor('#495469')
    hatch.set_linewidth(0.)
    if np.any(finite & (distance >= level)):
        contour = ax.contour(energies, c_values, gap, levels=[level], colors=_CLEARANCE_INK,
                             linewidths=1.6, linestyles='--', zorder=9)
        contour.set_path_effects(_LIMIT_STROKE)
        _label_limit(ax, contour, f'Collision limit · {level:g} mm', _CLEARANCE_INK, .74)
        return Line2D([], [], color=_CLEARANCE_INK, linewidth=1.6, linestyle='--',
                      path_effects=_LIMIT_STROKE, label=f'Collision risk · gap < {level:g} mm')
    from matplotlib.patches import Patch
    return Patch(facecolor='none', hatch='///', edgecolor=paint.INK,
                 label=f'Collision risk everywhere · gap < {level:g} mm')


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
    show_angle_legend=True,
    show_critical_distance=True,
    external_legend=False,
    cmap=None,
):
    """
    Gemeinsame Kartenroutine fuer das Dashboard.

    All maps:
        Workbench colormap + PowerNorm(gamma=0.5)

    Geometry:
        scale 0...100 %

    Efficiencies:
        scale 0...actual calculated maximum
    """
    values = np.asarray(percent_data, dtype=float)

    # Unified colour mapping for ALL maps:
    # Shared palette + PowerNorm(gamma=0.5)
    #
    # This expands colour contrast in the low/mid-value range without
    # changing or smoothing the underlying calculated data.
    gamma = 0.5
    if cmap is None:
        cmap = map_cmap()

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
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=paint.PANEL,
                edgecolor="0.7",
                alpha=0.85,
            ),
            zorder=9,
        )

    cbar.set_label(
        cbar_label,
        fontsize=9,
    )
    cbar.ax.tick_params(
        labelsize=9,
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
        if external_legend:
            ax.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0, 1.),
                      ncol=len(legend_handles), frameon=False, handlelength=2.6, fontsize=8.5,
                      borderaxespad=.25, borderpad=.15, columnspacing=1.3, labelcolor=paint.INK)
        else:
            legend = ax.legend(handles=legend_handles, loc="best", fontsize=8, framealpha=.96,
                               facecolor=paint.PANEL, labelcolor=paint.INK, handlelength=3.)
            legend.set_zorder(15)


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
        labelsize=9,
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
        fontsize=8.5, family="monospace", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=paint.PANEL,
                  edgecolor="0.65", alpha=0.96),
    )
    ax.text(
        0.02, 0.45, optics_text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=8.5, family="monospace", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=paint.PANEL,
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
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=paint.PANEL,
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
        fontsize=9,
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
        FigureClass=Figure,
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
        FigureClass=Figure,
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
        FigureClass=Figure,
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
        FigureClass=Figure,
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
        FigureClass=Figure,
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
        FigureClass=Figure,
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


def draw_side_view(energy_eV, c, p: SX700Parameters):
    """
    Rückwärtskompatibler Einzelplot der Seitenansicht.
    """
    fig, ax = plt.subplots(
        FigureClass=Figure,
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
                 background=paint.FIELD, foreground=paint.INK, font="TkDefaultFont").pack()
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
        self.canvas = tk.Canvas(self, background=paint.PANEL, borderwidth=0, highlightthickness=0)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        padding = (12,6,9,10) if compact else (14,14,10,20)
        self.body = ttk.Frame(self.canvas, padding=padding, style="Mono.Card.TFrame")
        # Before the first canvas Configure, a zero window width lets wrapped
        # labels feed their requested width back into the form indefinitely.
        self.window_id = self.canvas.create_window((0, 0), window=self.body, anchor="nw",
                                                   width=self.canvas.winfo_reqwidth())
        def fit(event):
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            if event.widget is self.canvas:
                self.canvas.itemconfigure(self.window_id, width=w)
            self.canvas.configure(scrollregion=(0, 0, w, max(h, self.body.winfo_height())))
        self.body.bind("<Configure>", fit)
        self.canvas.bind("<Configure>", fit)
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
def _map_color_data(values, scale, geometry=False, *, cmap=None):
    """Return a display copy and normalization, never floor zeros to epsilon."""
    values = np.array(values, dtype=float, copy=True)
    vmax = 100.0 if geometry else _actual_percent_max(values)
    cmap = (map_cmap() if cmap is None else cmap).copy()
    cmap.set_bad(paint.EDGE)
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
                fontsize=9, zorder=12,
                bbox=dict(facecolor=paint.PANEL, edgecolor="0.65", alpha=0.93, boxstyle="round,pad=0.3"))
    _add_white_grid(ax)
    return note


class LiveSideViewArtists:
    """Persistent ray/optic artists with DPI-aware header and beam dimensions.

    Header text is INSIDE its allocated area, not an Axes title above it.
    Layout is measured with the active renderer, including while exporting.
    Beam dimensions use true ray coordinates; tiny heights are never magnified.
    """
    def __init__(self, ax, header_ax=None):
        from matplotlib.collections import LineCollection, PolyCollection
        self.ax = ax
        self.header_ax = header_ax if header_ax is not None else ax
        self.state = None
        self.valid_display = False
        self._drawing = False
        self._layout_key = None
        self._layout_busy = False
        ha = self.header_ax
        self.mirror, = ax.plot([], [], color=paint.BLUE, linewidth=4.3, zorder=4, label="Premirror")
        self.grating, = ax.plot([], [], color=paint.ORANGE, linewidth=4.3, zorder=4, label="Grating")
        self.edges = LineCollection([], colors="#a0aab5", linewidths=5.0, zorder=5)
        ax.add_collection(self.edges)
        self.pass_band = PolyCollection([], facecolors=paint.GREEN, alpha=.23, edgecolors="none", zorder=1)
        self.lost_band = PolyCollection([], facecolors=paint.RED, alpha=.17, edgecolors="none", zorder=1)
        ax.add_collection(self.pass_band)
        ax.add_collection(self.lost_band)
        self.pass_rays = LineCollection([], colors=paint.GREEN, linewidths=.85, zorder=3)
        self.lost_rays = LineCollection([], colors=paint.RED, linewidths=.9, linestyles="dashed", zorder=3)
        ax.add_collection(self.pass_rays)
        ax.add_collection(self.lost_rays)
        self.stops = ax.scatter([], [], marker="x", s=35, color=paint.RED, zorder=7)
        self.hits = ax.scatter([], [], s=12, color=paint.GREEN, zorder=6)
        self.axes_points = ax.scatter([0., 0.], [0., 0.], marker="+", s=95,
                                      color=[paint.CYAN, paint.ORANGE], zorder=6)
        self.gap, = ax.plot([], [], linestyle="--", marker="o", markersize=4,
                            color=paint.RED, linewidth=1.7, zorder=7)
        self.gap_label = ax.annotate("", xy=(0, 0), xytext=(15, -23), textcoords="offset points",
                                    fontsize=9, zorder=9, annotation_clip=True,
                                    arrowprops=dict(arrowstyle="-", color=paint.MUTED, linewidth=.7),
                                    bbox=dict(boxstyle="round,pad=.3", facecolor=paint.PANEL,
                                              edgecolor=paint.EDGE, alpha=.97))
        self.beam_dimensions = {}
        for key, color in (("input", paint.BLUE), ("output", paint.GREEN)):
            line, = ax.plot([], [], color=color, linewidth=1.25, marker="_",
                            markersize=9, markeredgewidth=1.5, zorder=8)
            label = ax.annotate("", xy=(0, 0), xytext=(0, 24), textcoords="offset points",
                                ha="center", va="bottom", fontsize=9, color=color,
                                zorder=10, annotation_clip=True,
                                arrowprops=dict(arrowstyle="-", color=color, linewidth=.8),
                                bbox=dict(boxstyle="round,pad=.35", facecolor=paint.PANEL,
                                          edgecolor=paint.EDGE, alpha=.97))
            self.beam_dimensions[key] = (line, label)
        self.delta_h_label = ax.annotate(
            "", xy=(0, 0), xytext=(0, -24), textcoords="offset points",
            ha="center", va="top", fontsize=9, color=paint.GREEN,
            zorder=10, annotation_clip=True,
            arrowprops=dict(arrowstyle="-", color=paint.GREEN, linewidth=.8),
            bbox=dict(boxstyle="round,pad=.35", facecolor=paint.PANEL,
                      edgecolor=paint.EDGE, alpha=.97),
        )
        # No Axes title outside the figure: explicit, top-anchored header text.
        ha.set_title("")
        self.title = ha.text(0, 1, "Live side view | Geometry preview", transform=ha.transAxes,
                             va="top", ha="left", fontsize=11, weight="bold", color=paint.INK)
        self.info = ha.text(.008, .8, "", transform=ha.transAxes, va="top", ha="left",
                            fontsize=9, color=paint.INK, zorder=10,
                            bbox=dict(boxstyle="round,pad=.45", facecolor=paint.PANEL,
                                      edgecolor=paint.GRID, alpha=.97))
        self.alert = ha.text(.992, .8, "", transform=ha.transAxes, va="top", ha="right",
                             fontsize=9, weight="bold", color=paint.RED, zorder=11,
                             bbox=dict(boxstyle="round,pad=.45", facecolor=paint.ERROR,
                                       edgecolor="#df727a", alpha=.98))
        self.empty = ax.text(.5, .48, "", transform=ax.transAxes, ha="center", va="center",
                             fontsize=12, color=paint.RED, wrap=True)
        self.footnote = ax.text(.015, .018,
                                "Geometry only | uniform beam | active apertures | 2D surfaces; no holders",
                                transform=ax.transAxes, fontsize=9, color=paint.MUTED, zorder=9,
                                bbox=dict(facecolor=paint.PANEL, edgecolor="none", alpha=.9, pad=3))
        handles = [self.mirror, self.grating,
                   Line2D([], [], color=paint.GREEN, label="Accepted ray / beam"),
                   Line2D([], [], color=paint.RED, linestyle="--", label="Lost ray"),
                   Line2D([], [], color="#a0aab5", linewidth=4, label="Inactive edge margin"),
                   Line2D([], [], color=paint.CYAN, marker="+", linestyle="None", label="Grating axis"),
                   Line2D([], [], color=paint.ORANGE, marker="+", linestyle="None", label="Mirror axis")]
        self.legend_handles = handles
        self._legend_columns = 2
        self.legend = ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=.96, ncol=2)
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
            self.ax.tick_params(labelsize=9)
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
            color = paint.BLUE if key == 'input' else paint.AMBER if is_kinematic else paint.GREEN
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
            color = paint.AMBER if is_kinematic else paint.GREEN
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
            color = paint.AMBER if state['angle_warnings'] else paint.GREEN
            self.pass_rays.set_color(color)
            self.pass_band.set_facecolor(color)
            self.legend.get_lines()[2].set_color(color)
            self.axes_points.set_offsets([[0., 0.], [p.mirror_axis_dx_mm, p.mirror_grating_axis_dy_mm]])
            points = state['clearance_points']
            self.gap.set_data(points[:, 0], points[:, 1])
            self.gap.set_color(paint.RED if state['collision'] else paint.MUTED)
            self.gap_label.xy = tuple(np.mean(points, axis=0))
            self.gap_label.set_text(f"d = {state['clearance_mm']:.4f} mm")
            self.gap_label.set_color(paint.RED if state['collision'] else paint.MUTED)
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
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from beamline_core.ui_controls import WorkbenchPlotToolbar

        self.figure = Figure(figsize=(11.2, 7.6), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar_frame = ttk.Frame(self, style="Mono.Card.TFrame")
        self.design_palette = design_palette
        self.toolbar_frame.pack(side="top" if design_palette else "bottom", fill="x")
        self.toolbar = WorkbenchPlotToolbar(self.canvas, self.toolbar_frame, design_controls=design_palette, palette=not design_palette)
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
            axis.tick_params(labelsize=9*scale)
            colorbar.ax.yaxis.label.set_fontsize(8*scale)
            colorbar.ax.tick_params(labelsize=9*scale)
            if self.scales['y'] == 'linear':
                axis.yaxis.set_major_locator(MaxNLocator(nbins=max(3, min(10, int(4*height)-5))))

    def placeholder(self):
        self.live_sideview = None
        self.axes_map = {}
        self.result = None
        self.figure.clear()
        self.figure.set_layout_engine(None)
        self.figure.text(.5, .58, "Your PGM operating range", ha="center", va="center",
                         fontsize=23, weight="bold", color=paint.INK)
        self.figure.text(.5, .46, "Set the scan and mechanical parameters, then start the calculation.", ha="center",
                         va="center", fontsize=12, color=paint.MUTED)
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
                    ax.legend(handles, labels, loc="lower right", fontsize=9,
                              ncol=2, framealpha=.90, borderpad=.35,
                              labelspacing=.35, columnspacing=.8, handlelength=1.7)
                else:
                    ax.legend(handles, labels, loc="lower right", fontsize=9)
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
        mesh, _cbar = _plot_map_on_axis(self.figure, ax, e, c, data, geom, p, title, bar,
                                        external_legend=self.design_palette, **options)
        if self.design_palette:
            ax.set_title('')
            ax.set_title(_map_limits_caption(result), loc='left', fontsize=9,
                         pad=24 if ax.get_legend() else 8, color=paint.INK)
            ax.set_xlabel('Photon energy [eV]')
            ax.spines[:].set_color(paint.EDGE)
            _cbar.outline.set_edgecolor(paint.EDGE)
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
            ax.set_xlabel("Photon energy [eV]", fontsize=9)
        self.axes_map[ax] = index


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
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from beamline_core.ui_controls import WorkbenchPlotToolbar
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
        self.toolbar = WorkbenchPlotToolbar(self.canvas, toolbar_box)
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
        self._control_canvas=tk.Canvas(shell,height=145,highlightthickness=0,background=paint.PANEL,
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
                cycle = paint.SERIES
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
        for ax in self.axes:
            ax.tick_params(axis="both",labelsize=(8.5 if compact else 9))
            ax.yaxis.label.set_fontsize(9 if compact else 10)
            ax.xaxis.label.set_fontsize(9 if compact else 10)
            ax.xaxis.get_offset_text().set_fontsize(8.5 if compact else 9)
            ax.yaxis.get_offset_text().set_fontsize(8.5 if compact else 9)
        title=(f"{self.data['material']} | Optical constants" if compact else
               f"{self.data['material']} | Optical constants\nDensity = {self.data['density_g_cm3']:g} g/cm3")
        self.axes[0].set_title(title,fontsize=10 if compact else 11,pad=5 if compact else 10)
        legend=self.axes[0].get_legend()
        if legend:
            for text in legend.get_texts():text.set_fontsize(8.5 if compact else 9)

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


class CrossSectionPane(ttk.Frame if ttk is not None else object):
    """Interactive 1-D result viewer. Only stored arrays are accessed here."""
    def __init__(self, parent, changed_callback, hover_callback):
        super().__init__(parent, style="Mono.Card.TFrame")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from beamline_core.ui_controls import WorkbenchPlotToolbar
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
        self.toolbar = WorkbenchPlotToolbar(self.canvas, toolbar_box)
        self.toolbar.pack(fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax = self.figure.add_subplot(111)
        self.line, = self.ax.plot([], [], linewidth=1.7)
        self._refined_spans = []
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
        self._clear_refined_spans()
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

    def _clear_refined_spans(self):
        for span in self._refined_spans:
            span.remove()
        self._refined_spans.clear()

    def follow_refined_map(self, panel):
        """Open the active map at the current c, or inside the zoomed patch."""
        self.panel_text.set(self.titles[panel-1])
        self._state['panel'] = panel
        self._sync_scale_controls()
        grid = self.result['summary']['design_grid']
        local = grid.get('checked_refinement') or {}
        patches = local.get('patches') or []
        if local.get('source') == 'zoom' and len(patches) == 1:
            rows = patches[0]['c']
            if not rows[0] <= self._c <= rows[-1]:
                self._set_c(rows[len(rows)//2])
                self._clamp_note = 'Selected a row inside the refined zoom. '
        self._axes_key = None
        self.flush()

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
        self._clear_refined_spans()
        grid = self.result.get('summary', {}).get('design_grid') or {}
        patches = (grid.get('checked_refinement') or {}).get('patches') or []
        for patch in patches:
            if patch['c'][0] <= self._c <= patch['c'][-1]:
                energies = patch['energy_eV']
                self._refined_spans.append(self.ax.axvspan(
                    energies[0], energies[-1], color=self.line.get_color(), alpha=.12, zorder=0))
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
        status = 'Refined grid' if grid.get('refined_from') else 'Stored result'
        if patches:
            status = 'Shaded · refined range' if self._refined_spans else 'Outside refined c range'
        self.source_text.set(f"{status} | {source_name} | {data['polarization']} polarization | "
                             f"{len(z):,} energy points | c = {self._c:.7g}")
        method = (f"Linear c interpolation between {data['c_lower']:.7g} and {data['c_upper']:.7g}."
                  if data["interpolated"] else f"Original stored row at c = {self._c:.7g}.")
        note = self._clamp_note+method
        if patches:
            note += ' Refined c ranges ' + ', '.join(
                f"{p['c'][0]:.7g}–{p['c'][-1]:.7g}" for p in patches)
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
        self.ax.tick_params(labelsize=8.5 if compact else 9)
        self.ax.xaxis.label.set_fontsize(9 if compact else 10)
        self.ax.yaxis.label.set_fontsize(9 if compact else 10)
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


_MECHANICAL_KEYS = (
    {row[0] for row in PARAMETER_GROUPS['PGM']} - RML_GEOMETRY_KEYS
    - {'beam_height_mm', GEOMETRY_DERIVED_EDGE}
) | set(GEOMETRY_AUTO_FIELDS.values())


def _validated_mechanics(raw):
    """Validate the mechanical group independently of any unfinished scan edits."""
    values, _ = validate_configuration({key: raw[key] for key in _MECHANICAL_KEYS})
    return {key: values[key] for key in _MECHANICAL_KEYS}


class SX700App:
    """Desktop controller; all Tk/Matplotlib interactions stay on the GUI thread."""
    BG = paint.BASE
    NAVY = paint.HEADER
    INK = paint.INK
    MUTED = paint.MUTED

    def __init__(self, root, output_directory=None, *, energy_map=None, beam_profile_request=None,
                 worker_script=None, aperture_inputs=None, workbench=None):
        self.root = root
        self.workbench = workbench
        self.embedded = workbench is not None
        self._rml_ready = False
        self._active_rml_sha = None
        self._mechanics_key = None
        self._mechanics_job = None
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
        self.BG, self.NAVY, self.INK, self.MUTED = paint.BASE, paint.HEADER, paint.INK, paint.MUTED
        style = ttk.Style(self.root)
        if not self.embedded:
            from beamline_core.ui_controls import use_workbench_theme
            use_workbench_theme(style, self.root)
        font = self.workbench.font if self.embedded else ("Segoe UI" if sys.platform == "win32" else "DejaVu Sans")
        self.ui_font = font
        if self.embedded:
            style.layout('Design.Plot.TNotebook.Tab', [])
            style.configure('Design.Plot.TNotebook', background=paint.PANEL, borderwidth=0, tabmargins=0)
        if not self.embedded:
            from beamline_core.ui_controls import configure_workbench_fonts

            configure_workbench_fonts(self.root, font)
            paint.configure_controls(style, self.root)
        style.configure("Mono.Card.TFrame", background=paint.PANEL)
        style.configure("Mono.Card.TLabel", background=paint.PANEL, foreground=self.INK)
        style.configure("Mono.Muted.TLabel", background=paint.PANEL, foreground=self.MUTED, font="TkDefaultFont")
        style.configure("Mono.Section.TLabel", background=paint.PANEL, foreground=paint.AMBER, font=(font,10,"bold"))
        style.configure("Mono.TNotebook", background=self.BG, borderwidth=0)
        style.configure("Mono.TNotebook.Tab", padding=(9,7))
        style.configure("Mono.TEntry", padding=5)
        style.configure("Mono.TCombobox", padding=4)
        style.configure("Mono.TCheckbutton", padding=3)
        style.configure("Mono.TButton", padding=(10,7))
        style.configure("Mono.Auto.Toolbutton", padding=(5,3))
        style.configure("Mono.Preview.TEntry", padding=(5,2))
        style.configure("Mono.Preview.TButton", padding=(8,4))
        style.configure("Mono.Compact.Preview.TEntry", padding=(4,1))
        style.configure("Mono.Compact.Preview.TButton", padding=(6,2))
        style.configure("Mono.Help.TButton", padding=(2,1), font=(font,10,"bold"), foreground=paint.AMBER)
        style.configure("Mono.Calc.TButton", padding=(14,11))
        style.configure("Mono.Stop.TButton", foreground=paint.RED, padding=(13,11))
        style.configure("Mono.Thin.Horizontal.TProgressbar", troughcolor=paint.FIELD, background=paint.AMBER,
                        borderwidth=0, thickness=7)
        style.configure("Mono.Treeview", font="TkDefaultFont", fieldbackground=paint.PANEL, background=paint.PANEL)
        if not self.embedded:
            import tkinter.font as tkfont
            spacing = tkfont.nametofont('TkDefaultFont', root=self.root).metrics('linespace')
            style.configure("Mono.Treeview", rowheight=spacing+round(self.root.winfo_fpixels('5p')))
        style.configure("Mono.Treeview.Heading", font=(font,10,"bold"), background=paint.FIELD, padding=7)

    def _use_pane_styles(self,parent):
        styled = {'TNotebook','TEntry','TCombobox','TButton','TCheckbutton','Treeview'}
        for widget in parent.winfo_children():
            name = widget.winfo_class()
            if name in styled and not widget.cget('style'):
                widget.configure(style='Mono.'+name)
            self._use_pane_styles(widget)

    def _optic_styles(self):
        style = ttk.Style(self.root)
        style.layout('OpticPath.TRadiobutton', style.layout('Toolbutton'))
        style.configure('OpticPath.TRadiobutton', background=paint.PANEL, foreground=paint.INK,
                        borderwidth=1, bordercolor=paint.GRID, lightcolor=paint.GRID,
                        darkcolor=paint.GRID, padding=(8,7), anchor='center',
                        font=(self.ui_font,10,'bold'))
        style.map('OpticPath.TRadiobutton',
                  background=[('selected',paint.SELECTED),('active',paint.HOVER)],
                  foreground=[('disabled',paint.DISABLED),('selected',paint.AMBER)],
                  bordercolor=[('focus',paint.AMBER),('selected',paint.AMBER)])
        style.configure('OpticPath.TLabel', background=self.workbench.BG)
        style.configure('OpticPath.Caption.TLabel', background=self.workbench.BG,
                        foreground=paint.MUTED, font="TkDefaultFont")
        style.configure('Inspector.Compact.TButton', anchor='w', font="TkDefaultFont",
                        padding=(5,4))

    def _build_workbench_layout(self):
        self._optic_styles()
        workspace = ttk.Frame(self.root, style='Design.Surface.TFrame', padding=(14,9,14,7))
        workspace.pack(fill='both', expand=True)
        heading = ttk.Frame(workspace, style='Design.Surface.TFrame')
        heading.pack(fill='x')
        ttk.Label(heading, text='MonoDesign', style='OpticPath.TLabel',
                  font=(self.ui_font,14,'bold')).pack(side='left')
        self.design_plot_caption = tk.StringVar(value='PGM · Geometrical limits and optical efficiency')
        ttk.Label(workspace, textvariable=self.design_plot_caption,
                  style='OpticPath.Caption.TLabel').pack(fill='x')
        self.design_plot_actions = tk.Frame(workspace, background=self.workbench.BG)
        self.design_plot_actions.pack(fill='x', pady=(8,8))
        connector = tk.Frame(self.design_plot_actions, background=paint.GRID, height=1)
        connector.place(relx=.02, rely=.5, relwidth=.96)

        self.main_paned = ttk.Panedwindow(workspace, orient='horizontal', style='Design.TPanedwindow')
        self.main_paned.pack(fill='both', expand=True)
        self.right = ttk.Frame(self.main_paned, style='Design.Card.TFrame')
        self.inspector = ttk.Frame(self.main_paned, style='Design.Card.TFrame')
        self.main_paned.add(self.inspector, weight=0)
        self.main_paned.add(self.right, weight=1)
        self.main_paned.bind('<Map>', lambda _event: self.root.after_idle(self._size_workbench_form), add='+')
        self._build_optics_inspector(workspace)
        self.param_view = tk.StringVar(value='')
        self.param_body = ttk.Frame(self.inspector_scroll.body, style='Card.TFrame')
        self.pages = {name: ttk.Frame(self.param_body, style='Mono.Card.TFrame', padding=(9,4,9,7))
                      for name in ('Scan settings','PGM','Profile')}
        scan = self.pages['Scan settings']
        pgm = self.pages['PGM']
        self.optics_hint = tk.StringVar()
        ttk.Label(scan, text='Grid detail', style='Mono.Muted.TLabel').pack(anchor='w')
        self.design_grid_detail = tk.StringVar(value=self.workbench.scan_grid_detail.get())
        self.grid_detail_editor = ttk.Combobox(scan, textvariable=self.design_grid_detail,
            values=('Quick','Standard','Fine','Precise','Custom'), state='readonly')
        self.grid_detail_editor.pack(fill='x', pady=(3,7))
        self.grid_detail_editor.bind('<<ComboboxSelected>>',self._grid_detail_changed)
        ToolTip(self.grid_detail_editor,'Quick, Standard and Fine set the shared Energy Maps grid steps. '
                'Precise calculates both optical components at every MonoDesign grid point. '
                'The energy and c fields above are shared with Energy Maps.')
        ttk.Label(scan, text='Incident beam', style='Mono.Muted.TLabel').pack(anchor='w', pady=(6,0))
        self.beam_selector = ttk.Combobox(scan,textvariable=self.beam_profile_source,state='readonly',
            values=('RML profile','Beam height'))
        self.beam_selector.pack(fill='x',pady=(4,5))
        self.beam_selector.bind('<<ComboboxSelected>>',self._change_profile_source)
        ToolTip(self.beam_selector,'Dipole: trace the energy range up to M2 or reuse matching profiles. '
            'Undulator: use a saved reference profile or the configured height. Beam height selects a uniform beam.')
        self.beam_input = ttk.Frame(scan,style='Card.TFrame')
        self.beam_input.pack(fill='x')
        self._create_editor(self.beam_input,PARAMETER_SPECS['beam_height_mm'])
        self.au1_design_caption = tk.StringVar()
        if self._incident_aperture_inputs:
            self._build_incident_aperture_inputs(self.beam_input)
            self._workbench_form_note(scan, textvariable=self.au1_design_caption)
        self.grid_settings_link = ttk.Button(scan,text='Open Energy maps…',style='Action.TButton',
                                             command=self.workbench._open_mono_design_grid_settings)
        self.grid_settings_link.pack(anchor='w', pady=(5,0))
        ToolTip(self.grid_settings_link, 'Edit the shared energy and c range in Energy Maps.')
        self.optics_note = self._workbench_form_note(scan, textvariable=self.optics_hint)
        self.rml_caption = tk.StringVar()
        ttk.Label(pgm,text='Active RML optics',style='Section.TLabel').pack(anchor='w')
        self._workbench_form_note(pgm,textvariable=self.rml_caption)
        self._workbench_form_note(pgm,text='Coating optics use the Workbench’s bundled CXRO (Henke) data.')
        ttk.Label(pgm,text='Mechanical dimensions',style='Section.TLabel').pack(anchor='w',pady=(10,0))
        self._workbench_form_note(pgm,text='Valid edits are saved locally for this RML. '
                                  'They affect MonoDesign and its Side view. Ray tracing uses the RML.')
        self.mechanics_status = tk.StringVar()
        self._workbench_form_note(pgm, textvariable=self.mechanics_status)
        self.mechanics_reset = ttk.Button(pgm, text='Reset mechanical settings', style='Action.TButton',
                                          command=self._reset_mechanics)
        self.mechanics_reset.pack(anchor='w', pady=(3,5))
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
            inspector_width = min(round(self.root.winfo_fpixels('1i') * 2.65), width * 3 // 10)
            self.main_paned.sashpos(0, inspector_width)
            self._form_sized = True

    def _build_optics_inspector(self, workspace):
        # Keep the active beam definition and run actions visible with inputs hidden.
        actions = ttk.Frame(workspace, style='Card.TFrame', padding=(9,6))
        actions.pack(before=self.main_paned, side='bottom', fill='x', pady=(6,0))
        actions.columnconfigure(0, weight=1)
        self.beam_notice = ttk.Label(actions, style='Card.TLabel', padding=(8,4),
                                     justify='left', anchor='w', wraplength=420)
        self.beam_notice.grid(row=0, column=0, sticky='ew')
        self.beam_notice.bind('<Configure>', lambda event:
                              self.beam_notice.configure(wraplength=max(80,event.width-16)))
        self.trace_profile_button = ttk.Button(actions, text='Trace RML profile',
            command=lambda:self.start_calculation(trace_incident=True))
        ToolTip(self.trace_profile_button, 'Trace the undulator reference point or reuse its matching '
                'saved profile before M2. This also calculates the design.')
        self.calc_button = ttk.Button(actions, text='Run Design', style='Run.TButton',
                                      command=self.start_calculation)
        self.calc_button.grid(row=0, column=2, padx=(8,0), sticky='ns')
        self.cancel_button = ttk.Button(actions, text='Stop', style='Stop.TButton',
                                        command=self.cancel_calculation, state='disabled')
        # Scroll the readout and setup buttons together with the active form.
        # A long readout can otherwise push the form out of a short window.
        self.inspector_scroll = ScrollPage(self.inspector, compact=True)
        self.inspector_scroll.pack(fill='both', expand=True)
        content = self.inspector_scroll.body
        content.configure(padding=0)
        header = ttk.Frame(content, style='Card.TFrame', padding=(9,7,9,3))
        header.pack(fill='x')
        ttk.Label(header, text='Inspector', style='Section.TLabel').pack(anchor='w')
        self.inspector_title = tk.StringVar(value='Combined')
        ttk.Label(header, textvariable=self.inspector_title, style='Mono.Card.TLabel',
                  font=(self.ui_font,12,'bold')).pack(fill='x', pady=(3,0))
        self.inspector_readout = tk.StringVar()
        self._workbench_form_note(header,textvariable=self.inspector_readout)
        self.inspect_beam_button = ttk.Button(header, text='View incident beam',
            command=lambda: self.output_tabs.select(self.incident_frame))
        self._build_shared_grid(content)
        settings = ttk.Frame(content, style='Card.TFrame', padding=(9,4,9,5))
        settings.pack(fill='x')
        self.setup_page_buttons = {}
        for key, title in (('Scan settings','Scan settings'), ('PGM','Mechanical settings'),
                           ('Profile','RML profile settings')):
            button = ttk.Button(settings, style='Inspector.Compact.TButton',
                                command=lambda page=key: self._toggle_design_setup(page))
            button.pack(fill='x', pady=(0,3))
            self.setup_page_buttons[key] = (title,button)

    def _build_shared_grid(self, content):
        # Both views edit the same Tk variables, including uncommitted c ranges.
        box = ttk.Frame(content, style='Card.TFrame', padding=(9,4,9,4))
        box.pack(fill='x')
        ttk.Label(box, text='Scan grid · shared with Energy maps', style='Section.TLabel',
                  wraplength=220).pack(fill='x')
        fields = ttk.Frame(box, style='Card.TFrame')
        fields.pack(fill='x', pady=(4, 3))
        self.grid_entries = {}
        for col, label in enumerate(('Start', 'Stop', 'Step'), 1):
            fields.columnconfigure(col, weight=1, uniform='scan')
            ttk.Label(fields, text=label, style='Mono.Muted.TLabel').grid(row=0, column=col)
        energy = ('energy_min_ev', 'energy_max_ev', 'energy_step_ev')
        rows = (('E [eV]', energy, [self.workbench.variables[k] for k in energy]),
                ('c', ('c_start', 'c_stop', 'c_step'), self.workbench._c_range_inputs))
        for row, (title, keys, variables) in enumerate(rows, 1):
            ttk.Label(fields, text=title, style='Mono.Card.TLabel').grid(row=row, column=0, sticky='w')
            for col, (key, variable) in enumerate(zip(keys, variables), 1):
                entry = ttk.Entry(fields, width=4, textvariable=variable, style='Mono.Compact.Preview.TEntry')
                entry.grid(row=row, column=col, sticky='ew', padx=(4,0), pady=2)
                self.grid_entries[key] = entry
        self.grid_caption = tk.StringVar()
        self.grid_readout = self._workbench_form_note(box, textvariable=self.grid_caption)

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
        self.inspector_scroll.after_idle(self._reveal_setup)

    def _reveal_setup(self):
        area = self.inspector_scroll
        current = self.param_view.get()
        top = self.setup_page_buttons[current][1].master.winfo_y() if current else 0
        area.canvas.yview_moveto(top / max(1, area.body.winfo_reqheight()))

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
            beam = (self._result_beam_text(result) if result else 'No design calculated')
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
        tk.Label(header, text="PGM WORKBENCH", font=(self.ui_font,12), bg=self.NAVY, fg=paint.MUTED).pack(side="left")
        tk.Label(header, text="0.170  /  Geometry + Optics + RCWA", font=(self.ui_font,10), bg=self.NAVY, fg=paint.MUTED).pack(side="right",padx=24)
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
        self.hover_label=ttk.Label(bottom,textvariable=self.hover_text,font="TkDefaultFont",foreground=self.MUTED,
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
            tip = ('Full clear entrance opening. Shared with Performance, Heatload and Broadband. '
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
                text += ('\nRun Design updates the broadband profile for this opening.' if self._dipole_rml()
                         else '\nRun Design looks for a saved profile at this opening. Otherwise it uses the beam height.')
        self._incident_aperture_caption.set(text)

    def _create_touchdiff_field(self, parent):
        row = ttk.Frame(parent,style="Mono.Card.TFrame")
        row.pack(fill="x",pady=4)
        row.columnconfigure(1,weight=1,minsize=0 if self.embedded else 76)
        ttk.Label(row,text="Touchdiff · median" if self.embedded else "Touchdiff",
                  style="Mono.Card.TLabel",width=0 if self.embedded else 19,anchor="w").grid(
                      row=0,column=0,columnspan=2 if self.embedded else 1,sticky="w",padx=(0,5))
        self.touchdiff_entry = ttk.Entry(row,textvariable=self.touchdiff_text,width=14,justify="right",
                                         state="readonly",takefocus=False)
        value_row = int(self.embedded)
        self.touchdiff_entry.grid(row=value_row,column=0 if self.embedded else 1,
                                  columnspan=2 if self.embedded else 1,sticky="ew")
        ttk.Label(row,text="deg",style="Mono.Muted.TLabel",width=0 if self.embedded else 6).grid(row=value_row,column=2,sticky="w",padx=(6,0))
        button = ttk.Button(row,text="?",width=2,style="Mono.Help.TButton")
        button.grid(row=0,column=2 if self.embedded else 3,sticky="e",padx=(4,0))
        self._touch_help_base = ("TOUCHDIFF [deg]\n\nRead-only geometry diagnostic: abs(Theta - abs(beta)). "
            "Theta and beta are normal angles; signed beta is negative. This is the acute angle between "
            "the mirror and grating surfaces at d = Critical clearance, NOT the current Side view angle. "
            "The boundary is generally a curve, not a single universal angle. Shown: median of exact "
            "clearance crossings sampled across the current Energy/c scan. No RCWA or material files. "
            "Updates automatically after geometry, scan bounds or clearance edits. Output-grid density "
            "does not affect it. n/a means no unique crossing. -- means incomplete input. "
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

    def _preview_defaults(self, raw):
        # The dipole controls have no single-energy profile editor. A partial
        # entry left over from an undulator must not block a broadband run.
        if self.embedded and self._dipole_rml() and self.beam_profile_source.get() == 'RML profile':
            for key, lower in (('example_energy_eV',0.), ('example_c',1.), ('beam_height_mm',0.)):
                if key in raw:
                    try:
                        value = _parse_parameter(key, raw[key])
                        if math.isfinite(value) and (value > lower or key == 'beam_height_mm' and value == 0.):
                            continue
                    except (ValueError, TypeError):
                        pass
                    raw[key] = DEFAULT_PARAMETERS[key]

    def _live_geometry_inputs(self, keys):
        raw = {key:self.variables[key].get() for key in keys if key in self.variables}
        if self.embedded:
            if self._grid_parameters is None:
                raise ValueError(self.grid_caption.get())
            raw.update({key:self._grid_parameters[key] for key in keys if key not in raw})
        self._preview_defaults(raw)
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
            self.touchdiff_text.set(f"{value:.3f}" if np.isfinite(value) else "n/a")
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
        heading, main = self.workbench._toolbar_groups(main)
        self.design_map_title = tk.StringVar(value='Mirror x grating x geometry')
        ttk.Label(heading, textvariable=self.design_map_title, style='Mono.Card.TLabel',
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
        self.workbench._result_cache_button(main, 'monodesign').pack(side='right', padx=(6,0))
        self.design_result_caption = tk.StringVar(value='Run Design to calculate the E/c maps.')
        result = ttk.Label(self.right, textvariable=self.design_result_caption, style='Card.TLabel',
                           padding=(14,4,12,6), anchor='w')
        result.bind('<Configure>', lambda event:result.configure(wraplength=max(80,event.width-26)))
        self.design_result_label = result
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
            menu.add_command(label=name, command=lambda target=view: self._open_design_view(target))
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
        if self.scales_row.winfo_manager():
            self.scales_row.pack_forget()
        else:
            self.scales_row.pack(fill='x', before=self.single_plot)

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
                card=tk.Frame(self.metrics_frame,bg=paint.FIELD,padx=14,pady=9)
                self.metric_cards.append(card)
                card.grid(row=0,column=index,sticky="nsew",padx=4)
                self.metrics_frame.columnconfigure(index,weight=1)
                tk.Label(card,text=label,bg=paint.FIELD,fg=self.MUTED,font=(self.ui_font,10,"bold")).pack(anchor="w")
                value=tk.StringVar(value="--")
                self.metric_values[key]=value
                value_label=tk.Label(card,textvariable=value,bg=paint.FIELD,fg=self.INK,font=(self.ui_font,19,"bold"))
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
        self.map_palette = map_control(scales_row)
        self.map_palette.pack(side='left', padx=(0,8))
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
            from beamline_core.ui_scaling import WorkbenchFigureCanvasTkAgg

            self.incident_frame = ttk.Frame(self.output_tabs,style='Mono.Card.TFrame')
            self.output_tabs.add(self.incident_frame,text='Incident beam')
            profile_page = self.pages['Profile']
            for key in ('example_energy_eV','example_c'):
                self._create_editor(profile_page,PARAMETER_SPECS[key])
            self._workbench_form_note(profile_page,
                text='Trace RML profile calculates the design using this reference point for clipping across the map.')
            self.incident_figure = Figure(figsize=(7,4.2),layout='constrained')
            self.incident_figure.get_layout_engine().set(rect=(.02,.01,.92,.98))
            map_control(self.incident_frame).pack(anchor='w', padx=8, pady=3)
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
        self.details_text=tk.Text(details_body,wrap="word",font=("Consolas",10),bg=paint.PANEL,fg=self.INK,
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
            self.log=tk.Text(log_frame,wrap="word",font=("Consolas",10),bg=paint.BASE,fg=paint.INK,
                             insertbackground=paint.PANEL,relief="flat",padx=14,pady=12,state="disabled",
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
                                   bg=paint.INFO,fg=paint.BLUE,padx=8,pady=5,font="TkDefaultFont",wraplength=850)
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
            self.side_status.configure(text=str(exc) or "Enter a valid number.",bg=paint.ERROR,fg=paint.RED)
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
                        and (saved.get('bands') or (not self._dipole_rml()
                             and saved['energy_eV'] == values['example_energy_eV'] and saved['c'] == values['example_c']))
                        and self.result['parameters']['groove_density_l_mm'] == values['groove_density_l_mm']):
                    profile = saved
                if profile and profile.get('bands'):
                    energy = self._side_current['energy']
                    if energy is None or 'example_energy_eV' in changes:
                        energy = values['example_energy_eV']
                    energy = np.clip(energy, SIDEVIEW_MIN_ENERGY_EV, max(SIDEVIEW_MIN_ENERGY_EV, p.energy_max_eV))
                    if not profile['edges_eV'][0] <= energy <= profile['edges_eV'][-1]:
                        profile = None
                if profile:
                    values['beam_height_mm'] = 2.*max(abs(profile['y_mm'][0]),abs(profile['y_mm'][-1]))
        except (ValueError,tk.TclError,TypeError) as exc:
            self._side_valid=False
            self._side_state=None
            message="Preview paused: "+str(exc)
            self.side_status.configure(text=message,bg=paint.ERROR,fg=paint.RED)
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
            bg,fg=paint.ERROR,paint.RED
        elif state["collision"]:
            status=(f"collision warning!   d = {state['clearance_mm']:.4f} mm < crit_distance = {p.crit_distance:.4f} mm. "
                    "Mechanically inadmissible; displayed Geometry % does not include a clearance cut.")
            if state["angle_warnings"]:status+="  ANGLE LIMIT: "+"; ".join(state["angle_warnings"])
            bg,fg=paint.ERROR,paint.RED
        elif state["angle_warnings"]:
            status="ANGLE LIMIT: "+"; ".join(state["angle_warnings"])+". Geometry throughput = 0%."
            bg,fg=paint.SELECTED,paint.AMBER
        else:
            status=(f"Live geometry: {state['throughput_percent']:.2f}% pass / {state['loss_percent']:.2f}% loss. "
                    f"Clearance {state['clearance_mm']:.4f} mm >= {p.crit_distance:g} mm. "
                    f"h_in {state['input_height_mm']:.3f} / h_out {state['output_height_mm']:.3f} mm. "
                    "Preview only; Calc uses PGM inputs.")
            bg,fg=(paint.SUCCESS,paint.GREEN) if state['throughput_percent']>=100-1e-8 else (paint.SELECTED,paint.AMBER)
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
        selected = (9,2)
        for size, padding in ((10,9),(10,4),(10,2),(9,2)):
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
                entry.configure(style="Mono.Compact.Preview.TEntry" if compact else "Mono.Preview.TEntry")
                entry.grid_configure(pady=1 if compact else 2)
            for button in (self.side_reset_button,self.side_fit_button,self.side_range_button):
                button.configure(style="Mono.Compact.Preview.TButton" if compact else "Mono.Preview.TButton")
            self.side_status.configure(pady=3 if compact else 5)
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
        self.field_labels[key].configure(foreground=self.INK if enabled else paint.DISABLED)

    def _controls_busy(self):
        return self.busy or (self.embedded and (self.workbench.busy or self.workbench._cooling_running))

    def _mechanics_file(self):
        digest = sha256(self._mechanics_key.encode('utf-8')).hexdigest()
        return self.workbench._settings_file.with_name('monodesign_mechanics') / (digest + '.json')

    def _read_mechanics(self):
        defaults = self._mechanics_defaults
        self.mechanics_status.set('Using RML and model defaults.')
        if not self._mechanics_key:
            return defaults
        try:
            data = json.loads(self._mechanics_file().read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('rml') != self._mechanics_key:
                raise ValueError('Wrong RML')
            edits = data.get('overrides')
            if not isinstance(edits, dict) or not edits.keys() <= _MECHANICAL_KEYS:
                raise ValueError('Unknown mechanical settings')
            if edits:
                settings = _validated_mechanics({**defaults, **edits})
                self.mechanics_status.set('Loaded mechanical settings for this RML.')
                return settings
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, OverflowError, OSError):
            self.mechanics_status.set('Cannot load saved mechanics. Using RML and model defaults.')
        return defaults

    def _flush_mechanics(self):
        if self._mechanics_job is None:
            return
        self.root.after_cancel(self._mechanics_job)
        self._mechanics_job = None
        try:
            values = _validated_mechanics({k: self.variables[k].get() for k in _MECHANICAL_KEYS})
            # Only manual overrides should follow subsequent edits of the original RML.
            edits = {k: v for k, v in values.items() if v != self._mechanics_defaults[k]
                     and not (k in GEOMETRY_AUTO_FIELDS and values[GEOMETRY_AUTO_FIELDS[k]])}
            _atomic_json(self._mechanics_file(), dict(rml=self._mechanics_key, overrides=edits))
            self.mechanics_status.set('Saved for this RML.' if edits else 'Using RML and model defaults.')
        except (ValueError, TypeError, OverflowError) as error:
            self.mechanics_status.set(f'Not saved. {error}')
        except OSError as error:
            self.mechanics_status.set(f'Cannot save mechanical settings. {error}')

    def _set_mechanics(self, values):
        previous = self._suspend
        self._suspend = True
        try:
            for key, value in values.items():
                self.variables[key].set(value if isinstance(value, bool) else str(value))
        finally:
            self._suspend = previous
        self._side_pending_inputs.update(_MECHANICAL_KEYS)

    def _reset_mechanics(self):
        if not self._rml_ready or self._controls_busy():
            return
        self._set_mechanics(self._mechanics_defaults)
        self._parameter_changed('mirror_length_mm')
        self._flush_mechanics()

    def sync_rml(self, parameters, caption, optics_unavailable=(), rml_sha=None, mechanics_key=None):
        self._rml_ready = parameters is not None
        new_rml = rml_sha != self._active_rml_sha or mechanics_key != self._mechanics_key
        if new_rml:
            self._flush_mechanics()
            self._mechanics_key = mechanics_key
        self._active_rml_sha = rml_sha
        self._optics_unavailable = tuple(optics_unavailable)
        self.rml_caption.set(caption)
        if parameters is not None:
            self._suspend = True
            try:
                if new_rml:
                    self._mechanics_defaults = {k:parameters.get(k, DEFAULT_PARAMETERS[k])
                                                for k in _MECHANICAL_KEYS}
                    self._set_mechanics(self._read_mechanics())
                for key,value in parameters.items():
                    if key in RML_GEOMETRY_KEYS:
                        self.variables[key].set(self._display_value(key,value))
            finally:
                self._suspend = False
        self._sync_geometry_fields()
        self._schedule_touchdiff()
        self._schedule_sideview()
        if self.embedded:
            if self.result:
                self._update_design_caption()
            elif parameters:
                self.design_plot_caption.set(f"PGM · {parameters['groove_density_l_mm']:g} lines/mm · "
                                             f"Order {parameters['diffraction_order']:+d}")

    def _update_design_caption(self):
        values = self.result['parameters']
        prefix = 'PGM' if self._matching_design_result() is not None else 'Previous result · different optics'
        self.design_plot_caption.set(
            f"{prefix} · {values['groove_density_l_mm']:g} lines/mm · Order {values['diffraction_order']:+d}")

    @staticmethod
    def _result_beam_text(result):
        profile = result['summary'].get('incident_profile')
        if profile and profile.get('bands'):
            edges = profile['edges_eV']
            return (f"Dipole · {edges[0]:g}–{edges[-1]:g} eV · {len(profile['bands'])} bands · "
                    f"min. {min(row['effective_rays'] for row in profile['bands']):,.0f} effective rays/band")
        if profile:
            return f"RML profile · {profile['energy_eV']:g} eV · c = {profile['c']:g}"
        return f"Uniform beam · {result['parameters']['beam_height_mm']:g} mm"

    def _dipole_rml(self):
        if not self.embedded:
            return False
        document = self.workbench._scan_rml_document() or {}
        return document.get('source',{}).get('type','').strip().lower() == 'dipole'

    def _sync_beam_notice(self, show_profile):
        height = self.variables['beam_height_mm'].get().strip() or '—'
        if show_profile and self._dipole_rml():
            self.trace_profile_button.grid_remove()
            self.beam_notice.configure(text='Dipole · Run Design traces the scan range up to M2 or reuses '
                'the saved broadband trace. Each energy uses its own vertical profile.',
                foreground=paint.BLUE, background=paint.SELECTED)
        elif show_profile:
            energy = self.variables['example_energy_eV'].get().strip() or '—'
            c = self.variables['example_c'].get().strip() or '—'
            text = (f'Run Design uses a saved profile. If none matches, it uses a uniform {height} mm beam.\n'
                    f'Trace RML profile runs the design with the profile at {energy} eV, c = {c}.')
            self.beam_notice.configure(text=text, foreground=paint.AMBER, background=paint.SELECTED)
            if not self.trace_profile_button.winfo_manager():
                self.trace_profile_button.grid(row=0, column=1, padx=(8,0), sticky='ns')
        else:
            self.trace_profile_button.grid_remove()
            self.beam_notice.configure(text=f'Run Design uses a uniform {height} mm beam.',
                                       foreground=paint.GREEN, background=paint.SUCCESS)

    def _sync_states(self):
        active = parameter_activity({key: var.get() for key,var in self.variables.items()})
        busy = self._controls_busy()
        if self.embedded:
            self._sync_incident_aperture_widgets()
            show_profile = self.beam_profile_source.get() == 'RML profile'
            self._sync_beam_notice(show_profile)
            profile_button = self.setup_page_buttons['Profile'][1]
            broadband = show_profile and self._dipole_rml()
            height_row = self.rows['beam_height_mm']
            if broadband:
                height_row.pack_forget()
            elif not height_row.winfo_manager():
                children = self.beam_input.pack_slaves()
                height_row.pack(fill='x', pady=3, **({'before':children[0]} if children else {}))
            if show_profile and not broadband and not profile_button.winfo_manager():
                profile_button.pack(fill='x', pady=(0,3))
            elif not show_profile or broadband:
                profile_button.pack_forget()
                if self.param_view.get() == 'Profile':
                    self._toggle_design_setup('Profile')
            controls_state = 'disabled' if busy else 'readonly'
            if self.design_grid_detail.get() != 'Precise':
                shared_detail = self.workbench.scan_grid_detail.get()
                if self.design_grid_detail.get() != shared_detail:
                    self.design_grid_detail.set(shared_detail)
            for entry in self.grid_entries.values():
                entry.configure(state='disabled' if busy else 'normal')
            self.grid_detail_editor.configure(state=controls_state)
            self.mechanics_reset.configure(state='normal' if self._rml_ready and not busy else 'disabled')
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
                    self.cancel_button.grid(row=0, column=3, padx=(8,0), sticky='ns')
            else:
                self.cancel_button.grid_remove()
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
        if self._mechanics_key and key in _MECHANICAL_KEYS:
            if self._mechanics_job is not None:
                self.root.after_cancel(self._mechanics_job)
            self.mechanics_status.set('Editing mechanical settings…')
            self._mechanics_job = self.root.after(500, self._flush_mechanics)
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
        self._preview_defaults(raw)
        if self.embedded:
            order = _parse_parameter('diffraction_order',raw['diffraction_order'])
            raw['rcwa_harmonics'] = max(DEFAULT_PARAMETERS['rcwa_harmonics'],abs(order)+1)
        return validate_configuration(raw)[0]

    def apply_parameters(self,values):
        parameters,notes=validate_configuration(values)
        self._flush_mechanics()
        if self.embedded:
            self.mechanics_status.set('Result settings shown. Saved mechanics unchanged until edited.')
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
        if parameters is not None and self.result is not None:
            if not (np.array_equal(energies, self.result['energies']) and
                    np.array_equal(cs, self.result['c_values'])):
                caption += '\nDisplayed grid differs. Run Design to update.'
        self.grid_readout.configure(foreground=paint.RED if parameters is None else paint.MUTED)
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

    def _open_design_view(self, target):
        if (target is self.cross_section and self.result is not None
                and self.output_tabs.select() == str(self.single_frame)
                and (self.result['summary'].get('design_grid') or {}).get('refined_from')):
            self.cross_section.follow_refined_map(self.panel_names.index(self.selected_panel.get()))
        self.output_tabs.select(target)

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
            DESIGN_REFINEMENT,
            checked_refinement_patches,
            extend_refinement_patches,
            patch_grid,
            refine_design_grid,
            refinement_priorities,
            window_refinement_patch,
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
        fresh = self.embedded and 'monodesign' in self.workbench._fresh_results and not refine
        try:
            context = self.workbench._mono_design_inputs() if self.embedded else None
            if context is not None:
                self.sync_rml(context['parameters'],context['caption'],context['models']['unavailable'].values(),
                              context['rml']['rml_sha256'], context['mechanics_key'])
                self._flush_mechanics()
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
                    if not precise and not fresh:
                        seed,energy_map,seed_bragg_resolved = self._workbench_optics_seed(grid_detail)
                    if self.beam_profile_source.get()=='RML profile':
                        profile_request = self.beam_profile_request()
                        if previous is not None and not fresh:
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
            if fresh and profile_request is not None:
                profile_request['config'] = dict(profile_request['config'], output_dir=str(run_dir/'cache'))
            _write_json(run_dir/"request.json",dict(schema="sx700-gui-request",version=APP_VERSION,
                        parameters=values,optics_source=source,energy_map=energy_map,incident_profile=profile_request,
                        rml=context['rml'] if context is not None else None,workbench_config=config,scan_grid=scan_grid,
                        refinement=refinement,grid_detail=grid_detail,incident_from=incident_from,
                        seed_bragg_resolved=seed_bragg_resolved,rebuild_refinement=rebuild_refinement,
                        trace_incident=trace_incident, fresh_incident=fresh))
        except Exception as exc:
            self.show_error("Cannot start calculation",exc)
            return
        self._launch_calculation(run_dir, fresh_cache=fresh)

    def _launch_calculation(self, run_dir, *, fresh_cache=False):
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
        env=worker_environment()
        env.update({"MPLBACKEND":"Agg","PYTHONIOENCODING":"utf-8","PYTHONUNBUFFERED":"1"})
        env['BEAMLINE_MONODESIGN_CACHE'] = str((run_dir if fresh_cache else run_dir.parent)/'cache')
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
                                          cwd=str(run_dir),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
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
            if fresh_cache:
                self.workbench._fresh_run_started('monodesign')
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
        if self.embedded:
            self._update_workbench_grid()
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
            self._update_design_caption()
            has_profile = bool(summary.get('incident_profile'))
            self.design_result_label.configure(
                foreground=paint.GREEN if has_profile else paint.AMBER,
                background=paint.SUCCESS if has_profile else paint.SELECTED)
            self.design_result_caption.set(
                f"Beam used · {self._result_beam_text(result)}   |   "
                f"{grid['level'] if grid else source} · {len(result['energies'])} × {len(result['c_values'])} grid")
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
            mesh = image.pcolormesh(x,y,np.asarray(spatial['photon_fraction'])/area,cmap=map_cmap(),
                                   shading='flat',norm=PowerNorm(.5))
            image.set(xlabel='Horizontal [mm]',ylabel='Vertical [mm]',title='Transverse profile')
            image.xaxis.set_major_locator(MaxNLocator(nbins=5,prune='both'))
            figure.colorbar(mesh,ax=image,label='Fraction / mm²')
        else:
            axis = figure.add_subplot()
        if profile:
            edges = np.asarray(profile['y_mm'])
            if profile.get('bands'):
                rows = profile['bands']
                setting = self._result_beam_text(result).replace(' · min.', '\nmin.')
                image.set_title('Integrated over scan range')
                for row in (rows[0],rows[len(rows)//2],rows[-1]):
                    axis.stairs(np.diff(row['cdf'])/np.diff(edges),edges,
                                label=f"{row['energy_eV']:.5g} eV")
                axis.legend(loc='lower center', fontsize=8)
                axis.set_title('Vertical profiles by energy')
            else:
                axis.stairs(np.diff(profile['cdf'])/np.diff(edges),edges,color=paint.BLUE)
                setting = f"{profile['energy_eV']:g} eV · c={profile['c']:g}"
                axis.set_title(f"Vertical profile · RMS {profile['rms_y_mm']:.3g} mm")
            opening = profile.get('aperture')
            if opening:
                setting += f" · AU1 {opening['width_mm']:g} × {opening['height_mm']:g} mm"
            figure.suptitle(f"Before {profile['premirror']} · {setting}",fontsize=10)
        elif result:
            height = float(result['parameters']['beam_height_mm'])
            if height>0.:
                axis.stairs([1./height],[-height/2.,height/2.],color=paint.BLUE)
                axis.set_title(f'Uniform beam · height {height:g} mm')
            else:
                axis.axvline(0.,color=paint.BLUE)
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
        size = 9 if width < 460 or height < 180 else 10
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

    def open_result(self, folder=None):
        if folder is None:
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
            figure.savefig(path,dpi=200,bbox_inches=None if is_preview else "tight",facecolor=paint.PANEL)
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
                    if profile and profile.get('bands'):
                        with open(path,'w',encoding='utf-8') as stream:
                            stream.write('E low [eV]\tE high [eV]\tE mean [eV]\ty low [mm]\ty high [mm]\t'
                                         'photon fraction within band\tband flux [ph/s]\teffective rays\n')
                            for row,lo,hi in zip(profile['bands'],profile['edges_eV'],profile['edges_eV'][1:]):
                                data = np.broadcast_arrays(lo,hi,row['energy_eV'],bounds[:-1],bounds[1:],
                                    np.diff(row['cdf']),row['flux_ph_s'],row['effective_rays'])
                                np.savetxt(stream,np.column_stack(data),delimiter='\t')
                    else:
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
        self._flush_mechanics()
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



def launch_gui(args):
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
