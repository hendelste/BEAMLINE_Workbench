"""Single-mirror energy and incidence response, independent of downstream transport."""
import numpy as np

from .plot_theme import map_cmap
from . import theme as paint
from .rml import _layout_parameters, _layout_scalar


def repeated_mirrors(document):
    for component in (document or {}).get("components", ())[1:]:
        p = _layout_parameters(component)
        if (_layout_scalar(p, "surfaceCoating", 0.) in (2., 3.)
                and _layout_scalar(p, "numberLayer", 0.) >= 4
                and "grating" not in component["type"].lower()
                and _layout_scalar(p, "grazingIncAngle", 0.) > 0):
            yield dict(name=component["name"], parameters=p, contamination=component.get("contamination"))


def specular_fraction(energy, sine, sigma_nm):
    from .source_physics import _SR_HC
    return np.exp(-np.square(4.*np.pi*sine*energy*sigma_nm/(_SR_HC*1.e9)))


def mirror_response(element, energy):
    from .workbench_engine import _heat_layers, _heat_stack_amplitudes, _ml_surface_rms_nm
    substrate, layers = _heat_layers(element)
    rms = _ml_surface_rms_nm(element)
    angle = _layout_scalar(element["parameters"], "grazingIncAngle")
    energies = np.linspace(.85*energy, 1.15*energy, 181)
    angles = np.linspace(.9*angle, 1.1*angle, 41)
    grid, sine = np.meshgrid(energies, np.sin(np.deg2rad(angles)))
    cache = {}
    rs, rp = np.empty(grid.shape), np.empty(grid.shape)
    for i in range(0, len(angles), 6):
        sl = slice(i, i+6)
        s, p, _, _ = _heat_stack_amplitudes(grid[sl].ravel(), sine[sl].ravel(), substrate, layers, cache)
        fraction = 100.*specular_fraction(grid[sl], sine[sl], rms)
        rs[sl] = fraction*np.abs(s.reshape(fraction.shape))**2
        rp[sl] = fraction*np.abs(p.reshape(fraction.shape))**2
    return energies, angles, rs, rp, rms


def peak_width(energy, values):
    """Sampled maximum and bracketing half-height crossings of the same peak."""
    peak = int(np.nanargmax(values))
    half = values[peak] / 2.
    left = np.flatnonzero(values[:peak] <= half)
    right = np.flatnonzero(values[peak:] <= half)
    if half <= 0 or not left.size or not right.size:
        return peak, None
    i, j = left[-1], peak + right[0]
    start = np.interp(half, values[i:i+2], energy[i:i+2])
    stop = np.interp(half, values[j-1:j+1][::-1], energy[j-1:j+1][::-1])
    return peak, (start, stop)


def reference_panel(ax, bundle):
    """Replace the unavailable fixed-optics resolving power with the single ML response."""
    from .workbench_engine import _heat_layers, _heat_stack_amplitudes, _ml_surface_rms_nm
    element = next(repeated_mirrors(bundle['metadata'].get('beamline')), None)
    if element is None:
        return False
    angle = _layout_scalar(element["parameters"], "grazingIncAngle")
    scan = np.asarray(bundle['energies'])
    center = (scan.min() + scan.max()) / 2.
    energy = np.linspace(min(scan.min(), center*.85), max(scan.max(), center*1.15), 361)
    sine = np.full_like(energy, np.sin(np.deg2rad(angle)))
    try:
        substrate, layers = _heat_layers(element)
        s, p, _, _ = _heat_stack_amplitudes(energy, sine, substrate, layers, {})
        loss = specular_fraction(energy, sine, _ml_surface_rms_nm(element))
    except (KeyError, ValueError, TypeError):
        return False
    values = 50.*loss*(abs(s)**2+abs(p)**2)
    ax.plot(energy, values, color=paint.BLUE, label="Mean R")
    if scan.min() == scan.max():
        ax.axvline(center, color=paint.MUTED, ls="--", label=f"Scan {center:g} eV")
    else:
        ax.axvspan(scan.min(), scan.max(), color=paint.BLUE, alpha=.18,
                   label=f"Scan {scan.min():g}–{scan.max():g} eV")
    ax.legend(loc="best", fontsize=8)
    ax.set(title=f"{element['name']} · mirror only · {angle:g}°", xlabel="Photon energy [eV]",
           ylabel="Mean R [%]", ylim=(0, 100))
    ax.grid(alpha=.22)
    return True


def draw_response(figure, name, response):
    energies, angles, rs, rp, rms = response
    k = len(angles)//2
    figure.clear()
    figure.subplots_adjust(left=.085, right=.97, bottom=.21, top=.8, wspace=.34)
    image, line = figure.subplots(1, 2)
    mesh = image.pcolormesh(energies, angles, (rs+rp)/2, shading="nearest",
                            vmin=0, vmax=100, cmap=map_cmap())
    figure.colorbar(mesh, ax=image, label="Mean R [%]")
    image.axhline(angles[k], lw=1, ls="--", color="white")
    image.set(ylabel="Grazing angle [°]", title="Unpolarized · mirror only")
    for pol, values, style in (("s", rs, "-"), ("p", rp, "--")):
        line.plot(energies, values[k], style, label=f"{pol}   {values[k,len(energies)//2]:.2f}%")
    line.axvline(energies[len(energies)//2], lw=1, ls=":", color="gray")
    line.set(ylabel="Reflectivity [%]", ylim=(0, 100), title=f"RML incidence · {angles[k]:g}°")
    center = len(energies)//2
    image.scatter(energies[center], angles[k], marker='o', s=45, c="white", edgecolors="black")
    mean = .5*(rs[k]+rp[k])
    peak, bounds = peak_width(energies, mean)
    line.scatter(energies[center], mean[center], s=40, c="white", edgecolors="black", zorder=5)
    note = f"Mean R peak {energies[peak]:.1f} eV"
    if bounds:
        width = bounds[1]-bounds[0]
        line.hlines(.5*mean[peak], *bounds, colors=paint.MUTED, linestyles="--")
        note += f"  ·  FWHM {width:.1f} eV  ·  ΔE/E {width/energies[peak]:.2%}"
    else:
        note += "  ·  FWHM outside window"
    figure.text(.5, .025, note, ha='center', fontsize=10)
    line.legend(title="At reference", fontsize=9, title_fontsize=9)
    for ax in (line, image):
        ax.set_xlabel("Photon energy [eV]")
    figure.suptitle(f"{name} · {energies[len(energies)//2]:g} eV · outer surface RMS {rms:g} nm")
    return figure
