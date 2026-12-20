"""Single-mirror energy and incidence response, independent of downstream transport."""
import numpy as np

from .plot_theme import map_cmap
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


def draw_response(figure, name, response):
    energies, angles, rs, rp, rms = response
    k = len(angles)//2
    figure.clear()
    figure.subplots_adjust(left=.085, right=.97, bottom=.16, top=.8, wspace=.34)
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
    line.legend()
    for ax in (line, image):
        ax.set_xlabel("Photon energy [eV]")
    figure.suptitle(f"{name} · {energies[len(energies)//2]:g} eV · outer surface RMS {rms:g} nm")
    return figure
