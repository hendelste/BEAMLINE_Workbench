"""Atomic absorption-edge references and energy-plot guides."""

from beamline_core import theme as paint
from collections import defaultdict
from dataclasses import dataclass

from matplotlib.artist import Artist, allow_rasterization
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patheffects import Normal, Stroke
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from ._absorption_edge_data import EDGE_ENERGIES_EV


_ORBITALS = ('s', 'p₁/₂', 'p₃/₂', 'd₃/₂', 'd₅/₂', 'f₅/₂', 'f₇/₂')


@dataclass(frozen=True)
class AbsorptionEdge:
    element: str
    shell: str
    energy_ev: float
    materials: tuple[str, ...]

    @property
    def key(self):
        return self.element, self.shell

    @property
    def orbital(self):
        if self.shell == 'K':
            return '1s'
        principal = 'KLMNOP'.index(self.shell[0]) + 1
        return f'{principal}{_ORBITALS[int(self.shell[1:])-1]}'

    @property
    def label(self):
        return f'{self.element} {self.orbital}'


def material_edges(materials_by_element, lower, upper):
    """List each edge once, with all contributing materials."""
    edges = [AbsorptionEdge(symbol, shell, energy, tuple(sorted(materials)))
             for symbol, materials in materials_by_element.items()
             for shell, energy in EDGE_ENERGIES_EV.get(symbol, {}).items()
             if lower <= energy <= upper]
    return tuple(sorted(edges, key=lambda edge: (edge.energy_ev, edge.key)))


class _EdgeGuides(Artist):
    """Draw annotations in display coordinates so zoom and export reflow the labels."""

    def __init__(self, axis, edges):
        super().__init__()
        self.set_zorder(4.9)
        self.axis = axis
        self.energy_transform = axis.get_xaxis_transform()
        labels = defaultdict(list)
        for edge in edges:
            labels[edge.energy_ev].append(edge.label)
        self.labels = {energy: ' / '.join(names) for energy, names in labels.items()}
        self.guides = LineCollection([[(energy, 0), (energy, 1)] for energy in labels],
                                     transform=self.energy_transform, linewidths=.9,
                                     linestyles='dashed', colors=paint.PURPLE, alpha=.78)
        self.guides.set_clip_path(axis.patch)
        self.guides.set_figure(axis.figure)
        self.guides.set_path_effects([Stroke(linewidth=1.8, foreground=paint.BASE, alpha=.65), Normal()])
        self.font = FontProperties(size=7.5)
        self.text = Text(ha='left', va='top', fontproperties=self.font, color=paint.PURPLE,
                         transform=IdentityTransform(),
                         bbox=dict(boxstyle='round,pad=.15', fc=paint.PANEL, ec='none', alpha=.9))
        self.text.set_figure(axis.figure)

    @allow_rasterization
    def draw(self, renderer):
        self.guides.draw(renderer)
        point = renderer.points_to_pixels(1.)
        box = self.axis.bbox
        legend = self.axis.get_legend()
        legend_box = legend.get_window_extent(renderer) if legend and legend.get_visible() else None
        right_edges = [box.x0] * min(3, int(box.height / (20. * point)))
        visible = sorted((self.energy_transform.transform((energy, 0))[0], label)
                         for energy, label in self.labels.items())
        for x, label in visible:
            if not box.x0 <= x <= box.x1:
                continue
            width, _, _ = renderer.get_text_width_height_descent(label, self.font, ismath=False)
            left = min(x+2.*point, box.x1-width-2.*point)
            for row, used in enumerate(right_edges):
                if left >= used+2.*point:
                    top = box.y1-(3.+12.*row)*point
                    if (legend_box and left < legend_box.x1+2.*point and left+width > legend_box.x0-2.*point
                            and top > legend_box.y0-3.*point and top-10.*point < legend_box.y1):
                        top = legend_box.y0-(3.+12.*row)*point
                    if top < box.y0+12.*point:
                        continue
                    self.text.set_position((left, top))
                    self.text.set_text(label)
                    self.text.draw(renderer)
                    right_edges[row] = left+width+2.*point
                    break


def show_edge_guides(figure, edges):
    """Replace guides on photon-energy axes without touching data or limits."""
    for axis in figure.axes:
        gid = axis.get_gid() or ''
        if not (gid == 'bragg_c' or gid.startswith(('energy_', 'map_', 'dashboard_'))):
            continue
        for artist in list(axis.artists):
            if isinstance(artist, _EdgeGuides):
                artist.remove()
        if edges:
            axis.add_artist(_EdgeGuides(axis, edges))
