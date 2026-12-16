"""Workbench styling for native Tk controls and Matplotlib navigation."""

import tkinter as tk
from tkinter import font as tkfont

from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from PIL import Image, ImageDraw, ImageTk


_SURFACE = '#f1f6f3'
_TRACK = '#edf3ef'
_EDGE = '#cadbd2'
_INK = '#294a3e'
_ACCENT = '#216747'
_SELECTED = '#dcefe5'


def configure_workbench_fonts(root, family):
    """Keep Tk's native editor and menu fonts in step with the ttk controls."""
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont'):
        tkfont.nametofont(name, root=root).configure(family=family, size=10)
    root.option_add('*TCombobox*Listbox.font', 'TkTextFont')


def open_file_icon(widget):
    """Folder symbol for the labelled Open RML action."""
    size = int(widget.winfo_fpixels('13p'))
    image = Image.new('RGBA', (72, 72))
    draw = ImageDraw.Draw(image)
    draw.line([(7, 54), (7, 22), (25, 22), (32, 29), (62, 29), (62, 54), (7, 54)],
              fill='#ffffff', width=5, joint='curve')
    return ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=widget)


def use_workbench_theme(style, root):
    """Keep Tk's dropdown and scrollbar bindings with lighter visual elements."""
    theme = 'Workbench'
    if theme in style.theme_names():
        style.theme_use(theme)
        return
    style.theme_create(theme, parent='clam')
    style.theme_use(theme)
    images = root.workbench_control_images = []
    scale = root.winfo_fpixels('1i') / 144

    def picture(size, *, fill=None, radius=0, arrow=None, ink=_INK):
        width, height = (max(1, round(length * scale)) for length in size)
        image = Image.new('RGBA', (width * 3, height * 3))
        draw = ImageDraw.Draw(image)
        if fill:
            draw.rounded_rectangle((0, 0, image.width - 1, image.height - 1),
                                   radius=round(radius * scale * 3), fill=fill)
        if arrow:
            middle_x, middle_y = image.width // 2, image.height // 2
            half = max(3, round(4 * scale * 3))
            rise = max(2, round(2 * scale * 3))
            points = [(-half, -rise), (0, rise), (half, -rise)]
            rotation = {'down': (1, 0), 'up': (-1, 0), 'left': (0, 1), 'right': (0, -1)}
            cosine, sine = rotation[arrow]
            draw.line([(middle_x+x*cosine-y*sine, middle_y+x*sine+y*cosine) for x,y in points],
                      fill=ink, width=max(2, round(1.5 * scale * 3)), joint='curve')
        photo = ImageTk.PhotoImage(image.resize((width, height), Image.Resampling.LANCZOS), master=root)
        images.append(photo)
        return photo

    def chevron(name, direction, size, *, ink=_INK):
        normal = picture(size, arrow=direction, ink=ink)
        active = picture(size, arrow=direction, ink=_ACCENT)
        disabled = picture(size, arrow=direction, ink='#82988e')
        style.element_create(name, 'image', normal, ('disabled', disabled), ('active', active))

    chevron('Combobox.downarrow', 'down', (28, 17))
    chevron('Menubutton.indicator', 'down', (18, 17))
    combo_layout = style.layout('TCombobox')
    for element, options in combo_layout:
        if element == 'Combobox.downarrow':
            options['sticky'] = ''
    style.layout('TCombobox', combo_layout)
    for direction, arrows in (('Vertical', ('up', 'down')), ('Horizontal', ('left', 'right'))):
        prefix = direction + '.Scrollbar.'
        vertical = direction == 'Vertical'
        size = (13, 17) if vertical else (17, 13)
        normal = picture(size, fill='#a1b9ad', radius=5)
        active = picture(size, fill='#628b78', radius=5)
        border = max(1, round(5 * scale))
        thumb_border = (0, border, 0, border) if vertical else (border, 0, border, 0)
        style.element_create(prefix+'thumb', 'image', normal, ('pressed', active), ('active', active),
                             border=thumb_border, sticky='nswe')
        for arrow in arrows:
            chevron(prefix+arrow+'arrow', arrow, (13, 11) if vertical else (11, 13), ink='#8aab9a')
        style.configure(direction+'.TScrollbar', troughcolor=_TRACK, borderwidth=0,
                        relief='flat', troughrelief='flat', bordercolor=_TRACK)


def style_workbench_dropdowns(style):
    colors = dict(fieldbackground=_SURFACE, background=_SURFACE, bordercolor=_EDGE,
                  lightcolor=_EDGE, darkcolor=_EDGE, relief='flat')
    style.configure('TCombobox', **colors)
    style.map('TCombobox', fieldbackground=[('disabled', '#ebf0ed'), ('readonly', _SURFACE)],
              foreground=[('disabled', '#52665e')],
              bordercolor=[('invalid', '#a54132'), ('focus', _ACCENT)])
    style.configure('TMenubutton', **colors)
    style.map('TMenubutton', background=[('disabled', '#ebf0ed'), ('active', _SELECTED)],
              foreground=[('disabled', '#73867e')], bordercolor=[('focus', _ACCENT)])


class WorkbenchPlotToolbar(NavigationToolbar2Tk):
    """Retain Matplotlib's tools while styling their controls as one group."""

    def __init__(self, canvas, window, *, design_controls=False):
        super().__init__(canvas, window, pack_toolbar=False)
        self.configure(background=_SURFACE, borderwidth=0, highlightthickness=1,
                       highlightbackground=_EDGE)
        for child in self.winfo_children():
            if isinstance(child, tk.Label):
                child.configure(background=_SURFACE, foreground=_INK)
        if design_controls:
            self._add_view_shortcuts()

    def _skin(self, button):
        button.configure(background=_SURFACE, activebackground=_SELECTED, foreground=_INK,
                         activeforeground=_INK, disabledforeground='#73867e',
                         overrelief='flat', highlightcolor=_ACCENT, padx='3p', pady='2p')
        if isinstance(button, tk.Checkbutton):
            button.configure(selectcolor=_SELECTED)

    def _Button(self, text, image_file, toggle, command):
        button = super()._Button(text, image_file, toggle, command)
        self._skin(button)
        if text in ('Home', 'Pan'):
            button.configure(text='Fit' if text == 'Home' else text, compound='left', width=0)
        return button

    def _rescale(self):
        super()._rescale()
        for name in ('Home', 'Pan'):
            self._buttons[name].configure(width=0)

    def _Spacer(self):
        separator = tk.Frame(self, height='16p', width=1, background=_EDGE)
        separator.pack(side='left', padx='3p', pady='2p')
        return separator

    def _add_view_shortcuts(self):
        for text, command in (('−', lambda: self.zoom_step(0.8)),
                              ('+', lambda: self.zoom_step(1.25)), ('Grid', self.toggle_grid)):
            self._Button(text, None, False, command)

    def zoom_step(self, factor):
        axes = [axis for axis in self.canvas.figure.axes if axis.get_navigate() and axis.can_zoom()]
        if not axes:
            return
        if self._nav_stack() is None:
            self.push_current()
        visited = []
        for axis in axes:
            center_x, center_y = axis.transAxes.transform((0.5, 0.5))
            axis._set_view_from_bbox((center_x, center_y, factor),
                                     twinx=any(axis.get_shared_x_axes().joined(axis, other) for other in visited),
                                     twiny=any(axis.get_shared_y_axes().joined(axis, other) for other in visited))
            visited.append(axis)
        self.push_current()
        self.canvas.draw_idle()

    def toggle_grid(self):
        axes = [axis for axis in self.canvas.figure.axes if axis.get_navigate() and axis.name == 'rectilinear']
        show = not any(line.get_visible() for axis in axes for line in axis.get_xgridlines()+axis.get_ygridlines())
        for axis in axes:
            axis.grid(show, which='major')
        self.canvas.draw_idle()
