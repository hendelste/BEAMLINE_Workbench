"""Workbench styling for native Tk controls and Matplotlib navigation."""

from beamline_core import theme as paint
import tkinter as tk
from tkinter import font as tkfont, ttk

from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
from PIL import Image, ImageDraw, ImageTk


def configure_workbench_fonts(root, family):
    """Keep Tk's native editor and menu fonts in step with the ttk controls."""
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont'):
        tkfont.nametofont(name, root=root).configure(family=family, size=10)
    tkfont.nametofont('TkHeadingFont', root=root).configure(family=family, size=10, weight='bold')
    tkfont.nametofont('TkFixedFont', root=root).configure(size=10)
    root.option_add('*TCombobox*Listbox.font', 'TkTextFont')


def open_file_icon(widget):
    """Folder symbol for the labelled Open RML action."""
    size = int(widget.winfo_fpixels('13p'))
    image = Image.new('RGBA', (72, 72))
    draw = ImageDraw.Draw(image)
    draw.line([(7, 54), (7, 22), (25, 22), (32, 29), (62, 29), (62, 54), (7, 54)],
              fill=paint.ON_AMBER, width=5, joint='curve')
    return ImageTk.PhotoImage(image.resize((size, size), Image.Resampling.LANCZOS), master=widget)


def use_workbench_theme(style, root):
    """Keep Tk's dropdown and scrollbar bindings with lighter visual elements."""
    theme = 'WorkbenchLight' if paint.is_light else 'Workbench'
    if theme in style.theme_names():
        style.theme_use(theme)
        return
    style.theme_create(theme, parent='clam')
    style.theme_use(theme)
    images = vars(root).setdefault('workbench_control_images', [])
    scale = root.winfo_fpixels('1i') / 144

    def picture(size, *, fill=None, radius=0, arrow=None, ink=paint.INK):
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

    def chevron(name, direction, size, *, ink=paint.INK):
        normal = picture(size, arrow=direction, ink=ink)
        active = picture(size, arrow=direction, ink=paint.AMBER)
        disabled = picture(size, arrow=direction, ink=paint.DISABLED)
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
        normal = picture(size, fill=paint.DISABLED, radius=5)
        active = picture(size, fill=paint.AMBER, radius=5)
        border = max(1, round(5 * scale))
        thumb_border = (0, border, 0, border) if vertical else (border, 0, border, 0)
        style.element_create(prefix+'thumb', 'image', normal, ('pressed', active), ('active', active),
                             border=thumb_border, sticky='nswe')
        for arrow in arrows:
            chevron(prefix+arrow+'arrow', arrow, (13, 11) if vertical else (11, 13), ink=paint.DISABLED)
        style.configure(direction+'.TScrollbar', troughcolor=paint.BASE, borderwidth=0,
                        relief='flat', troughrelief='flat', bordercolor=paint.BASE)


class WorkbenchPlotToolbar(NavigationToolbar2Tk):
    """Retain Matplotlib's tools while styling their controls as one group."""

    def __init__(self, canvas, window, *, design_controls=False, palette=True):
        super().__init__(canvas, window, pack_toolbar=False)
        self.configure(background=paint.FIELD, borderwidth=0, highlightthickness=1,
                       highlightbackground=paint.GRID)
        for child in self.winfo_children():
            if isinstance(child, tk.Label):
                child.configure(background=paint.FIELD, foreground=paint.INK)
        if design_controls:
            self._add_view_shortcuts()
        if palette:
            from .plot_theme import map_control
            self.palette = map_control(self)
            self._palette_connection = canvas.mpl_connect('draw_event', self._show_palette)
            self.bind('<Destroy>', lambda _: canvas.mpl_disconnect(self._palette_connection), add='+')

    def _show_palette(self, event):
        from .plot_theme import has_maps
        if has_maps(event.canvas.figure):
            if not self.palette.winfo_manager():
                self.palette.pack(side='left', padx=5)
        elif self.palette.winfo_manager():
            self.palette.pack_forget()

    def _skin(self, button):
        button.configure(background=paint.FIELD, activebackground=paint.SELECTED, foreground=paint.INK,
                         activeforeground=paint.INK, disabledforeground=paint.DISABLED,
                         overrelief='flat', highlightcolor=paint.AMBER, padx='3p', pady='2p')
        if isinstance(button, tk.Checkbutton):
            button.configure(selectcolor=paint.SELECTED)

    def _Button(self, text, image_file, toggle, command):
        button = super()._Button(text, image_file, toggle, command)
        self._skin(button)
        self._set_image_for_button(button)
        if text in ('Home', 'Pan'):
            button.configure(text='Fit' if text == 'Home' else text, compound='left', width=0)
        return button

    def _rescale(self):
        super()._rescale()
        for name in ('Home', 'Pan'):
            self._buttons[name].configure(width=0)

    def _Spacer(self):
        separator = tk.Frame(self, height='16p', width=1, background=paint.GRID)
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


def refresh_widgets(root, draw_icon):
    """Repaint explicit Tk colours, keeping open dialogs, edits and selections."""
    lookup = paint.replacements()
    options = {'background', 'foreground', 'activebackground', 'activeforeground',
               'disabledbackground', 'disabledforeground', 'selectbackground',
               'selectforeground', 'selectcolor', 'highlightbackground', 'highlightcolor',
               'insertbackground', 'readonlybackground', 'troughcolor'}

    def update(widget):
        changes = {}
        for key in options.intersection(widget.keys()):
            color = str(widget.cget(key)).lower()
            if color in lookup:
                changes[key] = lookup[color]
        if changes:
            widget.configure(**changes)
        if hasattr(widget, '_parameter_icon_kind'):
            draw_icon(widget, widget._parameter_icon_kind)
        if isinstance(widget, ttk.Combobox):
            # A previously posted list is a Tcl widget outside Tkinter's tree.
            popup = f'{widget}.popdown.f.l'
            if widget.tk.call('winfo', 'exists', popup):
                widget.tk.call(popup, 'configure', '-background', paint.FIELD, '-foreground', paint.INK,
                               '-selectbackground', paint.AMBER, '-selectforeground', paint.ON_AMBER)
        elif isinstance(widget, ttk.Treeview):
            for tag in widget.tk.splitlist(widget.tk.call(widget, 'tag', 'names')):
                colors = widget.tag_configure(tag)
                for key in ('background', 'foreground'):
                    value = str(colors.get(key)).lower()
                    if value in lookup:
                        widget.tag_configure(tag, **{key: lookup[value]})
        elif isinstance(widget, tk.Canvas):
            for item in widget.find_all():
                kind = widget.type(item)
                if kind in ('text', 'line', 'arc', 'rectangle', 'oval', 'polygon'):
                    for key in (('fill',) if kind in ('text', 'line') else ('fill', 'outline')):
                        value = widget.itemcget(item, key).lower()
                        if value in lookup:
                            widget.itemconfigure(item, **{key: lookup[value]})
        elif isinstance(widget.master, WorkbenchPlotToolbar) and getattr(widget, '_image_file', None):
            widget.master._set_image_for_button(widget)
            if widget.cget('compound') == 'left':
                widget.configure(width=0)
        for child in widget.winfo_children():
            update(child)

    update(root)
