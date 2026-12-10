"""Refresh Tk widgets whose fonts were realized at a previous monitor DPI."""

import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .plot_layout import fit_figure_annotations


class WorkbenchFigureCanvasTkAgg(FigureCanvasTkAgg):
    def draw(self):
        fit_figure_annotations(self.figure,self.get_renderer())
        super().draw()


class TkMonitorScaling:
    def __init__(self, root):
        self.root = root
        self.named_fonts = {}

    def apply(self, dpi):
        root = self.root
        tcl = root.tk
        fonts = set(tcl.splitlist(tcl.call('font', 'names')))
        styles = {'.', 'Treeview.Heading', 'TNotebook.Tab', 'Results.TNotebook.Tab'}
        theme = ttk.Style(root)

        def named_font(description):
            key = str(description)
            if key in fonts:
                return key
            if key not in self.named_fonts:
                options = tcl.splitlist(tcl.call('font', 'actual', description))
                name = f'WorkbenchMonitorFont{len(self.named_fonts)}'
                tcl.call('font', 'create', name, *options)
                self.named_fonts[key] = name
                fonts.add(name)
            return self.named_fonts[key]

        pending = list(root.winfo_children())
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if isinstance(widget, ttk.Widget):
                style = str(widget.cget('style')) or widget.winfo_class()
                parts = style.split('.')
                styles.update('.'.join(parts[index:]) for index in range(len(parts)))
            if 'font' in widget.keys():
                font = widget.cget('font')
                if font and str(font) not in fonts:
                    widget.configure(font=named_font(font))
            if isinstance(widget, tk.Canvas):
                for item in widget.find_all():
                    if widget.type(item) == 'text':
                        font = widget.itemcget(item, 'font')
                        if font and str(font) not in fonts:
                            widget.itemconfigure(item, font=named_font(font))

        for style in styles:
            font = theme.configure(style, 'font')
            if font and str(font) not in fonts:
                theme.configure(style, font=named_font(font))

        tcl.call('tk', 'scaling', dpi / 72.0)
        # Tk 8.6 retains the pixel metrics of existing fonts after tk scaling.
        # Configure each named font to recalculate its metrics from the same point size.
        for name in fonts:
            size = tcl.call('font', 'configure', name, '-size')
            tcl.call('font', 'configure', name, '-size', size)
