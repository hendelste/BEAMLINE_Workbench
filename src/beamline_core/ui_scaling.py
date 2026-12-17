"""Refresh Tk widgets whose fonts were realized at a previous monitor DPI."""

import sys
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .plot_layout import fit_figure_annotations


def fit_tk_canvas_to_widget(canvas, *, visible_only=True):
    """Keep the rendered figure and TkAgg image the size of the widget."""
    widget = canvas.get_tk_widget()
    if not widget.winfo_exists() or (visible_only and not widget.winfo_viewable()):
        return
    width,height = widget.winfo_width(),widget.winfo_height()
    if width <= 10 or height <= 10:
        return
    bbox = canvas.figure.bbox
    if abs(bbox.width-width)>1 or abs(bbox.height-height)>1:
        canvas.resize(SimpleNamespace(width=width,height=height))


class WorkbenchFigureCanvasTkAgg(FigureCanvasTkAgg):
    def draw(self):
        fit_figure_annotations(self.figure,self.get_renderer())
        super().draw()


class WindowsWindowIcons:
    """Set native icon sizes for a per-monitor DPI-aware Tk window."""

    def __init__(self, root, path):
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        self.path = str(path)
        self.handles = {}
        self.metrics = getattr(user32, 'GetSystemMetricsForDpi', None)
        self.windows_11 = sys.getwindowsversion().platform_version[2] >= 22000
        get_ancestor = user32.GetAncestor
        get_ancestor.argtypes = (wintypes.HWND, wintypes.UINT)
        get_ancestor.restype = wintypes.HWND
        self.window = get_ancestor(root.winfo_id(), 2)  # GA_ROOT, Tk's wrapper window.
        self.load = user32.LoadImageW
        self.load.argtypes = (
            wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        )
        self.load.restype = wintypes.HICON
        self.send = user32.SendMessageW
        self.send.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        self.send.restype = wintypes.LPARAM
        self.destroy = user32.DestroyIcon
        self.destroy.argtypes = (wintypes.HICON,)
        self.destroy.restype = wintypes.BOOL

    def apply(self, dpi):
        if self.metrics is None or not self.window:
            return
        # Windows 11 uses a 24 px taskbar icon at 96 DPI. Use that size for
        # the large window icon so the shell can display it at native size.
        for kind, width_metric, height_metric in ((0, 49, 50), (1, 11, 12)):
            if kind == 1 and self.windows_11:
                width = height = (24 * dpi + 48) // 96
            else:
                width = self.metrics(width_metric, dpi)
                height = self.metrics(height_metric, dpi)
            handle = self.load(None, self.path, 1, width, height, 0x0010)  # IMAGE_ICON, LR_LOADFROMFILE
            if handle:
                self.send(self.window, 0x0080, kind, handle)  # WM_SETICON
                previous = self.handles.get(kind)
                self.handles[kind] = handle
                if previous:
                    self.destroy(previous)

    def close(self):
        for handle in self.handles.values():
            self.destroy(handle)
        self.handles.clear()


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
