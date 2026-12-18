"""Read-only views for archived calculations."""
from beamline_core import theme as paint
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

from beamline_core.plot_theme import Figure, map_control
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from .file_dialogs import ask_open_file, ask_save_file
from . import saved_comparison as ab
from .photon_flow import stations, draw_sankey, draw_comparison


def _window(app, parent, title, width, height):
    from .workbench_gui import _size_reading_window, _dialog_px
    win = tk.Toplevel(parent)
    win.withdraw()
    win.title(title)
    win.transient(parent)
    _size_reading_window(win, parent, width, height)
    win.minsize(min(760, _dialog_px(win, 740)), min(470, _dialog_px(win, 440)))
    win.bind('<Escape>', lambda _: win.destroy())
    head = tk.Frame(win, background=paint.HEADER, padx=14, pady=7)
    head.pack(fill='x')
    tk.Label(head, text=title, font=(app.font, 11, 'bold'), fg=paint.AMBER, bg=paint.HEADER).pack(side='left')
    footer = ttk.Frame(win, padding=(10, 5), style='Card.TFrame')
    footer.pack(side='bottom', fill='x')
    ttk.Button(footer, text='Close', command=win.destroy, style='Compact.TButton').pack(side='left')
    body = ttk.Frame(win, padding=(12, 6), style='Card.TFrame')
    body.pack(fill='both', expand=True)
    return win, body, footer


def _present(win, parent):
    from .workbench_gui import _set_workbench_window_position, _workbench_tooltip_bounds
    win.update_idletasks()
    x = parent.winfo_rootx()+parent.winfo_width()//2
    y = parent.winfo_rooty()+parent.winfo_height()//2
    l, t, r, b = _workbench_tooltip_bounds(parent, (x, y))
    _set_workbench_window_position(win, max(l+4, min(x-win.winfo_width()//2, r-win.winfo_width()-12)),
                                    max(t+4, min(y-win.winfo_height()//2, b-win.winfo_height()-44)))
    existing = parent.grab_current()
    if existing is not None:
        def restore(event):
            if event.widget is win and existing.winfo_exists():
                existing.grab_set()
        win.bind('<Destroy>', restore, add='+')
    win.deiconify()
    win.grab_set()
    win.focus_set()


def _export(win, figure, name):
    path = ask_save_file(parent=win, title='Export plot', initialfile=name+'.png',
                         filetypes=[('PNG', '*.png'), ('SVG', '*.svg'), ('PDF', '*.pdf')],
                         defaultextension='.png')
    if not path:
        return
    try:
        if Path(path).suffix.lower() not in ('.png', '.svg', '.pdf'):
            raise ValueError('Choose a PNG, SVG or PDF file.')
        figure.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.18)
    except (OSError, ValueError) as exc:
        messagebox.showerror('Export plot', str(exc), parent=win)


def _pair_caption(run):
    s = run.settings()
    gap = s.get('Gap', 'gap unknown')
    if 'custom' in gap.lower():
        gap += ' '+s.get('Input · undulator_offset_ev','?')+' eV'
    return (f"{s.get('Beamline', run.path.stem)[:28]}   ·   {s.get('Energy [eV]', '?')} eV   ·   "
            f"H{s.get('Harmonic','?')}   ·   c {s.get('c','?')}   ·   "
            f"AU1 {s.get('AU1 width [mm]','?')} × {s.get('AU1 height [mm]','?')} mm   ·   "
            f"{s.get('Optics','?')}   ·   {gap}")


def _footprint_window(app, parent, runs, pairs, captions, index):
    from .footprint_comparison import common_stages, compare_maps, draw_maps

    win, body, footer = _window(app, parent, 'Sankey   /   Footprints   /   A vs B', 1320, 755)
    points = tuple(run.point for run in runs)
    bar = ttk.Frame(body, style='Card.TFrame')
    bar.pack(fill='x', pady=(0, 5))
    ttk.Label(bar, text='Station', style='Card.TLabel').pack(side='left')
    station = ttk.Combobox(bar, state='readonly', values=[p.a.name for p in pairs], width=24)
    station.pack(side='left', padx=6)
    station.current(index)
    ttk.Label(bar, text='Stage', style='Card.TLabel').pack(side='left')
    stage = ttk.Combobox(bar, state='readonly', width=12)
    stage.pack(side='left', padx=6)
    equal = tk.BooleanVar(win, value=False)
    log = tk.BooleanVar(win, value=False)
    detail = ttk.Label(body, style='Card.TLabel')
    detail.pack(side='bottom', fill='x', pady=(5, 0))
    detail.bind('<Configure>', lambda event: detail.configure(wraplength=max(100, event.width-6)))
    fig = Figure(figsize=(11, 5), dpi=win.winfo_fpixels('1i'))
    canvas = FigureCanvasTkAgg(fig, master=body)
    canvas.get_tk_widget().pack(fill='both', expand=True)
    save = ttk.Button(footer, text='Export figure…', command=lambda: _export(win, fig, 'footprints_AB'))
    save.pack(side='right')
    map_control(footer).pack(side='left', padx=4)
    hint = 'Scroll to zoom. Hover for values. B − A is positive where B has higher density.'
    current, axes = None, ()

    def help_text():
        if current.different_grids:
            return hint+'   ·   Different saved grids. Cell edges may be visible in B − A.'
        if current.openings[0] != current.openings[1]:
            return hint+'   ·   Opening A solid, B dashed.'
        return hint

    def reset():
        if current is not None:
            x, y = current.bounds(equal.get())
            axes[0].set_xlim(x)
            axes[0].set_ylim(y)
            canvas.draw_idle()

    def draw(_=None):
        nonlocal current, axes
        current, axes = None, ()
        save.configure(state='disabled')
        try:
            if not stage.get():
                raise ValueError('No common saved footprint at this station.')
            data = compare_maps(points, station.current(), stage.get().lower())
            axes = draw_maps(fig, data, station.get(), stage.get(), captions, equal=equal.get(), log=log.get())
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            fig.clear()
            fig.text(.5, .5, str(exc), ha='center', color=paint.AMBER, wrap=True)
            detail.configure(text='Select another station or a stage saved in both files.')
        else:
            current = data
            save.configure(state='normal')
            detail.configure(text=help_text())
        canvas.draw_idle()

    def select(_=None):
        i = station.current()
        stages = [s.capitalize() for s in common_stages(points, i)]
        default = 'Incoming' if pairs[i].plane == 'in' else 'Outgoing'
        stage.configure(values=stages)
        stage.set(default if default in stages else '')
        draw()

    def zoom(event):
        if current is None or event.inaxes not in axes:
            return
        scale = .8 if event.step > 0 else 1.25
        x, y = current.bounds(equal.get())
        for edges, bounds, center, setter in (
                (x, axes[0].get_xlim(), event.xdata, axes[0].set_xlim),
                (y, axes[0].get_ylim(), event.ydata, axes[0].set_ylim)):
            span = edges[-1]-edges[0]
            width = max(span/100, min(span, (bounds[1]-bounds[0])*scale))
            low = max(edges[0], min(edges[-1]-width, center+(bounds[0]-center)*scale))
            setter(low, low+width)
        canvas.draw_idle()

    def hover(event):
        if current is None:
            return
        if event.inaxes not in axes:
            detail.configure(text=help_text())
            return
        values = current.at(event.xdata, event.ydata)
        if values is None:
            detail.configure(text=help_text())
        else:
            a, b, delta = values
            detail.configure(text=f'X {event.xdata:.5g} mm    ·    {current.vertical} {event.ydata:.5g} mm'
                             f'      |      A {a:.4g}    ·    B {b:.4g}    ·    B − A {delta:+.4g} ph/s/mm²')

    ttk.Button(bar, text='Fit view', command=reset).pack(side='left', padx=4)
    ttk.Checkbutton(bar, text='Equal scales', variable=equal, command=draw).pack(side='left', padx=4)
    ttk.Checkbutton(bar, text='Log A / B', variable=log, command=draw).pack(side='left', padx=4)
    station.bind('<<ComboboxSelected>>', select)
    stage.bind('<<ComboboxSelected>>', draw)
    canvas.mpl_connect('scroll_event', zoom)
    canvas.mpl_connect('motion_notify_event', hover)
    select()
    _present(win, parent)


def show_pair(app, parent, a, b, station=None):
    try:
        pairs = ab.sankey_pairs(a, b)
        captions = (_pair_caption(a), _pair_caption(b))
    except (ValueError, KeyError, TypeError) as exc:
        messagebox.showinfo('Sankey comparison unavailable', str(exc), parent=parent)
        return
    if station is not None:
        _footprint_window(app, parent, (a, b), pairs, captions, station)
    else:
        _flow_window(app, parent, [p.a for p in pairs], captions, pairs=pairs, runs=(a, b))


def show_sankey(app, parent, rows, caption, result=None):
    try:
        flow = stations(rows)
    except ValueError as exc:
        messagebox.showinfo('Sankey unavailable', str(exc), parent=parent)
        return
    _flow_window(app, parent, flow, caption, result=result)


def _flow_window(app, parent, flow, caption, *, pairs=None, result=None, runs=None):
    title = 'Photon balance   /   Sankey'
    if pairs:
        title += '   /   A vs B'
    win, body, footer = _window(app, parent, title, 1310 if pairs else 1120, 790 if pairs else 736)

    def choose_b(station=None):
        path = ask_open_file(parent=win, title='Compare the displayed trace with B',
            initialdir=app.variables['output_dir'].get(), filetypes=[('Saved Workbench result','*.npz')])
        if path:
            try:
                b = ab.read_run(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                messagebox.showerror('Could not open B', str(exc), parent=win)
                return
            a = ab.Run(Path('Displayed result'), 'Scan', result['metadata'], result)
            show_pair(app, win, a, b, station)

    if result is not None:
        ttk.Button(footer, text='Compare with B…', style='Primary.TButton',
                   command=choose_b).pack(side='left', padx=8)
    bar = ttk.Frame(body, style='Card.TFrame')
    bar.pack(fill='x')
    ttk.Label(bar, text='Start at', style='Card.TLabel').pack(side='left')
    starts = [i for i, stage in enumerate(flow[:-1]) if stage.delivered > 0
              or (pairs and pairs[i].b.delivered > 0)]
    choice = ttk.Combobox(bar, state='readonly', values=[flow[i].name for i in starts], width=26)
    choice.pack(side='left', padx=7)
    choice.current(0)
    guidance = 'Select a later station to enlarge the remaining beam.'
    if pairs:
        guidance = 'No flux difference at the displayed precision.'
        for row in pairs:
            if row.flux_percent is None:
                if not row.b.delivered:
                    continue
                change = 'A = 0'
            elif abs(row.flux_percent) < .005:
                continue
            else:
                change = f'{row.flux_percent:+.2f}%'
            guidance = f'First visible flux change along the line   ·   {row.a.name}   ({change})'
            break
    ttk.Label(bar, text=guidance, style='Muted.TLabel').pack(side='left')
    if pairs or result is not None:
        action = 'Click a station for A/B footprints' if pairs else 'Click a station to choose B for footprints'
        ttk.Label(footer, text=action, style='Card.TLabel').pack(side='left', padx=10)
    hint = 'Hover over a station for its loss breakdown.'
    if pairs:
        hint = 'Hover to compare local transmission and loss rates. A change in illumination can affect local transmission.'
    detail = ttk.Label(body, text=hint, style='Card.TLabel')
    detail.pack(side='bottom', fill='x', pady=(3, 0))
    detail.bind('<Configure>', lambda event: detail.configure(wraplength=max(100, event.width-6)))
    view = tk.Canvas(body, background=paint.PANEL, highlightthickness=0, borderwidth=0)
    for axis, side in (('y', 'right'), ('x', 'bottom')):
        sb = ttk.Scrollbar(body, orient='vertical' if axis == 'y' else 'horizontal',
                           command=getattr(view, axis+'view'))
        sb.pack(side=side, fill=axis)
        view.configure(**{axis+'scrollcommand':sb.set})
    view.pack(fill='both', expand=True)
    dpi = win.winfo_fpixels('1i')
    fig = Figure(figsize=(10.6, 5.5), dpi=dpi)
    canvas = FigureCanvasTkAgg(fig, master=view)
    box = view.create_window(0, 0, window=canvas.get_tk_widget(), anchor='nw')
    def fit(_=None):
        n = len(flow)-starts[choice.current()]
        width, height = max(round(dpi*(12 if pairs else 10.15)), view.winfo_width()), max(
            round(dpi*(.39*(n+3.45) if pairs else .46*(n+2))), view.winfo_height())
        view.itemconfigure(box, width=width, height=height)
        view.configure(scrollregion=(0, 0, width, height))
    def station_at(event):
        if event.ydata is not None:
            start = starts[choice.current()]
            i = start + round(event.ydata-.19)
            if start <= i < len(flow):
                return i

    def clicked(event):
        if event.button != 1 or event.dblclick:
            return
        i = station_at(event)
        if i is not None:
            if pairs:
                _footprint_window(app, win, runs, pairs, caption, i)
            elif result is not None:
                choose_b(i)

    def hover(event):
        i = station_at(event)
        active = i is not None and (pairs or result is not None)
        canvas.get_tk_widget().configure(cursor='hand2' if active else '')
        if i is None:
            detail.configure(text=hint)
        elif pairs:
            pair = pairs[i]
            parts = []
            for key, station, local in [('A', pair.a, pair.local_a), ('B', pair.b, pair.local_b)]:
                loss = ', '.join(f'{name} {value:.3g}' for name, value in station.losses)
                t = '—' if local is None else f'{local:.3f}%'
                parts.append(f'{key}   T = {t}' + (f'   ·   {loss} ph/s' if loss else ''))
            detail.configure(text=f'{pair.a.name}   /   {pair.plane}      ' + '      |      '.join(parts))
        else:
            row = flow[i]
            parts = '    ·    '.join(f'{name}   {value:.4g} ph/s' for name,value in row.losses)
            detail.configure(text=f'{row.name}     {parts or "No recorded loss"}')
    def draw(_=None):
        fit()
        view.yview_moveto(0)
        detail.configure(text=hint)
        if pairs:
            draw_comparison(fig, pairs, caption, starts[choice.current()])
        else:
            draw_sankey(fig, flow, caption, starts[choice.current()])
        canvas.draw_idle()
    view.bind('<Configure>', fit)
    canvas.mpl_connect('motion_notify_event', hover)
    canvas.mpl_connect('button_press_event', clicked)
    canvas.mpl_connect('scroll_event', lambda e: view.yview_scroll(-int(e.step), 'units'))
    choice.bind('<<ComboboxSelected>>', draw)
    ttk.Button(footer, text='Export figure…', command=lambda: _export(win, fig, 'photon_AB' if pairs else 'photon_flow')).pack(side='right')
    draw()
    _present(win, parent)


TEAL, BLUE = paint.CYAN, paint.BLUE


def _fmt(value, spec='.6g'):
    return '—' if value is None else format(value, spec)


def _plot(fig, runs, mode, metric, spec, indices, rows, relative=False):
    import numpy as np
    fig.clear()
    ax = fig.add_axes([.09, .24, .89, .67])
    ax.set_facecolor(paint.PANEL)
    ax.tick_params(labelsize=9, colors=paint.MUTED)
    for side in ('right','top'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', color=paint.GRID, linewidth=.7)
    ax.set_axisbelow(True)
    curves = mode == 'Energy curves'
    if relative:
        y = [np.nan if row.relative is None else row.relative for row in rows]
        x = [float(row.label) for row in rows] if curves else np.arange(len(y))
        ax.axhline(0, color='#8799a6', lw=.9)
        if curves:
            ax.scatter(x, y, color=BLUE, s=22)
        else:
            ax.bar(x, y, color=[TEAL if v>=0 else BLUE for v in y], width=.68)
        if not np.isfinite(y).any():
            ax.text(.5,.65,'No pairs with a nonzero reference A', ha='center', transform=ax.transAxes)
    for i, (run, colour) in enumerate(zip(runs, (TEAL, BLUE)) if not relative else ()):
        label = 'AB'[i]
        if curves:
            x, y, h, exact = ab.slice_data(run, metric, indices[i])
            # Maintain gaps, with no line crossing a harmonic switch.
            for j, idx in enumerate(np.split(np.arange(len(x)), np.flatnonzero(h[1:] != h[:-1])+1)):
                ax.plot(x[idx], y[idx], color=colour, lw=1.8, ls='--' if i else '-',
                        label=label if j==0 else None)
            for mask, fill in ((exact, colour), (~exact, paint.BASE)):
                ax.scatter(x[mask], y[mask], s=12 if len(x)>40 else 24,
                           facecolors=fill, edgecolors=colour, marker='s' if i else 'o')
        else:
            y = [getattr(row, label.lower()) for row in rows]
            ax.bar(np.arange(len(y)) + (i-.5)*.39, [np.nan if v is None else v for v in y],
                   color=colour, width=.38, label=label)
    if not curves:
        step = max(1, (len(rows)+19)//20)
        ax.set_xticks(np.arange(len(rows))[::step], [r.label.split()[0] for r in rows[::step]])
    ax.set_xlabel('Photon energy [eV]' if curves else 'Station number', fontsize=9, labelpad=2)
    ax.set_ylabel('Change [%]' if relative else spec[1], fontsize=9)
    if not relative:
        ax.legend(loc='upper right', ncol=2, fontsize=9, framealpha=.85)
    ax.set_title(spec[0]+('   ·   B relative to A' if relative else ''), fontsize=10, color=paint.INK, weight='bold')


class SavedComparison:
    """Independent file slots. Neither file becomes the active scan."""
    def __init__(self, app, paths=()):
        self.app = app
        self.win, body, footer = _window(app, app.root, 'Compare saved results   /   A vs B', 1130, 770)
        self.runs = [None, None]
        self.names = []
        self.rows = []
        self.specs = {}
        self.view = ''
        bar = ttk.Frame(body, style='Card.TFrame')
        bar.pack(fill='x')
        for i, colour in enumerate((TEAL, BLUE)):
            bar.columnconfigure(i*2+1, weight=1, uniform='slots')
            ttk.Button(bar, text='Open '+'AB'[i]+'…', style='Action.TButton',
                       command=lambda j=i:self.pick(j)).grid(row=0, column=i*2, padx=(0,5))
            label = tk.Label(bar, fg=colour, bg=paint.FIELD, width=1, anchor='w', padx=6,
                             font=(app.font, 10, 'bold'), text='Choose a saved NPZ file')
            label.grid(row=0, column=i*2+1, sticky='nsew', padx=(0,6))
            self.names.append(label)
        self.swap = ttk.Button(bar, text='Swap A / B', command=self.reverse, style='Compact.TButton')
        self.swap.grid(row=0, column=4)
        self.status = tk.Label(body, anchor='w', justify='left', padx=7, pady=4, bg=paint.SUCCESS, fg=paint.GREEN)
        self.status.pack(fill='x', pady=(5,4))
        self.status.bind('<Configure>', lambda e: self.status.configure(wraplength=max(100,e.width-20)))
        self.options = tk.Frame(body, bg=paint.PANEL, height=1)
        self.controls = []
        self.options.bind('<Configure>', self.layout_controls)
        self.layout_mode = tk.StringVar(self.win, value='Auto')
        self.layout_choice = ttk.Combobox(footer, values=('Auto','Table','Plot','Plot + table'),
                                          textvariable=self.layout_mode, state='readonly', width=12)
        self.layout_choice.bind('<<ComboboxSelected>>', self.layout_content)
        self.options.pack(fill='x', pady=(0,4))
        def selector(title, width, callback):
            group = ttk.Frame(self.options, style='Card.TFrame')
            ttk.Label(group, text=title, style='Card.TLabel').pack(side='left', padx=(0,4))
            box = ttk.Combobox(group, state='readonly', width=width)
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>', callback)
            return box
        self.mode = selector('View', 16, self.change)
        self.metric = selector('Metric', 22, self.draw)
        self.cboxes = [selector('c '+side, 7, self.draw) for side in 'AB']
        self.relative = tk.BooleanVar(self.win, value=False)
        self.delta_button = ttk.Checkbutton(self.options, text='Δ %', variable=self.relative, command=self.draw)
        self.paired = tk.BooleanVar(self.win, value=False)
        self.filter_button = ttk.Checkbutton(self.options, text='Pairs only', variable=self.paired, command=self.draw)
        self.fig = Figure(figsize=(8, 2), dpi=self.win.winfo_fpixels('1i'))
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        self.plot = self.canvas.get_tk_widget()
        self.grid = ttk.Frame(body, style='Card.TFrame')
        self.grid.pack(fill='both', expand=True)
        self.has_plot = False
        body.bind('<Configure>', self.layout_content)
        self.tree = ttk.Treeview(self.grid, show='headings', selectmode='browse', height=4)
        self.grid.columnconfigure(0, weight=1)
        self.grid.rowconfigure(0, weight=1)
        self.tree.grid(row=0, column=0, sticky='nsew')
        self.tree.bind('<Configure>', self.resize_columns)
        self.tree.bind('<<ThemeChanged>>', self.resize_columns)
        for axis, pos in [('x',(1,0)), ('y',(0,1))]:
            sb = ttk.Scrollbar(self.grid, orient='horizontal' if axis=='x' else 'vertical',
                               command=getattr(self.tree, axis+'view'))
            self.tree.configure(**{axis+'scrollcommand':sb.set})
            sb.grid(row=pos[0], column=pos[1], sticky='ew' if axis=='x' else 'ns')
        self.tree.tag_configure('alt', background=paint.FIELD)
        self.tree.tag_configure('warn', background=paint.SELECTED)
        self.note = ttk.Label(body, style='Muted.TLabel', justify='left')
        self.note.pack(side='bottom', fill='x', pady=(3,0), before=self.grid)
        self.note.bind('<Configure>', lambda e:self.note.configure(wraplength=max(100,e.width-10)))
        self.csv = ttk.Button(footer, text='Export CSV…', command=self.export)
        self.csv.pack(side='right')
        self.save = ttk.Button(footer, text='Export figure…', command=self.export_plot)
        self.save.pack(side='right', padx=6)
        self.sankey = ttk.Button(footer, text='Sankey A / B…', style='Primary.TButton',
                                 command=lambda: show_pair(self.app, self.win, *self.runs))
        self.reset()
        _present(self.win, app.root)
        for i, path in enumerate(paths):
            self.load(i, path)

    def layout_controls(self, _=None):
        from .workbench_gui import _flow_workbench_buttons
        _flow_workbench_buttons(self.options, self.controls)

    def layout_content(self, _=None):
        if not hasattr(self,'note'):
            return
        self.resize_columns()
        layout = self.layout_mode.get() if self.has_plot else 'Table'
        if layout == 'Auto':
            layout = 'Table' if self.win.winfo_height()<self.win.winfo_fpixels('5.8i') else 'Plot + table'
        if layout == 'Table':
            self.plot.pack_forget()
        if layout == 'Plot':
            self.grid.pack_forget()
        elif not self.grid.winfo_manager():
            self.grid.pack(fill='both', expand=True)
        if layout != 'Table' and not self.plot.winfo_manager():
            self.plot.pack(fill='both', expand=True, **({'before':self.grid} if self.grid.winfo_manager() else {}))

    def pick(self, index):
        path = ask_open_file(parent=self.win, title='Open result '+'AB'[index],
            initialdir=self.app.variables['output_dir'].get(), filetypes=[('Saved Workbench result','*.npz')])
        if path:
            self.load(index, path)

    def load(self, index, path):
        self.win.configure(cursor='watch')
        self.win.update_idletasks()
        try:
            self.runs[index] = ab.read_run(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.runs[index] = None
            self.reset()
            self.message('Could not open '+'AB'[index]+f'   ·   {exc}', True)
        else:
            self.reset()
        finally:
            self.win.configure(cursor='')

    def reverse(self):
        self.runs.reverse()
        self.reset(keep=True)

    def message(self, text, warn=False):
        self.status.configure(text=text, fg=paint.AMBER if warn else paint.GREEN,
                              bg=paint.SELECTED if warn else paint.SUCCESS)

    def clear(self):
        self.tree.delete(*self.tree.get_children())
        self.tree.xview_moveto(0)
        self.rows = []
        self.has_plot = False
        self.layout_choice.pack_forget()
        self.layout_content()
        self.note.configure(text='')
        self.csv.configure(state='disabled')
        self.save.configure(state='disabled')

    def reset(self, keep=False):
        from .workbench_gui import _WorkbenchTooltip
        self.clear()
        self.sankey.pack_forget()
        if not keep:
            self.relative.set(False)
            self.paired.set(False)
        for widget in self.options.winfo_children():
            widget.place_forget()
        self.controls = []
        self.layout_controls()
        for label, run in zip(self.names, self.runs):
            if run is None:
                if hasattr(label, '_workbench_tooltip'):
                    label._workbench_tooltip.text = ''
                label.configure(text='Choose a saved NPZ file')
                continue
            settings = run.settings()
            text = settings.get('Beamline', run.path.name)
            if 'Energy [eV]' in settings:
                text += '  ·  '+settings['Energy [eV]']+' eV'
            if run.single:
                text += '  ·  H'+settings.get('Harmonic','—')+'  ·  c '+settings.get('c','—')
            label.configure(text=text)
            if not hasattr(label, '_workbench_tooltip'):
                _WorkbenchTooltip(label, str(run.path))
            else:
                label._workbench_tooltip.text = str(run.path)
        self.swap.configure(state='normal' if all(self.runs) else 'disabled')
        if not all(self.runs):
            self.tree.configure(columns=())
            self.message('Choose two saved scans, two detailed sources, two Heatload files or two Cooling files. '
                         'The current beamline and its results stay open.')
            return
        a, b = self.runs
        try:
            self.specs = ab.metrics(a,b)
        except ValueError as exc:
            self.tree.configure(columns=())
            self.message(str(exc), True)
            return
        modes = []
        if a.kind == 'Source' or (a.single and b.single):
            modes.append('Summary')
        elif a.kind == 'Scan':
            modes.append('Energy curves')
        if a.kind in ('Cooling','Heatload') or (a.single and b.single and
                all(r.point.get('element_footprints') for r in self.runs)):
            modes.append('Along beamline')
            if a.kind == 'Scan':
                self.sankey.pack(side='left', padx=6)
        modes.append('Settings')
        old = self.mode.get()
        self.mode.configure(values=modes)
        self.mode.set(old if keep and old in modes else modes[0])

        if a.kind == 'Scan':
            old_c = [box.current() for box in self.cboxes][::-1]
            coords = [tuple(f'{v:.10g}' for v in run.grid['c_values']) for run in self.runs]
            shared = next((v for v in coords[0] if v in coords[1]), None)
            for box, values, previous in zip(self.cboxes,coords,old_c):
                box.configure(values=values)
                box.current(previous if keep and 0<=previous<len(values) else values.index(shared) if shared else 0)
        self.change(keep=keep)

    def change(self, _=None, keep=False):
        mode = self.mode.get()
        for widget in self.controls:
            widget.place_forget()
        self.controls = [self.mode.master]
        self.fields = ab.ELEMENT if mode=='Along beamline' and self.runs[0].kind=='Scan' else self.specs
        if mode in ('Along beamline','Energy curves'):
            if mode=='Along beamline':
                self.fields = {key:spec for key,spec in self.fields.items() if ab.elements(*self.runs,key,spec[1])}
            names = [spec[0] for spec in self.fields.values()]
            old = self.metric.get()
            self.metric.configure(values=names)
            self.metric.set(old if keep and old in names else names[0] if names else '')
            self.controls.append(self.metric.master)
        if mode=='Energy curves' and not all(r.meta.get('scan_axis')=='energy' for r in self.runs):
            for box in self.cboxes:
                self.controls.append(box.master)
        if mode in ('Along beamline','Energy curves'):
            self.controls.append(self.delta_button)
            if mode=='Energy curves':
                self.controls.append(self.filter_button)
        self.layout_controls()
        self.draw()

    def columns(self, headers):
        self.headers = headers
        self.tree.configure(columns=tuple(key for key, _ in headers))
        self.resize_columns(force=True)

    def resize_columns(self, _=None, force=False):
        from .workbench_gui import _dialog_px
        headers = getattr(self,'headers',None)
        if not headers or not self.tree.cget('columns'):
            return
        scale = _dialog_px(self.win, 100)
        if not force and getattr(self,'column_scale',None)==scale:
            return
        self.column_scale = scale
        for i,(key,w) in enumerate(headers):
            self.tree.heading(key, text=key)
            size = _dialog_px(self.win,w)
            self.tree.column(key, width=size, minwidth=int(size*.97), anchor='w' if i==0 or len(headers)==3 else 'e')

    def draw(self, _=None):
        self.clear()
        a,b = self.runs
        mode = self.mode.get()
        diffs = ab.differences(a,b)
        if mode=='Settings':
            self.columns([('Parameter',230),('A',360),('B',360)])
            sa,sb = a.settings(), b.settings()
            changed = [key for key,_,_ in diffs]
            import tkinter.font as tkfont
            font = tkfont.Font(self.win, font=ttk.Style(self.win).lookup('Treeview','font'))
            for column, run, info in (('A',a,sa), ('B',b,sb)):
                width = max(font.measure(v[:250]) for v in [str(run.path), *info.values()])+20
                self.tree.column(column, width=max(width,360), stretch=True)
            for i,k in enumerate(['File', *changed, *(k for k in sa if k not in changed)]):
                values = (k,str(a.path),str(b.path)) if k=='File' else (k,sa.get(k,'—'),sb.get(k,'—'))
                self.tree.insert('', 'end', values=values, tags=('warn' if k in changed else 'alt' if i%2 else '',))
            self.message(f'{len(diffs)} saved settings differ. Highlighted values appear first.')
            self.note.configure(text='Compare the saved settings and RML fingerprints. Local edits do not change these values.')
            self.view = mode
            self.csv.configure(state='normal')
            return
        if not self.fields:
            self.message('No element rates were stored in these files.', True)
            return
        curves = mode=='Energy curves'
        self.columns([('Energy [eV]' if curves else 'Quantity' if mode=='Summary' else 'Station',195),
                      ('Unit',130),('A',133),('B',133),('B − A',130),('Change [%]',108),
                      ('H A / B' if curves else 'Stage',136)])
        self.view = mode
        if mode=='Summary':
            rows = ab.summary(a,b,self.fields)
        else:
            metric = list(self.fields)[self.metric.current()]
            spec = self.fields[metric]
            indices = [box.current() for box in self.cboxes]
            self.view += '   ·   '+spec[0]
            if curves:
                if self.cboxes[0].master in self.controls:
                    self.view += f'   ·   c A {self.cboxes[0].get()} / B {self.cboxes[1].get()}'
                try:
                    rows = ab.curve(a,b,metric,spec[1],*indices)
                except ValueError as exc:
                    self.message(str(exc),True)
                    return
            else:
                rows = ab.elements(a,b,metric,spec[1])
            if rows:
                self.has_plot = True
                self.layout_choice.pack(side='left', padx=8)
                self.layout_content()
                self.delta_button.configure(state='disabled' if spec[1]=='°C' else 'normal')
                relative = self.relative.get() and spec[1]!='°C'
                if relative:
                    self.view += '   ·   Δ %'
                _plot(self.fig, self.runs, mode, metric, spec, indices, rows, relative)
                self.canvas.draw_idle()
                self.save.configure(state='normal')
        self.rows = [row for row in rows if row.delta is not None] if curves and self.paired.get() else rows
        for i,row in enumerate(self.rows):
            tags = ('alt',) if i%2 else ()
            if curves and row.delta is not None and row.note.split(' / ')[0] != row.note.split(' / ')[1]:
                tags = ('warn',)
            self.tree.insert('', 'end', tags=tags, values=(row.label,row.unit,_fmt(row.a),_fmt(row.b),
                             _fmt(row.delta,'+.5g'),_fmt(row.relative,'+.4g'),row.note))
        common = sum(row.delta is not None for row in rows)
        marked = [k for k,_,_ in diffs if not k.startswith('Input · ') and k!='Version']
        flagged = [key for key,r in zip('AB',self.runs) if r.meta.get('partial') or r.meta.get('preview')]
        if curves and self.cboxes[0].get()!=self.cboxes[1].get():
            marked.insert(0,'Different c values')
        if a.kind=='Scan' and any(r.meta.get('optics_mode')=='fast' for r in self.runs):
            marked.append('Fast optics')
        cue = '   ·   '.join(marked[:4]) if marked else 'Same main settings'
        if a.path == b.path:
            cue = 'Same file in both slots'
        if flagged:
            cue = 'Partial result '+' / '.join(flagged)+'   ·   '+cue
        sa,sb = a.settings(), b.settings()
        for k in ('AU1 height [mm]', 'AU1 width [mm]', 'Optics', 'Gap'):
            if k in marked:
                cue = cue.replace(k, f"{k}  {sa.get(k,'—')} → {sb.get(k,'—')}")
        self.message(f'{common} of {len(rows)} paired   ·   {cue}   ·   View Settings for details',
                     bool(marked or flagged or not common or a.path==b.path))
        note = 'Change = 100 × (B − A) / A. A dash means unavailable. '
        if curves:
            note += 'Only matching energies are paired. * = estimate. Highlight = different harmonic or sampling.'
        elif mode=='Along beamline':
            note += 'Match by station number, name, type and stage. Local widths use surface axes.'
        else:
            note += 'Values at the two saved working points. Differences of percentages are percentage points.'
        self.note.configure(text=note)
        self.csv.configure(state='normal')

    def export_plot(self):
        caption = self.view + '\n' + '     '.join(f'{s}   {r.path.parent.name} / {r.path.name}'
                                               for s,r in zip('AB', self.runs))
        title = self.fig.text(.5, 1.07, caption, ha='center', fontsize=9, parse_math=False)
        try:
            _export(self.win,self.fig,'comparison')
        finally:
            title.remove()
            self.canvas.draw_idle()

    def export(self):
        path = ask_save_file(parent=self.win, title='Export current comparison', initialfile='comparison.csv',
                             filetypes=[('CSV', '*.csv')], defaultextension='.csv')
        if path:
            try:
                ab.export_csv(path, *self.runs, self.view, self.rows)
            except (OSError,ValueError) as exc:
                messagebox.showerror('Comparison',str(exc),parent=self.win)
