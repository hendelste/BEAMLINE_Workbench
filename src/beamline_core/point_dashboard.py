"""Working-point selection, comparison and convergence in a non-modal window."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from . import point_analysis as analysis
from .file_dialogs import ask_open_file, ask_save_file
from .results import load_result
from .working_point import WorkingPoint


def tree(parent, headings, widths, height):
    frame = ttk.Frame(parent)
    frame.pack(fill='both', expand=True, pady=4)
    cols = list(range(len(headings)))
    view = ttk.Treeview(frame, columns=cols, show='headings', selectmode='browse', height=height)
    for i, (name, width) in enumerate(zip(headings, widths)):
        view.heading(i, text=name)
        view.column(i, width=width, minwidth=width, anchor='e' if i else 'w')
    for orientation, side, fill in [('vertical','right','y'), ('horizontal','bottom','x')]:
        direction = 'x' if fill=='x' else 'y'
        bar = ttk.Scrollbar(frame, orient=orientation, command=getattr(view, direction+'view'))
        bar.pack(side=side, fill=fill)
        view.configure(**{direction+'scrollcommand':bar.set})
    view.pack(fill='both', expand=True)
    return view


class Dashboard:
    def __init__(self, app):
        self.app = app
        self.before_trace = None
        self.reference = None
        self.rows = []
        win = self.win = tk.Toplevel(app.root)
        win.title('Working-point dashboard')
        win.geometry(f'{min(1190,win.winfo_screenwidth()-40)}x{min(760,win.winfo_screenheight()-90)}')
        frame = ttk.Frame(win, padding=10)
        frame.pack(fill='both', expand=True)
        actions = ttk.Frame(frame)
        actions.pack(fill='x')
        for label, func in [('Current result', self.current), ('Open result…', self.open),
                            ('Pin A as B', self.pin), ('Clear B', self.clear),
                            ('Report…', self.report), ('CSV…', self.csv)]:
            ttk.Button(actions, text=label, command=func, style='Compact.TButton').pack(side='left', padx=2)
        self.header = ttk.Label(frame, wraplength=1040, justify='left')
        self.header.pack(fill='x', pady=4)
        bottom = ttk.Frame(frame)
        bottom.pack(side='bottom', fill='x')
        self.message = ttk.Label(bottom, wraplength=950, justify='left')
        self.message.pack(fill='x')
        ttk.Button(bottom, text='Apply A', command=self.apply).pack(side='left')
        ttk.Label(bottom, text='  Flux target [%]').pack(side='left')
        self.target = tk.StringVar(win, app.variables['adaptive_target_error_pct'].get())
        ttk.Entry(bottom, textvariable=self.target, width=7).pack(side='left')
        self.performance = tk.BooleanVar(win, app.point_sampling.get() == 'Adaptive + widths')
        ttk.Checkbutton(bottom, text='Check widths & E/ΔE', variable=self.performance).pack(side='left')
        ttk.Button(bottom, text='Trace A adaptively', command=self.trace,
                   style='Run.TButton').pack(side='left', padx=6)
        ttk.Label(bottom, text='Uses current inputs and limits from Tracer and sampling.',
                  wraplength=350).pack(side='left')
        panes = ttk.Panedwindow(frame, orient='horizontal')
        panes.pack(fill='both', expand=True)
        left, right = ttk.Frame(panes, padding=4), ttk.Frame(panes, padding=4)
        panes.add(left, weight=2)
        panes.add(right, weight=3)
        ttk.Label(left, text='Optimize over exact grid points').pack(anchor='w')
        line = ttk.Frame(left)
        line.pack(fill='x')
        self.goal = tk.StringVar(win, next(iter(analysis.GOALS)))
        ttk.Combobox(line, textvariable=self.goal, state='readonly', width=17,
                     values=list(analysis.GOALS)).pack(side='left')
        ttk.Button(line, text='Optimize', command=self.optimize).pack(side='left')
        ttk.Button(line, text='Reset', command=self.reset).pack(side='left')
        fields = ttk.Frame(left)
        fields.pack(fill='x')
        self.limits = {}
        for i, label in enumerate(analysis.FILTERS):
            var = self.limits[label] = tk.StringVar(win)
            ttk.Label(fields, text=label).grid(row=i//2,column=2*(i%2),sticky='w')
            ttk.Entry(fields, width=9, textvariable=var).grid(row=i//2,column=2*(i%2)+1,padx=4,pady=2)
        self.verified = tk.BooleanVar(win, False)
        ttk.Checkbutton(left, text='Require recorded target met', variable=self.verified,
                        command=self.optimize).pack(anchor='w')
        bar = ttk.Frame(left)
        bar.pack(fill='x')
        self.budget = tk.StringVar(win, str(app.variables['adaptive_max_rays'].get()))
        ttk.Button(bar, text='Refine best points', command=self.refine).pack(side='left')
        ttk.Label(bar, text='  Max rays/point ').pack(side='left')
        ttk.Entry(bar, textvariable=self.budget, width=9).pack(side='left')
        self.summary = ttk.Label(left, wraplength=385)
        self.summary.pack(fill='x')
        self.grid = tree(left, ('E [eV]', 'c', 'H', 'Flux [ph/s]', 'Err [%]'), (84,70,44,114,80), 8)
        self.grid.bind('<<TreeviewSelect>>', lambda _:self.refresh())
        ttk.Label(left, text='Select A. Pin it as B, then choose another point or open a second result.',
                  wraplength=390).pack(fill='x')
        tabs = ttk.Notebook(right)
        tabs.pack(fill='both', expand=True)
        comparison, stats = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(comparison, text='Point A / comparison')
        tabs.add(stats, text='Convergence of A')
        self.table = tree(comparison, analysis.COLUMNS, (175,106,106,100,83), 12)
        self.passes = tree(stats, analysis.PASSES, (48,85,110,80,80,80,77,91), 4)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from .plot_theme import Figure
        self.figure = Figure(figsize=(5,2.4), layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=stats)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.stats = ttk.Label(right, wraplength=570)
        self.stats.pack(fill='x')
        ttk.Label(right, text=analysis.NOTE, wraplength=570).pack(fill='x')
        self.current()

    def current(self):
        if self.app.result is not None:
            self.load(self.app.result)
        else:
            self.message.configure(text='Trace a point, run a scan or open a saved scan result.')

    def open(self):
        path = ask_open_file(parent=self.win, title='Open exact scan or point',
                             filetypes=[('Workbench result','*.npz')])
        if path:
            try:
                self.load(load_result(Path(path)))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.message.configure(text=f'Cannot open this result · {exc}')

    def load(self, bundle):
        rows = list(analysis.points(bundle))
        if not rows:
            self.message.configure(text='No directly traced points in that result. Previous selection retained.')
            return
        self.meta = bundle['metadata']
        self.rows = rows
        self.reset()

    def reset(self):
        for v in self.limits.values():
            v.set('')
        self.verified.set(False)
        self.show(list(range(len(self.rows))), 'All exact points')

    def bounds(self):
        return {k:float(v.get().strip().replace(',', '.')) for k,v in self.limits.items() if v.get().strip()}

    def optimize(self):
        try:
            limits = self.bounds()
            indices = analysis.rank(self.rows, self.goal.get(), limits)
        except ValueError as exc:
            self.message.configure(text=str(exc))
            return
        labels = [self.goal.get()] + [f'{k} {v:g}' for k, v in limits.items()]
        if self.verified.get():
            indices = [i for i in indices if self.rows[i].get('quality_target_met')]
            labels.append('Recorded target met')
        self.show(indices, ' · '.join(labels))

    def refine(self):
        from . import local_refinement
        import queue
        import threading

        if not self.rows or self.app.busy:
            self.message.configure(text='Open a completed scan and wait for active calculations.')
            return
        try:
            limits = self.bounds()
            goal = self.goal.get()
            target = float(self.target.get().strip().replace(',', '.'))
            budget = int(self.budget.get())
            verified = self.verified.get()
            candidates = local_refinement.neighborhood(
                self.rows, goal, limits, bragg=self.meta.get('scan_axis') == 'bragg_energy',
                verified=verified)
        except ValueError as exc:
            self.message.configure(text=str(exc))
            return
        meta, rows = self.meta, self.rows
        dialog = tk.Toplevel(self.win)
        dialog.title('Local refinement')
        dialog.transient(self.win)
        frame = ttk.Frame(dialog, padding=16)
        frame.pack(fill='both', expand=True)
        status = ttk.Label(frame, wraplength=430, justify='left',
                           text=f'{len(candidates)} direct traces · up to {budget:,} flux samples each + E/ΔE wings')
        status.pack(fill='x')
        token = threading.Event()
        events = queue.SimpleQueue()

        def cancel():
            if token.is_set():
                raise InterruptedError('Refinement stopped. Original scan retained.')

        def stop():
            token.set()
            status.configure(text='Stopping…')

        def work():
            try:
                result = local_refinement.refine(meta, rows, goal, limits, target, budget, cancel,
                        lambda i,n,e:events.put(('progress',f'Trace {i}/{n} · {e:g} eV')), verified=verified)
                cancel()
                events.put(('result',result))
            except Exception as exc:
                events.put(('error',str(exc)))

        def poll():
            while not events.empty():
                kind, value = events.get()
                if kind == 'progress':
                    status.configure(text=value)
                    continue
                stopped = token.is_set()
                dialog.destroy()
                if stopped or kind == 'error':
                    self.message.configure(text='Stopped. Original scan retained.' if stopped else value)
                else:
                    self.meta = value['metadata']
                    self.rows = list(analysis.points(value))
                    self.optimize()
                    if self.order:
                        self.message.configure(text='Local result · check sampling status before applying. Current result restores the main scan.')
                return
            dialog.after(100,poll)

        dialog.protocol('WM_DELETE_WINDOW',stop)
        dialog.bind('<Destroy>', lambda event:token.set() if event.widget is dialog else None)
        ttk.Button(frame,text='Stop',command=stop).pack(pady=8)
        dialog.grab_set()
        threading.Thread(target=work,daemon=True).start()
        dialog.after(100,poll)

    def show(self, indices, description):
        self.order = indices
        if self.rows and self.meta.get('local_refinement'):
            description = 'Local refinement · '+description
        self.description = description
        self.summary.configure(text=f'{len(indices)} of {len(self.rows)} · {description}')
        self.grid.delete(*self.grid.get_children())
        for i in indices:
            self.grid.insert('', 'end', iid=str(i), values=[
                analysis.fmt(self.rows[i].get(k))
                for k in ('energy_eV','cff','harmonic','beamline_flux','error_pct')])
        if indices:
            self.grid.selection_set(str(indices[0]))
            self.grid.see(str(indices[0]))
        self.message.configure(text='' if indices else 'No qualifying points. Check bounds and missing metrics.')
        self.refresh()

    def selected(self):
        ids = self.grid.selection()
        if ids:
            return self.meta, self.rows[int(ids[0])]
        return None

    def pin(self):
        if self.selected():
            self.reference = self.selected()
            self.refresh()

    def clear(self):
        self.reference = None
        self.refresh()

    def refresh(self):
        self.table.delete(*self.table.get_children())
        self.passes.delete(*self.passes.get_children())
        self.figure.clear()
        other, ref = self.reference or ({}, {})
        caption = 'A · '+analysis.identity(self.meta) if self.rows else ''
        if other:
            caption += '\nB · '+analysis.identity(other)+' · '+analysis.describe(ref)
            caption += '\n'+analysis.caution(self.meta,other)
        if self.rows and self.meta.get('partial'):
            caption += ' · Partial scan'
        self.header.configure(text=caption)
        if not self.selected():
            self.stats.configure(text='')
            self.canvas.draw_idle()
            return
        _, row = self.selected()
        for values in analysis.differences(row,ref):
            self.table.insert('', 'end', values=values)
        steps = list(analysis.history(row))
        for step in steps:
            self.passes.insert('', 'end', values=[analysis.fmt(x) for x in step])
        summary = analysis.describe(row)
        if len(steps) < 2:
            summary += ' · Insufficient passes for trend.'
        elif analysis.stability(row):
            summary += '\nBatch changes · '+analysis.stability(row)
        self.stats.configure(text=summary)
        ax = self.figure.subplots()
        error_points = [(n,error) for _,n,*_,error,_ in steps if analysis.finite(n) and analysis.finite(error)]
        if error_points:
            ax.plot(*zip(*error_points), marker='o')
            cfg = self.meta.get('config') or {}
            target = cfg.get('adaptive_target_error_pct')
            if cfg.get('adaptive_rays') and analysis.finite(target):
                ax.axhline(target, ls='--', color='tab:orange', label=f'Target {target:g}%')
                ax.legend(fontsize=8)
            ax.set(xlabel='Samples', ylabel='Flux error estimate [%]', ylim=(0,None))
            ax.grid(alpha=.22)
        else:
            ax.set_axis_off()
            ax.text(.5,.5,'No recorded flux errors',ha='center',transform=ax.transAxes)
        self.canvas.draw_idle()

    def apply(self):
        if not self.selected():
            return False
        meta, row = self.selected()
        doc = self.app._scan_rml_document()
        if not doc or not doc.get('rml_sha256') or doc['rml_sha256'] != meta['beamline'].get('rml_sha256'):
            self.message.configure(text='Load the matching RML revision before applying A.')
            return False
        try:
            self.app.apply_working_point(WorkingPoint(row['energy_eV'],row.get('cff'),row.get('harmonic')))
        except ValueError as exc:
            self.message.configure(text=str(exc))
            return False
        self.message.configure(text='Applied energy, harmonic and applicable c. Review local apertures and tuning.')
        return True

    def trace(self):
        try:
            target = float(self.target.get().strip().replace(',', '.'))
            if not 0 < target < 100:
                raise ValueError
        except ValueError:
            self.message.configure(text='Enter a flux error target between 0 and 100 %.')
            return
        if self.before_trace is not None or self.app.busy:
            self.message.configure(text='Wait for the current trace to finish.')
            return
        if self.app.scan_engine.get() == 'Compare':
            self.message.configure(text='Select one tracer in Tracer and sampling before adaptive tracing.')
            return
        if self.apply():
            self.before_trace = self.app.result
            self.app.variables['adaptive_target_error_pct'].set(str(target))
            self.app.point_sampling.set('Adaptive + widths' if self.performance.get() else 'Adaptive flux')
            self.app.start_calculation(point_action='point')
            if self.app.busy:
                self.message.configure(text='Tracing A…')
                self.win.after(250,self.completed)
            else:
                self.before_trace = None
                self.message.configure(text=self.app.status.get())

    def completed(self):
        if self.app.busy:
            self.win.after(250,self.completed)
            return
        if self.app.result is not None and self.app.result is not self.before_trace:
            self.current()
        self.before_trace = None
        self.message.configure(text=self.app.status.get())

    def report(self):
        self.save('html')

    def csv(self):
        self.save('csv')

    def save(self, ext):
        if not self.selected():
            return
        path = ask_save_file(parent=self.win, title='Export working point', defaultextension='.'+ext,
                             filetypes=[(ext.upper(), '*.'+ext)])
        if path:
            try:
                rank = self.order.index(int(self.grid.selection()[0]))+1
                analysis.export(path, self.selected(), self.reference,
                                f'{self.description} · selection {rank} of {len(self.order)} exact points shown')
                self.message.configure(text=f'Saved {path}')
            except OSError as exc:
                self.message.configure(text=str(exc))
