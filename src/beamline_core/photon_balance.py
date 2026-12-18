"""Read the recorded photon streams of a single internal trace, without importing a tracer."""
from beamline_core import theme as paint
from dataclasses import dataclass, fields
import csv
import math


def _value(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except (ValueError, TypeError):
        return None


def _difference(before, after):
    if before is None or after is None:
        return None
    return 0. if math.isclose(before, after, rel_tol=1e-12) else before - after


def _percent(value, reference):
    return 100 * value / reference if reference and value is not None else None


@dataclass(frozen=True)
class BalanceRow:
    index: int
    element: str
    incoming_ph_s: float | None
    outgoing_ph_s: float | None
    blocked_ph_s: float | None
    absorbed_ph_s: float | None
    other_ph_s: float | None
    before_ph_s: float | None
    local_percent: float | None
    cumulative_percent: float | None
    fwhm_x_um: float | None
    fwhm_vertical_um: float | None
    vertical_axis: str
    stage: str
    stages: tuple
    endpoint: bool

    @property
    def loss(self):
        return _difference(self.incoming_ph_s, self.outgoing_ph_s)


def balance_engine(items):
    engines = set.intersection(*(set(item.get('metrics', {})) for item in items))
    return next(iter(engines)) if len(engines)==1 else None


def primary_stage(item, endpoint):
    if endpoint:
        return 'incoming'
    if item.get('stream', 'recorded') != 'recorded':
        return item['stream']
    # Legacy archives label one observation per element but have no stage selector.
    if item.get('observation') in ('Source emission', 'Through the opening'):
        return 'outgoing'
    if item.get('observation') in ('Incident on the optical surface', 'At the observation plane'):
        return 'incoming'
    return 'recorded'


def balance_rows(point):
    """Use one engine throughout and keep unknown values distinct from measured zeros."""
    saved = point.get('element_footprints') or {}
    if not saved or point.get('experiment_element') is None:
        return []
    stop = int(point['experiment_element'])
    items = {int(i): item for i, item in saved.items() if int(i) < stop}
    items[stop] = point
    engine = balance_engine(items.values())
    if not engine:
        return []
    source = _value(point['metrics'][engine].get('source_flux'))
    rows = []
    previous = None
    for i, item in sorted(items.items()):
        end = i == stop
        primary = 'incoming' if end else item.get('stream', 'recorded')
        stages = {} if end else dict(item.get('streams', {}))
        stages[primary] = item
        metrics = item['metrics'][engine]

        def flux(stage):
            data = stages.get(stage, {}).get('metrics', {}).get(engine, {})
            return _value(data.get('beamline_flux'))

        inc, out = flux('incoming'), flux('outgoing')
        if primary == 'recorded':
            observed = primary_stage(item, end)
            if observed == 'outgoing':
                out = flux(primary)
            elif observed == 'incoming':
                inc = flux(primary)
        absorbed, blocked = flux('absorbed'), flux('blocked')
        before = _difference(previous, inc) if rows and rows[-1].index == i-1 else None
        loss = _difference(inc, out)
        other = None
        if loss is not None and (absorbed is not None or blocked is not None):
            other = _difference(inc, out + (absorbed or 0.) + (blocked or 0.))
        # Image planes record arrival only. Do not invent an outgoing stream.
        plane = item.get('observation') == 'At the observation plane'
        delivered = inc if end or plane else out
        if i == 0 and not source:
            source = out
        rows.append(BalanceRow(i, item.get('target', str(i)), inc, out, blocked, absorbed,
                               other, before, _percent(out, inc), _percent(delivered, source),
                               _value(metrics.get('spot_hor_um')), _value(metrics.get('spot_ver_um')),
                               item.get('local_vertical', 'Y'), primary, tuple(stages), end))
        previous = delivered
    return rows


def export_balance(path, point, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        names = [f.name for f in fields(BalanceRow) if f.name != 'stages']
        writer.writerow(['energy_eV', 'harmonic', 'c', *names, 'loss_ph_s'])
        for row in rows:
            writer.writerow([point.get('energy'), point.get('harmonic'), point.get('cff'),
                             *(getattr(row, k) for k in names), row.loss])


def _fmt(value, spec='.3g'):
    return '—' if value is None else format(value, spec)


def show_balance(app, anchor):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from .workbench_gui import ask_save_file, _dialog_px
    result = app.result or {}
    meta = result.get('metadata', {})
    point = meta.get('experiment_point') or {}
    rows = balance_rows(point)
    win, body = app.context_dialog('Photon balance')
    def note(text, parent=body, bold=False):
        label = ttk.Label(parent, text=text, style='Card.TLabel', justify='left',
                          font=(app.font, 10, 'bold' if bold else 'normal'))
        label.pack(fill='x', pady=(5, 1))
        if rows:
            label.bind('<Configure>', lambda event: label.configure(wraplength=max(1, event.width-6)))
        else:
            label.configure(wraplength=_dialog_px(win, 460))
        return label

    if not rows:
        for engine, metrics in (point.get('metrics') or {}).items():
            source = _value(metrics.get('source_flux'))
            target = _value(metrics.get('beamline_flux'))
            if source and target is not None:
                note(f'{engine}   ·   {point.get("energy")} eV   ·   H{point.get("harmonic")}', bold=True)
                note(f'Launched   {source:.4g} ph/s     →     {point.get("target", "Target")}   '
                     f'{target:.4g} ph/s   ({target/source:.3%})')
        note('This result has no per-element photon streams.', bold=True)
        note('Open a saved Internal trace point with element footprints.\n'
             'For a new point, choose Internal and click Trace point.\n'
             'A curve, map or tracer comparison alone cannot resolve the losses.')
        def setup():
            win.destroy()
            app._navigation_energy('2d')
        def open_point():
            win.destroy()
            app.open_result()
        ttk.Button(win.footer, text='Go to scan setup', command=setup).pack(side='right')
        ttk.Button(win.footer, text='Open saved point…', command=open_point,
                   state='disabled' if app.busy else 'normal').pack(side='right', padx=4)
        app.context_show(win, anchor)
        return

    def export():
        path = ask_save_file(parent=win, title='Export photon balance', defaultextension='.csv',
                             filetypes=[('CSV', '*.csv')], initialfile='photon_balance.csv')
        if path:
            try:
                export_balance(path, point, rows)
            except OSError as exc:
                messagebox.showerror('Photon balance', str(exc), parent=win)

    ttk.Button(win.footer, text='Export CSV…', command=export).pack(side='right')
    start, end = rows[0], rows[-1]
    name = (meta.get('beamline') or {}).get('summary', {}).get('filename') or start.element
    cfg = meta.get('config') or {}
    mode = meta.get('optics_mode') or cfg.get('optics_mode')
    aperture = ''
    if all(_value(cfg.get(k)) is not None for k in ('front_width_mm', 'front_height_mm')):
        aperture = f"   ·   AU1 {float(cfg['front_width_mm']):g} × {float(cfg['front_height_mm']):g} mm"
    note(f"{name}   ·   {point.get('energy')} eV   ·   H{point.get('harmonic')}   ·   c = {point.get('cff')}"
         f"{aperture}   ·   Recorded trace point   ·   {mode or 'unspecified optics'}", bold=True)
    def sankey():
        from .result_views import show_sankey
        show_sankey(app, win, rows, f"{name}   ·   {point.get('energy')} eV   ·   H{point.get('harmonic')}"
                    f"   ·   c = {point.get('cff')}{aperture}   ·   {mode or ''}", result=result)
    ttk.Button(win.footer, text='Sankey diagram…', style='Primary.TButton',
               command=sankey).pack(side='right', padx=8)
    if any(row.stage == 'recorded' for row in rows):
        note('Legacy trace. The Sankey shows changes between recorded planes. Loss mechanisms are unavailable.')
    if mode == 'fast':
        note('Fast optics can omit absorption and other orders. Choose Accurate for a detailed loss breakdown.')
    band = tk.Frame(body, bg=paint.SUCCESS, padx=12, pady=8)
    band.pack(fill='x', pady=8)
    source = start.outgoing_ph_s if start.index == 0 else None
    for i, (title, value) in enumerate((
            ('Launched  [ph/s]', _fmt(source, '.4g')),
            ('At target  [ph/s]', _fmt(end.incoming_ph_s, '.4g')),
            ('Overall transmission', _fmt(end.cumulative_percent, '.4g') + ' %'))):
        band.columnconfigure(i, weight=1, uniform='balance')
        tk.Label(band, text=title, bg=paint.SUCCESS, fg=paint.INK, anchor='w').grid(row=0, column=i, sticky='ew')
        tk.Label(band, text=value, bg=paint.SUCCESS, fg=paint.INK, font=(app.font, 14, 'bold'),
                 anchor='w').grid(row=1, column=i, sticky='ew')

    note('Photon rates in ph/s    ·    Select a row for loss details or double-click to open its footprint.')
    frame = ttk.Frame(body)
    frame.pack(fill='x', pady=(4, 0))
    columns = [('Element', 180), ('Incoming', 102), ('Outgoing', 102), ('Loss', 98),
               ('Blocked', 96), ('Absorbed', 100), ('Other', 94), ('Before', 92),
               ('Local %', 80), ('Total %', 80)]
    tree = ttk.Treeview(frame, columns=[k for k, _ in columns], show='headings',
                        selectmode='browse', height=min(13, len(rows)))
    frame.columnconfigure(0, weight=1)
    tree.grid(row=0, column=0, sticky='ew')
    def set_scrollbar(scroll, first, last):
        scroll.set(first, last)
        if float(first) <= 0 and float(last) >= 1:
            scroll.grid_remove()
        else:
            scroll.grid()
    for axis, pos in [('x', (1, 0)), ('y', (0, 1))]:
        scroll = ttk.Scrollbar(frame, orient='horizontal' if axis == 'x' else 'vertical',
                               command=getattr(tree, axis+'view'))
        tree.configure(**{axis+'scrollcommand':lambda a, b, s=scroll: set_scrollbar(s, a, b)})
        scroll.grid(row=pos[0], column=pos[1], sticky='ew' if axis == 'x' else 'ns')
    for key, width in columns:
        w = _dialog_px(win, width)
        tree.column(key, width=w, minwidth=w, anchor='w' if key == 'Element' else 'e')
        tree.heading(key, text=key)
    tree.tag_configure('alt', background=paint.FIELD)
    for i, r in enumerate(rows):
        values = (r.incoming_ph_s, r.outgoing_ph_s, r.loss, r.blocked_ph_s, r.absorbed_ph_s,
                  r.other_ph_s, r.before_ph_s, r.local_percent, r.cumulative_percent)
        tree.insert('', 'end', iid=str(i), tags=('alt',) if i % 2 else (),
                    values=(f'{r.index+1}  {r.element}', *(_fmt(v) for v in values)))
    detail = note('', bold=True)
    bar = tk.Canvas(body, height=_dialog_px(win, 12), width=1, highlightthickness=0, bg=paint.FIELD)
    bar.pack(fill='x', pady=(4, 2))
    legend = note('')
    actions = ttk.Frame(body, style='Card.TFrame')
    actions.pack(fill='x', pady=5)
    ttk.Label(actions, text='Footprint', style='Card.TLabel').pack(side='left', padx=(0, 8))
    def selected():
        return rows[int(tree.selection()[0])] if tree.selection() else rows[0]

    def show(stage=None):
        row = selected()
        win.destroy()
        if (app.result or {}).get('metadata', {}).get('experiment_point') is not point:
            messagebox.showinfo('Photon balance', 'The displayed result changed. Reopen Photon balance.', parent=app.root)
            return
        app._navigation_energy('footprint', row, stage or row.stage)

    buttons = {}
    for key in ('incoming', 'outgoing', 'blocked', 'absorbed', 'recorded'):
        buttons[key] = ttk.Button(actions, text=key.capitalize(), command=lambda k=key: show(k))

    def refresh(_=None):
        row = selected()
        power = ''
        if row.absorbed_ph_s is not None and _value(point.get('energy')):
            mw = row.absorbed_ph_s * float(point['energy']) * 1.602176634e-16
            power = f'   ·   Absorbed ≈ {mw:.3g} mW at nominal E'
        detail.configure(text=f'{row.element}   ·   {row.stage.capitalize()} FWHM  X × {row.vertical_axis}'
                         f'   {_fmt(row.fwhm_x_um, ".6g")} × {_fmt(row.fwhm_vertical_um, ".6g")} µm{power}')
        bar.delete('all')
        parts = [('Outgoing', row.outgoing_ph_s, paint.CYAN), ('Blocked', row.blocked_ph_s, paint.AMBER),
                 ('Absorbed', row.absorbed_ph_s, paint.RED), ('Other', row.other_ph_s, paint.PURPLE)]
        text = []
        if row.incoming_ph_s and row.outgoing_ph_s is not None:
            x = 0
            for key, rate, colour in parts:
                if rate is None:
                    continue
                fraction = rate / row.incoming_ph_s
                width = max(0, fraction) * bar.winfo_width()
                bar.create_rectangle(x, 0, x+width, bar.winfo_height(), outline='', fill=colour)
                text.append(f'{key}  {fraction:.2%}')
                x += width
        legend.configure(text='     ·     '.join(text) or 'No local split recorded for this plane.')
        for key, button in buttons.items():
            button.pack_forget()
            if key in row.stages:
                button.pack(side='left', padx=3)
    tree.bind('<<TreeviewSelect>>', refresh)
    tree.bind('<Double-1>', lambda event: show() if tree.identify_row(event.y) else None)
    tree.bind('<Return>', lambda _: show())
    bar.bind('<Configure>', refresh)
    note('Loss = incoming − outgoing. Other is the remaining local loss, including unselected grating orders.\n'
         'Before = previous beam − incoming, including missed surfaces. Local % refers to incoming, Total % to source.\n'
         'A dash means unavailable. Widths are local. Absorbed power covers the traced energy band only.')
    first = max(range(len(rows)), key=lambda i: rows[i].loss or 0)
    tree.selection_set(str(first))
    tree.focus(str(first))
    tree.see(str(first))
    refresh()
    app.context_show(win, anchor)
    tree.focus_set()
