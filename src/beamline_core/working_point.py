"""Plot provenance and opt-in transfer of a single operating point."""
from beamline_core import theme as paint
from dataclasses import dataclass
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from . import workbench_engine as core
from .source_physics import source_radiation_parameters, _sr_tune


def number(text, label, minimum=0):
    try:
        value = float(str(text).strip().replace(',', '.'))
        if math.isfinite(value) and value > minimum:
            return value
    except ValueError:
        pass
    raise ValueError(f'{label} must be a finite number greater than {minimum}.')


@dataclass(frozen=True)
class WorkingPoint:
    energy: float
    c: float | None
    harmonic: int | None

    @property
    def label(self):
        parts = [f'{self.energy:g} eV']
        if self.harmonic:
            parts.append(f'H{self.harmonic}')
        if self.c:
            parts.append(f'c {self.c:g}')
        return ' · '.join(parts)

    def transfer(self, settings, energy):
        # Limit the harmonic override to this point. Scans keep their candidate list.
        if self.harmonic and math.isclose(self.energy, energy, rel_tol=1e-11):
            return dict(settings, harmonics=[self.harmonic])
        return settings


def checked_point(source, energy, c, harmonic):
    energy = number(energy, 'Energy')
    c = number(c, 'c', 1) if c is not None else None
    if source['kind'] != 'undulator':
        return WorkingPoint(energy, c, None)
    h = number(harmonic, 'Harmonic')
    if not h.is_integer() or h > 51:
        raise ValueError('Choose an integer harmonic from 1 to 51.')
    tuned = _sr_tune(source, energy, int(h))
    if tuned['k'] <= 0:
        raise ValueError('This point would require zero field. Select another harmonic.')
    return WorkingPoint(energy, c, int(h))


def _fmt(value):
    text = str(value).strip()
    try:
        return format(float(text), '.12g')
    except ValueError:
        return text or 'RML'


LABELS = {'point': 'Point energy [eV]', 'c': 'c', 'front_width_mm': 'AU1 width [mm]',
          'front_height_mm': 'AU1 height [mm]', 'exit_slit_height_mm': 'Exit slit [mm]',
          'undulator_sync': 'Gap', 'undulator_offset_ev': 'Gap offset [eV]',
          'rml_path': 'Beamline', 'revision': 'RML revision', 'engine': 'Tracer',
          'optics_mode': 'Optics', 'harmonics': 'Harmonics', 'rays_per_point': 'Rays',
          'energy_min_ev': 'Start [eV]', 'energy_max_ev': 'Stop [eV]',
          'energy_step_ev': 'Step [eV]', 'diode_dir': 'Diode overrides'}


def scan_state(app, kind):
    """Fingerprint entered inputs, excluding display, file destination and worker controls."""
    state = {}
    for key, var in app.variables.items():
        if key in ('output_dir', 'max_ray_processes', 'ray_threads_per_worker', 'c_values',
                   'checkpoint_interval', 'flux_map_decades_below_max') or key.endswith('_timeout_s'):
            continue
        if kind == 'point' and key in ('energy_min_ev', 'energy_max_ev', 'energy_step_ev'):
            continue
        state[key] = _fmt(var.get())
    state['revision'] = (app._scan_rml_document() or {}).get('rml_sha256', '')
    state['engine'] = app.scan_engine.get()
    if kind == 'point':
        state['point'] = _fmt(app.point_energy.get())
        if app.common_point and app.common_point.harmonic:
            try:
                h = app.common_point.transfer({}, number(state['point'], 'Energy')).get('harmonics')
                if h:
                    state['harmonics'] = str(h[0])
            except ValueError:
                pass
    if not app._dcm_scan():
        if kind == 'map':
            state['c_values'] = ' / '.join(_fmt(v.get()) for v in app._c_range_inputs)
        else:
            state['c'] = _fmt(app.point_c.get())
    return state


def changes(original, current):
    return [(LABELS.get(k, k.replace('_', ' ').capitalize()), str(original.get(k, '—')),
             str(current.get(k, '—'))) for k in sorted(original.keys() | current.keys())
            if original.get(k) != current.get(k)]




class ScanContext:
    """One compact bar shared by Energy curves and Energy maps."""
    def __init__(self, app, parent):
        self.app = app
        self.snapshot = self.running = None
        self.review = ''
        self.saved = False
        self.job = None
        self.frame = ttk.Frame(parent, style='Card.TFrame', padding=(12, 0, 12, 2))
        self.frame.pack(fill='x')
        self.line = tk.Frame(self.frame, background=paint.INFO)
        self.line.pack(fill='x')
        self.details = ttk.Button(self.line, text='Details…', style='Compact.TButton', command=self.explain)
        self.details.pack(side='right', padx=(4, 0))
        self.retry = ttk.Button(self.line, text='Recalculate', style='Compact.TButton', command=self.recalculate)
        self.action = ttk.Button(self.line, text='Review…', style='Compact.TButton', command=app.show_working_point)
        self.tag = tk.Label(self.line, anchor='w', justify='left', font='TkDefaultFont', padx=10, pady=5)
        self.tag.pack(side='left', fill='x', expand=True)
        self.tag.bind('<Configure>', lambda ev: self.tag.configure(wraplength=max(120, ev.width-20)))

    def listen(self):
        a = self.app
        for var in (*a.variables.values(), a.point_energy, a.point_c, a.scan_engine, a.source_energy, a.source_harmonic, a.source_current,
                    a.sideview_trace_energy, a.sideview_trace_c, *a._misalignment_tab.point, *(a._heat_values[k] for k in ('energy_eV','harmonic','c_factor','source_setting','current_mA')),
                    *a._c_range_inputs):
            var.trace_add('write', self.queue)
        self.queue()

    def recalculate(self):
        if not self.snapshot or self.saved or self.app.busy:
            return
        kind = self.snapshot[0]
        self.app._select_energy_view('map' if kind == 'map' else '2d')
        if kind == 'point':
            self.app.start_calculation(point_action=self.point_action)
        else:
            self.app.start_calculation(single=kind == 'curve' and not self.app._dcm_scan())

    def queue(self, *_):
        if self.job is None and not self.app.closing:
            self.job = self.app.root.after_idle(self.render)

    def start(self, kind, archived=False, action=None):
        self.running = kind, scan_state(self.app, kind), archived, action
        if not archived and kind != 'point':
            self.review = ''
            self.queue()

    def accept(self, saved=False):
        if saved or not self.running:
            a = self.app
            kind = 'point' if (a.result.get('metadata') or {}).get('experiment_point') else (
                'map' if len(a.result['c_values']) > 1 else 'curve')
            self.snapshot = kind, scan_state(a, kind)
            self.saved = True
        else:
            kind, state, self.saved, self.point_action = self.running
            self.snapshot = kind, state
        self.queue()

    def differences(self):
        if not self.snapshot or self.app.result is None:
            return []
        kind, state = self.snapshot
        return changes(state, scan_state(self.app, kind))

    def render(self):
        self.job = None
        a = self.app
        diffs = self.differences()
        if a.common_point:
            point = a.common_point
            changed = any(_fmt(v.get()) != _fmt(point.energy) for v in (
                a.point_energy, a.sideview_trace_energy, a.source_energy, a._heat_values['energy_eV']))
            if point.harmonic:
                changed |= a._heat_values['source_setting'].get() != core._HEAT_TUNE_ENERGY
                changed |= any(_fmt(v.get()) != str(point.harmonic) for v in (
                    a.source_harmonic, a._heat_values['harmonic']))
            if a.common_current:
                changed |= any(_fmt(v.get()) != a.common_current for v in (
                    a.source_current, a._heat_values['current_mA']))
            tab = a._misalignment_tab
            current = (a._scan_rml_document() or {}).get('rml_sha256')
            if tab.identity and tab.identity[0] == current and not a._dcm_scan():
                changed |= _fmt(tab.point[0].get()) != _fmt(point.energy)
                changed |= bool(point.harmonic and _fmt(tab.point[2].get()) != str(point.harmonic))
                changed |= bool(point.c and _fmt(tab.point[1].get()) != _fmt(point.c))
            if point.c:
                changed |= any(_fmt(v.get()) != _fmt(point.c) for v in (
                    a.point_c, a.sideview_trace_c, a._heat_values['c_factor']))
            a._point_summary(('Local edits · ' if changed else 'Working point · ') + point.label)
        else:
            a._point_summary()
        if self.review:
            self.action.pack(side='right', padx=(4, 0), before=self.details)
        else:
            self.action.pack_forget()
        self.retry.pack_forget()
        if diffs:
            if not self.saved and not self.review and not any(d[0] in ('Beamline', 'RML revision') for d in diffs):
                self.retry.pack(side='right', padx=(4, 0), before=self.details)
            name, before, now = diffs[0]
            if len(before) + len(now) > 60:
                text = f'Inputs changed   /   {name}'
            else:
                text = f'Inputs changed   /   {name}   {before} → {now}'
            if len(diffs) > 1:
                text += f'   (+{len(diffs)-1})'
            if self.saved:
                text = 'Saved result   /   Inputs changed since opening'
            text += '   ·   Plot shows previous data'
            tone = (paint.SELECTED, paint.AMBER)
        elif a.result is not None:
            meta = a.result.get('metadata') or {}
            cfg = meta.get('config') or {}
            name = Path(cfg.get('rml_path') or 'Beamline').stem
            label = 'Saved result' if self.saved else 'Traced settings'
            if meta.get('partial') or meta.get('preview'):
                label = 'Partial result'
            text = f'{label}   /   {name}'
            if self.saved:
                widths = ('front_width_mm', 'front_height_mm')
                if all(cfg.get(k) for k in widths):
                    original = ' × '.join(_fmt(cfg[k]) for k in widths)
                    current = ' × '.join(_fmt(a.variables[k].get()) for k in widths)
                    text += f'   ·   AU1 {original} mm'
                    if current != original:
                        text += f'   /   Current input {current} mm'
                    else:
                        text += '   ·   Check inputs'
                else:
                    text += '   ·   Inputs may differ'
            elif self.snapshot:
                state = self.snapshot[1]
                if state.get('point') and not (meta.get('experiment_point') or {}).get('overlay'):
                    text += '   ·   ' + state['point'] + ' eV'
                    harmonics = a.result.get('harmonic')
                    if harmonics is not None and len(harmonics) == 1 and harmonics[0] is not None and harmonics[0] > 0:
                        text += f'   H{int(harmonics[0])}'
                if state.get('front_width_mm') not in (None, 'RML'):
                    text += f"   ·   AU1 {state['front_width_mm']} × {state['front_height_mm']} mm"
            tone = (paint.INFO, paint.BLUE) if self.saved else (paint.SUCCESS, paint.GREEN)
        else:
            text, tone = 'Trace a point for footprints or run a scan for energy dependence.', (paint.INFO, paint.BLUE)
        if self.review:
            if self.saved and a.result is not None and not diffs:
                text += '   ·   Review scan range'
            else:
                text = self.review + ('\n' + text if a.result is not None else '')
            tone = (paint.SELECTED, paint.AMBER)
        self.tag.configure(text=text, background=tone[0], foreground=tone[1])
        self.line.configure(background=tone[0])

    def diode_dialog(self, parent=None):
        """One photon energy, with no interpolation of the trace itself."""
        a = self.app
        if parent:
            parent.destroy()
        win, panel = a.context_dialog('Diode calculator')
        folder = a.variables['diode_dir'].get().strip()
        responses, fingerprints = core._read_optional_diodes(folder)
        _, originals = core._read_optional_diodes('')
        title(panel, 'Monochromatic signal')
        energy = a.point_energy.get() or a.source_energy.get()
        flux = '1e12'
        if a.result is not None:
            import numpy as np
            data = a.result
            values = np.atleast_2d(data['fields']['beamline_flux'])
            row = min(max(round(a.c_index.get()), 0), len(values)-1)
            try:
                target = number(energy, 'Energy')
            except ValueError:
                target = data['energies'][0]
            usable = np.flatnonzero(np.isfinite(values[row]) & (values[row] > 0))
            if len(usable):
                index = min(usable, key=lambda i: abs(data['energies'][i]-target))
                energy = f"{data['energies'][index]:.12g}"
                flux = f'{values[row, index]:.12g}'
                note(panel, f'Initial values from the displayed sample flux at {energy} eV. Edits here leave the scan unchanged.')
        note(panel, 'Use the current detector settings to convert photon flux and photocurrent. No extrapolation or background correction.')
        fields = {}
        for label, initial in [('Energy [eV]', energy), ('Signal', flux), ('Input unit', 'Photon flux [ph/s]')]:
            row = ttk.Frame(panel, style='Card.TFrame')
            row.pack(fill='x', pady=3)
            ttk.Label(row, text=label, width=19, style='Card.TLabel').pack(side='left')
            var = fields[label] = tk.StringVar(master=win, value=initial)
            editor = (ttk.Combobox(row, textvariable=var, state='readonly',
                       values=('Photon flux [ph/s]', 'AXUV [µA]', 'GaAsP [µA]'))
                      if label == 'Input unit' else ttk.Entry(row, textvariable=var))
            editor.pack(fill='x', expand=True)
        title(panel, 'Converted values')
        output = tk.Label(panel, anchor='w', justify='left', font='TkDefaultFont',
                          wraplength=440, padx=14, pady=10)
        output.pack(fill='x', pady=(0, 6))
        for name in ('AXUV', 'GaAsP'):
            response = responses[name]
            if response is None:
                pair(panel, name, 'Invalid override')
            else:
                origin = 'Built in' if originals[name] == fingerprints[name] else 'Custom table'
                pair(panel, name, f'{origin} · {response[0][0]:g} – {response[0][-1]:g} eV')

        def calculate(*_):
            try:
                e = number(fields['Energy [eV]'].get(), 'Energy')
                value = number(fields['Signal'].get(), 'Signal')
                source = fields['Input unit'].get().split()[0]
                if source != 'Photon':
                    per_photon = core.diode_current(1., e, responses[source])
                    if not math.isfinite(per_photon) or per_photon <= 0.:
                        raise ValueError(f'No {source} calibration at {e:g} eV.')
                    value = value * 1e-6 / per_photon
                if not math.isfinite(value):
                    raise ValueError('Signal exceeds the numerical range.')
                lines = [f'Photon flux     {value:.6g} ph/s']
                for name in ('AXUV', 'GaAsP'):
                    current = core.diode_current(value, e, responses[name]) * 1e6
                    readout = f'{current:.6g} µA' if math.isfinite(current) else 'Outside calibration'
                    lines.append(f'{name}     {readout}')
                output.configure(text='\n'.join(lines), fg=paint.GREEN, bg=paint.SUCCESS)
            except ValueError as exc:
                output.configure(text=str(exc), fg=paint.AMBER, bg=paint.SELECTED)
        for var in fields.values():
            var.trace_add('write', calculate)
        calculate()
        a.context_show(win, self.details)

    def explain(self):
        a = self.app
        win, panel = a.context_dialog('Result details')
        ttk.Button(win.footer, text='Diode calculator…', style='Calc.TButton',
                   command=lambda: self.diode_dialog(win)).pack(side='right')
        if a.result is not None:
            meta = a.result.get('metadata') or {}
            cfg = meta.get('config') or {}
            title(panel, 'Displayed calculation')
            energies = a.result['energies']
            label = f'{energies[0]:g} eV' if len(energies)==1 else f'{energies[0]:g} – {energies[-1]:g} eV'
            note(panel, f"{Path(cfg.get('rml_path') or 'Beamline').name}   ·   {label}   ·   {len(energies)} energies")
            note(panel, a.result_caption.get())
            point = meta.get('experiment_point') or {}
            if point.get('harmonic') and point.get('energy') is not None:
                pair(panel, 'Stored point', f"{point['energy']:g} eV   ·   H{point['harmonic']}")
            if meta.get('source_selection'):
                note(panel, meta['source_selection'])
            if core.central_cone_profile(a.result) is not None:
                note(panel, 'The LW central cone at on-axis resonance selects the harmonic before AU1. '
                     'Transmission divides sample flux by the full flux launched by the selected tracer. '
                     'Both source quantities refer to 0.1% bandwidth.')
            for key in ('front_width_mm','front_height_mm','exit_slit_height_mm','harmonics','rays_per_point','diode_dir'):
                value = cfg.get(key)
                if value in ('', None):
                    value = 'See calibration below' if key == 'diode_dir' else 'RML'
                pair(panel, LABELS[key], value)
            diffs = self.differences()
            if diffs:
                title(panel, 'Changes since opening' if self.saved else 'Traced → current inputs')
                for name, old, new in diffs:
                    pair(panel, name, f'{old} → {new}')
        title(panel, 'How to read the results')
        note(panel, 'Internal spectral traces launch a 0.1% energy band. At the experiment, ph/s counts transmitted photons within the simulated band. '
             'For a direct comparison, use the same energy and harmonic in Working point. On-axis resonance alone does not fix the harmonic.')
        note(panel, 'Internal Trace point measures the connected peak at half height in photon-weighted histograms. RMS measures the spread about the centroid. Misalignment also offers Gaussian FWHM (2.355 × RMS). The two widths can differ for clipped or asymmetric spots.')
        title(panel, 'Detector calibration')
        note(panel, 'New calculations include AXUV (2 – 21,990 eV) and GaAsP (1.96 – 10,000 eV). An optional table in Settings overrides that detector. AuPlate needs its own table. No extrapolation.')
        note(panel, 'Current [A] = sample flux [ph/s] ÷ interpolated factor [ph/s per nA] × 10⁻⁹. Saved currents retain their original calibration. Recalculate to add missing currents to an older result.')
        a.context_show(win, self.details)


def title(parent, text):
    ttk.Label(parent, text=text, style='Section.TLabel').pack(anchor='w', pady=(9, 3))


def note(parent, text):
    ttk.Label(parent, text=text, style='Card.TLabel', wraplength=480, justify='left').pack(
        fill='x', pady=(0, 6))


def pair(parent, name, value):
    row = ttk.Frame(parent, style='Card.TFrame')
    row.pack(fill='x', pady=2)
    ttk.Label(row, text=name, width=23, style='Muted.TLabel').pack(side='left', anchor='n')
    ttk.Label(row, text=str(value), wraplength=300, style='Card.TLabel', justify='left').pack(side='left')

class WorkingPointMixin:
    common_point = None
    common_current = None
    _point_identity = None

    def context_dialog(self, caption):
        from .workbench_gui import _scroll_dialog
        win = tk.Toplevel(self.root)
        win.withdraw()
        win.title(caption)
        win.transient(self.root)
        win.bind('<Escape>', lambda _: win.destroy())
        bar = tk.Frame(win, background=paint.HEADER, padx=16, pady=10)
        bar.pack(fill='x')
        tk.Label(bar, text=caption, font=(self.font, 11, 'bold'), fg=paint.AMBER, bg=paint.HEADER).pack(side='left')
        footer = ttk.Frame(win, padding=8, style='Card.TFrame')
        footer.pack(side='bottom', fill='x')
        win.footer = footer
        ttk.Button(footer, text='Close', command=win.destroy, style='Compact.TButton').pack(side='left')
        panel = ttk.Frame(_scroll_dialog(win), padding=(16, 3, 16, 12), style='Card.TFrame')
        panel.pack(fill='both', expand=True)
        return win, panel

    @staticmethod
    def context_show(win, anchor):
        from .workbench_gui import _show_workbench_anchored_dialog
        _show_workbench_anchored_dialog(win, anchor)

    def transfer_point(self, settings, energy):
        return self.common_point.transfer(settings, energy) if self.common_point else settings

    def install_point_controls(self, parent):
        self.point_button = self._nav_button(parent, 'Working point…', self.show_working_point,
                                              paint.AMBER, bold=True)
        self.point_button.configure(fg=paint.ON_AMBER, activebackground=paint.BRIGHT, activeforeground=paint.ON_AMBER)

    def _point_summary(self, text=''):
        self._nav_summary.configure(text=text or 'Working point optional  ·  Local settings')
        self.root.after_idle(self._layout_workspace_nav)

    def point_identity_changed(self, document):
        if not hasattr(self, 'scan_context'):
            return
        summary = (document or {}).get('summary', {})
        identity = summary.get('original_path', summary.get('path'))
        if not identity:
            self.scan_context.queue()
            return
        previous = self._point_identity
        self._point_identity = identity, document.get('rml_sha256')
        if previous == self._point_identity:
            self.scan_context.queue()
            return
        self.common_point = None
        self._point_summary()
        if previous and previous[0] != identity:
            try:
                defaults = core.heatload_operating_defaults(document)
            except (ValueError, KeyError, TypeError):
                self.scan_context.review = 'Beamline changed   /   Check the source and scan range'
            else:
                energy = f"{defaults['energy_eV']:.12g}"
                c = defaults['c_factor']
                self._sideview_trace_inputs_touched = False
                for field in (self.sideview_trace_energy, self.point_energy, self._thermal_energy):
                    field.set(energy)
                for field in (self.sideview_trace_c, self.point_c, self._thermal_c):
                    field.set(f'{c:.12g}' if c else '')
                self._sideview_trace_inputs_touched = False
                self.scan_context.review = 'Beamline changed · Review scan range' + (' and harmonics' if defaults['harmonic'] else '')
        elif previous:
            self.scan_context.review = 'Optics changed   /   Review the working point and scan settings'
        self.scan_context.queue()

    def sync_design_point(self):
        if self.common_point and self.common_point.c and self._mono_design is not None:
            v = self._mono_design.variables
            v['example_energy_eV'].set(f'{self.common_point.energy:.12g}')
            v['example_c'].set(f'{self.common_point.c:.12g}')

    def apply_working_point(self, point):
        tab = self._misalignment_tab
        if self.busy or tab.job is not None or self._cooling_running:
            raise ValueError('Wait for the current calculation to finish.')
        document = self._scan_rml_document()
        defaults = core.heatload_operating_defaults(document)
        energy = f'{point.energy:.12g}'
        c = f'{point.c:.12g}' if point.c else ''
        h = str(point.harmonic or '')
        self.common_point = point
        self.common_current = _fmt(defaults['current_mA']) if defaults['current_mA'] else None
        heat = self._heat_values
        self._source_refreshing = True
        try:
            if point.harmonic:
                self.source_harmonic.set(h)
                heat['source_setting'].set(core._HEAT_TUNE_ENERGY)
                heat['harmonic'].set(h)
            if defaults['current_mA'] is not None:
                for var in (self.source_current, heat['current_mA']):
                    var.set(f"{defaults['current_mA']:.12g}")
            for var in (self.point_energy, self.sideview_trace_energy, self.source_energy,
                        self._thermal_energy, heat['energy_eV']):
                var.set(energy)
            if c:
                for var in (self.point_c, self.sideview_trace_c, self._thermal_c, heat['c_factor']):
                    var.set(c)
            self._source_set_energy_range()
        finally:
            self._source_refreshing = False
        self._source_tuning_changed()
        self._mark_sideview_changed()
        self._invalidate_sideview()
        self._heatload_input_changed()
        if self._heat_result:
            self._heat_status.set('Working point applied. Recalculate Heatload and Broadband.')
        if not self._dcm_scan():
            tab.refresh(auto_prepare=False)
            tab.loading = True
            try:
                for field, value in zip(tab.point, (energy, c, h)):
                    field.set(value)
            finally:
                tab.loading = False
            tab.point_edited()
            self.sync_design_point()
        self._point_summary('Working point · ' + point.label)
        self.scan_context.review = ''
        self.scan_context.queue()
        self.status.set('Working point applied · local edits remain possible')

    def show_point_dashboard(self):
        from .point_dashboard import Dashboard
        panel = getattr(self, '_point_dashboard', None)
        if panel is None or not panel.win.winfo_exists():
            self._point_dashboard = Dashboard(self)
        else:
            panel.win.deiconify()
            panel.win.lift()

    def show_working_point(self):
        document = self._scan_rml_document()
        if not document:
            self.status.set('Select a beamline first.')
            return
        try:
            source = source_radiation_parameters(document)
            defaults = core.heatload_operating_defaults(document)
        except (ValueError, KeyError, TypeError) as exc:
            self.status.set(str(exc))
            return
        win, panel = self.context_dialog('Working point')
        undulator = source['kind'] == 'undulator'
        pgm = bool(document['pgm_controls']['pgm_available'] or core._heat_ml_pair(document))
        title(panel, Path(document['summary']['path']).stem)
        def dashboard():
            win.destroy()
            self.show_point_dashboard()
        ttk.Button(panel, text='Dashboard · compare, optimize and report…', command=dashboard).pack(fill='x')
        if self.scan_context.review:
            note(panel, self.scan_context.review)
        note(panel, 'Use one point for Source, Side view, Trace point, Heatload and Broadband.'
             + (' Also updates Misalignment and the MonoDesign incident profile.' if pgm else ''))
        inputs = tk.Frame(panel, bg=paint.HEADER, padx=10, pady=9)
        inputs.pack(fill='x', pady=(3, 5))
        fields = {}
        def entry(name, value):
            col = len(fields)
            inputs.columnconfigure(col, weight=1, uniform='point')
            tk.Label(inputs, text=name, bg=paint.HEADER, fg=paint.INK, font=(self.font,10,'bold')).grid(
                row=0, column=col, sticky='w', padx=4)
            fields[name] = tk.StringVar(master=win, value=value)
            ttk.Entry(inputs, textvariable=fields[name], width=11, font='TkDefaultFont').grid(
                row=1, column=col, sticky='ew', padx=4, pady=(4, 0))
        entry('Energy [eV]', self.point_energy.get() or defaults['energy_eV'])
        if undulator:
            entry('Harmonic', self.common_point.harmonic if self.common_point else self.source_harmonic.get())
        if pgm:
            entry('c', self.point_c.get() or defaults['c_factor'] or '')
        def fill(energy, h, c):
            for key, value in [('Energy [eV]', energy), ('Harmonic', h), ('c', c)]:
                if key in fields:
                    fields[key].set(value if value is not None else '')
        buttons = ttk.Frame(panel, style='Card.TFrame')
        buttons.pack(fill='x', pady=4)
        for label, fn in [
            ('From RML', lambda: fill(defaults['energy_eV'], defaults['harmonic'], defaults['c_factor'])),
            ('From Source', lambda: fill(self.source_energy.get(), self.source_harmonic.get(), self.point_c.get())),
            ('From Side view', lambda: fill(self.sideview_trace_energy.get(), self.source_harmonic.get(), self.sideview_trace_c.get()))]:
            ttk.Button(buttons, text=label, command=fn, style='Compact.TButton').pack(side='left', padx=(0, 5))
        title(panel, 'Beamline settings')
        v = self.variables
        if undulator:
            gap = v['undulator_sync'].get()
            if gap == core.CUSTOM:
                gap += ' · ' + v['undulator_offset_ev'].get() + ' eV'
            pair(panel, 'Gap tuning', gap)
        if defaults['current_mA'] is not None:
            pair(panel, 'Ring current · RML', f"{defaults['current_mA']:g} mA")
        if self._heat_front:
            pair(panel, 'AU1 [mm]', v['front_width_mm'].get()+' × '+v['front_height_mm'].get())
        if v['exit_slit_height_mm'].get():
            pair(panel, 'Exit slit [mm]', v['exit_slit_height_mm'].get())
        title(panel, 'Energy scan · unchanged')
        pair(panel, 'Scan range [eV]', v['energy_min_ev'].get()+' – '+v['energy_max_ev'].get())
        if undulator:
            pair(panel, 'Scan harmonics', v['harmonics'].get())
        note(panel, 'Apply copies the point once. You can edit each module afterwards.'
             + (' Heatload switches to energy tuning. The selected harmonic applies to single traces at this energy.' if undulator else ''))
        message = tk.Label(panel, text='', wraplength=460, justify='left', fg=paint.AMBER, bg=paint.PANEL, anchor='w')
        message.pack(fill='x')
        def check(*_):
            try:
                point = checked_point(source, fields['Energy [eV]'].get(),
                                      fields['c'].get() if pgm else None,
                                      fields['Harmonic'].get() if undulator else None)
            except ValueError as exc:
                hint = str(exc)
                if undulator:
                    candidates = []
                    for h in range(1, 52, 2):
                        try:
                            checked_point(source, fields['Energy [eV]'].get(), None, h)
                            candidates.append(f'H{h}')
                        except ValueError:
                            pass
                    if candidates:
                        hint += '  Reachable odd harmonics include ' + ', '.join(candidates[:5]) + '.'
                message.configure(text=hint)
                apply.state(['disabled'])
                return None
            apply.state(['!disabled'])
            try:
                lo, hi = (number(v[k].get(), 'Energy') for k in ('energy_min_ev', 'energy_max_ev'))
                warning = '' if lo <= point.energy <= hi else 'Point outside scan range. Review start and stop in Performance.'
            except ValueError as exc:
                warning = str(exc)
            message.configure(text=warning)
            return point
        def submit():
            point = check()
            if point is None:
                return
            try:
                self.apply_working_point(point)
            except ValueError as exc:
                message.configure(text=str(exc))
                return
            win.destroy()
        def local():
            self.common_point = None
            self.scan_context.review = ''
            self._point_summary()
            self.scan_context.queue()
            self.status.set('Local settings retained · single traces use the scan harmonics')
            win.destroy()
        apply = ttk.Button(win.footer, text='Apply point', command=submit, style='Calc.TButton')
        apply.pack(side='right')
        ttk.Button(win.footer, text='Keep local inputs', command=local, style='Compact.TButton').pack(side='right', padx=5)
        for var in fields.values():
            var.trace_add('write', check)
        check()
        self.context_show(win, self.point_button)
