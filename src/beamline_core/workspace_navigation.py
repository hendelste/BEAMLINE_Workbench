"""Two-level workspace navigation, with a persistent shortcut to the working point."""
from beamline_core import theme as paint
import math
import tkinter as tk
from tkinter import ttk


GROUPS = {
    'Start': (('dashboard', 'Home'), ('examples', 'Examples…'), ('new', 'New project…')),
    'Design': (('bessy', 'BESSY II'), ('rml', 'Beamline'), ('source', 'Source'), ('monodesign', 'MonoDesign'), ('sideview', 'Side view')),
    'Performance': (('2d', 'Energy curves'), ('map', 'Energy maps'), ('footprint', 'Footprints'),
                    ('balance', 'Photon balance…')),
    'Engineering': (('heatload', 'Heatload'), ('broadband', 'Broadband'), ('misalignment', 'Misalignment')),
    'Results': (('history', 'History'), ('comparison', 'Comparison…'), ('statistics', 'Statistics')),
    'Tools': (('setup', 'Settings'), ('cpu', 'Resources'), ('log', 'Run log'), ('ai_tools', 'AI tools')),
}


def _example_source_note(path):
    """Read the first beamline object without building a full parameter tree."""
    from xml.etree import ElementTree as ET
    from .workbench_engine import source_kind

    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return 'Check RML'
    source = root.find('./object' if root.tag == 'beamline' else './beamline/object')
    if source is None:
        return 'Check RML'
    name = source.get('type') or 'unknown'
    try:
        source_kind(name)
    except ValueError:
        return f'Inspect only · {name}'
    return ''


def _icon(parent, group, colour):
    """Antialiased shapes at the current display scale. No emoji font required."""
    from PIL import Image, ImageDraw, ImageTk
    size = max(17, round(parent.winfo_fpixels('14p')))
    img = Image.new('RGBA', (96, 96))
    d = ImageDraw.Draw(img)
    def line(*points):
        d.line(points, fill=colour, width=8, joint='curve')
    def ring(x, y, radius):
        d.ellipse((x-radius, y-radius, x+radius, y+radius), outline=colour, width=8)
    if group == 'Start':
        line((5, 46), (48, 9), (91, 46))
        line((18, 38), (18, 84), (39, 84), (39, 56), (57, 56), (57, 84), (78, 84), (78, 38))
    elif group == 'Design':
        line((11, 10), (11, 84), (85, 84), (11, 10))
        line((31, 57), (31, 65), (40, 65))
        line((52, 9), (88, 45))
    elif group == 'Performance':
        line((10, 9), (10, 84), (90, 84))
        for x, height in ((30, 35), (54, 65), (78, 49)):
            d.rectangle((x-7, 76-height, x+7, 76), fill=colour)
    elif group == 'Engineering':
        line((24, 87), (57, 87), (76, 79), (82, 61), (78, 49))
        line((8, 67), (53, 67))
        line((30, 46), (46, 56), (68, 20), (52, 10), (30, 46))
        line((23, 49), (43, 61))
        ring(67, 45, 12)
    elif group == 'Results':
        line((7, 78), (7, 18), (37, 18), (48, 30), (82, 30), (82, 46))
        line((7, 78), (20, 45), (90, 45), (78, 78), (7, 78))
    elif group == 'Tools':
        ring(48, 48, 34)
        ring(48, 48, 15)
        for i in range(8):
            line(*[(48 + r*math.cos(i*math.pi/4), 48 + r*math.sin(i*math.pi/4)) for r in (30, 45)])
    else:
        ring(48, 48, 32)
        ring(48, 48, 10)
        for a, b in ((2, 26), (70, 94)):
            line((a, 48), (b, 48))
            line((48, a), (48, b))
    return ImageTk.PhotoImage(img.resize((size, size), getattr(Image, 'Resampling', Image).LANCZOS), master=parent)


class WorkspaceNavigation:
    def _build_workspace_navigation(self):
        from .workbench_gui import _WorkbenchTooltip
        nav = self._workspace_nav = tk.Frame(self.root, background=self.NAV_BG)
        nav.pack(fill='x', before=self.right_tabs.master)
        self._nav_primary = tk.Frame(nav, background=self.NAV_BG)
        self._nav_primary.pack(fill='x')
        self._nav_secondary = tk.Frame(nav, background=paint.PANEL)
        self._nav_secondary.pack(fill='x')
        self._nav_groups = {}
        self._nav_links = {}
        self._nav_last = {}
        self._nav_active = None
        self._nav_icons = {}
        for group, links in GROUPS.items():
            button = self._nav_button(self._nav_primary, group, lambda g=group: self._nav_open(
                self._nav_last.get(g, GROUPS[g][0][0])), self.NAV_BG, bold=True)
            self._nav_icons[group] = _icon(button, group, paint.AMBER)
            button.configure(image=self._nav_icons[group], compound='left')
            self._nav_groups[group] = button
            _WorkbenchTooltip(button, '  ·  '.join(label for _, label in links))
            for key, label in links:
                self._nav_links[key] = self._nav_button(self._nav_secondary, label,
                    lambda k=key: self._nav_open(k), paint.PANEL)
        self.install_point_controls(self._nav_primary)
        self.lab_button = self._nav_button(self._nav_primary, 'Analysis…', self.show_lab, self.NAV_BG, bold=True)
        self._nav_icons['point'] = _icon(self.point_button, 'point', paint.ON_AMBER)
        self.point_button.configure(image=self._nav_icons['point'], compound='left')
        _WorkbenchTooltip(self.point_button,
            'Optional. Copy energy, harmonic and c to single-point tools. Scans keep their energy grid and harmonics.')
        _WorkbenchTooltip(self._nav_links['balance'], 'Inspect stored photon streams and losses. No new trace.')
        self._nav_summary = tk.Label(self._nav_secondary, bg=paint.PANEL, fg=paint.AMBER, anchor='e',
                                     font=(self.font, 10, 'bold'))
        self._nav_summary.bind('<Button-1>', lambda _: self.show_working_point())
        self._nav_summary.configure(cursor='hand2')
        self._point_summary()
        nav.bind('<Configure>', self._layout_workspace_nav)
        # The parent can be configured before the two rows have a usable width.
        for row in (self._nav_primary, self._nav_secondary):
            row.bind('<Map>', self._layout_workspace_nav, add='+')
        self._sync_workspace_nav()
        self.root.after_idle(self._layout_workspace_nav)

    def show_lab(self):
        from .research_lab import Lab
        if not hasattr(self, '_lab') or not self._lab.winfo_exists():
            self._lab = Lab(self)
        self._lab.deiconify()
        self._lab.lift()
        return self._lab

    def _nav_button(self, parent, label, command, bg, bold=False):
        button = tk.Button(parent, text='  '+label if bold else label, command=command, bg=bg, fg=self.INK,
            font=(self.font, 10, 'bold' if bold else 'normal'), activebackground=self.NAV_SELECTED,
            activeforeground=paint.AMBER, relief='flat', borderwidth=0, padx=8, pady=4,
            highlightthickness=1, highlightbackground=bg, highlightcolor=paint.AMBER, takefocus=True)
        button.bind('<Return>', lambda _: button.invoke())
        return button

    def _layout_workspace_nav(self, _event=None, *, refresh_icons=False):
        from .workbench_gui import _flow_workbench_buttons
        if not getattr(self, '_nav_active', None):
            return
        if refresh_icons or self._nav_icons['point'].width() != max(17, round(self.root.winfo_fpixels('14p'))):
            for name, button in {**self._nav_groups, 'point': self.point_button}.items():
                icon = _icon(button, name, paint.ON_AMBER if name == 'point' else paint.AMBER)
                self._nav_icons[name] = icon
                button.configure(image=icon)
        _flow_workbench_buttons(self._nav_primary, [*self._nav_groups.values(), self.point_button, self.lab_button])
        buttons = [self._nav_links[key] for key, _ in GROUPS[self._nav_active]]
        _flow_workbench_buttons(self._nav_secondary, buttons)
        width = self._nav_secondary.winfo_width()
        end = sum(w.winfo_reqwidth()+5 for w in buttons)
        if width-end > self._nav_summary.winfo_reqwidth()+12:
            self._nav_summary.place(relx=1, rely=.5, anchor='e', x=-10)
        else:
            self._nav_summary.place_forget()

    def _sync_workspace_nav(self, *_):
        from .workbench_gui import _FOOTPRINT_VIEW
        if not hasattr(self, '_nav_groups'):
            return
        selected = self.right_tabs.select()
        key = next((k for k, page in self.tabs.items() if str(page) == selected), 'dashboard')
        if key == 'energy':
            key = self._energy_result_view.get()
            if key == '2d' and self.scan_views['2d'].get() == _FOOTPRINT_VIEW:
                key = 'footprint'
        group = next((g for g, links in GROUPS.items() if any(k == key for k, _ in links)), None)
        if not group:
            return
        self._nav_last[group] = key
        if group != self._nav_active:
            for button in self._nav_links.values():
                button.place_forget()
            self._nav_active = group
        for g, button in self._nav_groups.items():
            bg = self.NAV_SELECTED if g == group else self.NAV_BG
            button.configure(bg=bg, highlightbackground=bg)
        for k, _ in GROUPS[group]:
            bg = self.NAV_SELECTED if k == key else paint.PANEL
            self._nav_links[k].configure(bg=bg, highlightbackground=bg, fg=paint.AMBER if k == key else self.INK,
                                        font=(self.font, 10, 'bold' if k == key else 'normal'))
        self._layout_workspace_nav()
        self.root.after_idle(self._layout_workspace_nav)

    def _nav_open(self, key):
        from .workbench_gui import _WorkbenchTooltip
        _WorkbenchTooltip.dismiss_active()
        if key in ('2d', 'map', 'footprint'):
            self._navigation_energy(key)
        elif key == 'balance':
            from .photon_balance import show_balance
            show_balance(self, self._nav_links[key])
        elif key in ('new', 'examples', 'comparison'):
            self._nav_dialog(key)
        else:
            self.right_tabs.select(self.tabs[key])

    def _navigation_energy(self, key, row=None, stage=None):
        from .workbench_gui import _FOOTPRINT_VIEW
        if key == 'map':
            self._select_energy_view('map')
            return
        choice = self.scan_views['2d']
        if key == 'footprint':
            if choice.get() != _FOOTPRINT_VIEW:
                self._previous_curve = choice.get()
            choice.set(_FOOTPRINT_VIEW)
            if row is not None:
                self.point_element.set('Experiment (default)' if row.endpoint else
                                       f'{row.index+1} · {row.element}')
                self._footprint_stage.set(stage.capitalize())
                self._sync_footprint_controls()
        elif choice.get() == _FOOTPRINT_VIEW:
            options = self.scan_view_choices['2d'][0]['values']
            default = next((name for name, field in self.scan_view_fields.items()
                            if field == 'beamline_flux'), self.overview_label)
            previous = getattr(self, '_previous_curve', default)
            if previous == self.overview_label and len((self.result or {}).get('energies', ())) == 1:
                previous = default
            if previous not in options:
                previous = options[0]
            choice.set(previous)
            if previous == _FOOTPRINT_VIEW:
                self.status.set('This result contains footprints only. Run an energy curve to display a spectrum.')
        self._select_energy_view('2d')
        self._scan_view_changed('2d')
        self._sync_workspace_nav()
        if key == 'footprint' and not ((self.result or {}).get('metadata') or {}).get('experiment_point'):
            self.status.set('Choose Trace point or open a saved point to see footprints.')

    def _nav_dialog(self, key):
        from .workbench_gui import BASE_DIR
        win, panel = self.context_dialog(dict(new='New project', examples='Examples',
                                             comparison='Comparison')[key])
        def action(label, command, enabled=True):
            def run():
                win.destroy()
                command()
            ttk.Button(panel, text=label, command=run, style='Action.TButton',
                       state='normal' if enabled else 'disabled').pack(fill='x', pady=3)
        def hint(text):
            ttk.Label(panel, text=text, style='Card.TLabel', justify='left').pack(anchor='w', pady=7)
        available = not self.busy and not getattr(self, '_cooling_running', False)
        if key == 'comparison':
            from .result_views import SavedComparison
            hint('A / B   ·   Compare two saved files without tracing.')
            action('Compare saved results…', lambda: SavedComparison(self))
            def thermal():
                self.right_tabs.select(self.tabs['heatload'])
                self._heat_result_view.set('thermal_compare')
                self._show_heatload_view()
            hint('Single point  ·  Internal and RayUI at the same energy\n'
                 'Review the settings, then choose Compare tracers.')
            action('Tracer comparison setup', lambda: self._navigation_energy('2d'))
            hint('Heatload  ·  Compare the reference and deformed optics.')
            action('Thermal comparison', thermal)
            action('Open a saved comparison…', self.open_result, available)
        elif key == 'examples':
            from .paths import prepare_examples
            directory = prepare_examples()
            paths = sorted(p for p in directory.rglob('*.rml') if not p.name.startswith('.'))
            if not paths:
                directory = BASE_DIR / 'files'
                paths = sorted(p for p in directory.rglob('*.rml') if not p.name.startswith('.'))
            hint('Select a RayUI beamline to inspect in Design.')
            def load(path):
                self._activate_beamline_rml(path, show_error=True)
                self.right_tabs.select(self.tabs['rml'])
            for path in paths:
                note = _example_source_note(path)
                title = str(path.relative_to(directory))
                action(f'{title}   ·   {note}' if note else title, lambda p=path: load(p), available)
            if not paths:
                hint('No example files installed.')
                action('Open RML…', lambda: self._browse('rml_path'), available)
        else:
            hint('Design the beamline in RayUI, then import its RML here.\n'
                 'Existing settings are retained. Save settings to reuse this setup.')
            action('Import a RayUI beamline…', lambda: self._browse('rml_path'), available)
            action('Add a project to the beamline library…', self._edit_beamline_entry, available)
            action('Load saved settings…', self.load_settings, available)
        self.context_show(win, self._nav_links[key])
