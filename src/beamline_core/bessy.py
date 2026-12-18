"""Offline BESSY II hall navigator. Numbers identify source sections, never pillars."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from uuid import uuid4

from PIL import Image, ImageTk

from .json_io import _atomic_json
from .rml import inspect_rml

# Stable assignment keys are independent of section numbers. See docs/BESSY_II.md.
CATALOG = {
    1: {'KMC-1': (), 'Optics Beamline': (), 'IRIS': ('IRIS', 'IRIS 2')},
    2: {'BAMline': (), 'mySpot': (), 'HE-SGM': ()},
    3: {'U125-2': ('KMC', '10m-NIM', 'PGM'), 'ELISA': ('LB · Low energy · ELIXIR', 'HB · High energy')},
    4: {'ISISS': (), 'BElChem-DCM': (), 'SoTeXS': ()},
    5: {'BElChem-PGM': (), 'PM2-VEKMAG': ()},
    6: {'U41': ('SGM · METRIXS', 'PEAXIS', 'TXM')},
    7: {'PTB': ('U49-1', 'SX700', 'FCM')},
    8: {'UE49-PGM': ('SMART', 'SPEEM'), 'PM4': ()},
    9: {'UE52-PGM': ('CoESCA', 'Ion trap'), 'UE52-SGM': (), 'KMC-2': ()},
    10: {'UE46': ('PGM-1', 'PGM-2 · MAXYMUS')},
    11: {'UE56-1': ('PGM', 'ZPM', 'HR'), 'PM3': (), 'THz': ()},
    12: {'EMIL': ('UE48-PGM · CAT', 'UE48-PGM · SISSY I', 'UE48-PGM · SISSY II / OÆSE',
                  'UE48-PGM · MYSTIIC / STXM', 'U17-DCM · CAT', 'U17-DCM · SISSY I',
                  'U17-DCM · SISSY II / OÆSE', 'U17-PGM · CAT', 'U17-PGM · SISSY I',
                  'U17-PGM · SISSY II / OÆSE', 'U17 · PINK')},
    13: {'UE112': ('PGM-1', 'PGM-2a · 1²', 'PGM-2b · 1³'), 'KMC-3 · XPP': ()},
    14: {'MX': ('14.1', '14.2', '14.3')},
    15: {'UE51': ('PGM-1 · OPUS', 'PGM-2 · myOPUS'), 'ENERGIZE': ()},
    16: {'GELEM Dipole': ()},
}
PROVISIONAL = {'BElChem-PGM', 'UE51', 'PTB'}

# Catalogue keys stay fixed even when users rename or move entries.
# SoTeXS belongs to section 4. Its simulated U17 source is a placeholder.
DEFAULT_RMLS = {
    'ENERGIZE': 'Section_15/ENERGIZE_SH.rml',
    'ELISA / LB · Low energy · ELIXIR': 'Section_03/ELISA_LB_SH.rml',
    'EMIL / U17 · PINK': 'Section_12/PINK-3000-wave.rml',
    'EMIL / UE48-PGM · MYSTIIC / STXM': 'Section_12/UE48-PGM-STXM.rml',
}
for optics in ('U17-DCM', 'U17-PGM', 'UE48-PGM'):
    for station, suffix in (('CAT', 'CAT'), ('SISSY I', 'SISSY-I'), ('SISSY II / OÆSE', 'SISSY-II')):
        DEFAULT_RMLS[f'EMIL / {optics} · {station}'] = f'Section_12/{optics}-{suffix}.rml'


def default_files():
    from .paths import prepare_examples
    project = Path(__file__).resolve().parents[2]
    if (project / 'pyproject.toml').is_file() and (project / 'files/rml').is_dir():
        directory = project / 'files/rml'
    else:
        directory = prepare_examples() / 'rml'
    return {key: str(directory / relative) for key, relative in DEFAULT_RMLS.items()}


# Label centres and section dividers in the supplied 950 × 900 plan.
CENTRES = ((493,168),(574,184),(687,225),(754,302),(790,405),(777,500),(736,601),(655,667),
           (560,690),(459,686),(370,635),(308,565),(273,468),(281,362),(332,271),(399,210))
DIVIDERS = ((422,142,431,30),(540,123,594,23),(655,150,767,94),(740,246,887,233),
            (813,322,938,387),(831,439,930,522),(804,555,875,653),(731,651,726,791),
            (631,711,591,835),(503,703,423,827),(398,703,286,761),(303,635,180,646),
            (241,533,120,490),(222,415,126,347),(250,299,184,205),(320,203,288,96))


def section_at(x, y):
    """Match the numbered button or the corresponding wedge of the hall."""
    for i, (cx, cy) in enumerate(CENTRES, 1):
        if (x-cx)**2 + (y-cy)**2 <= 25**2:
            return i
    if 9 <= x <= 125 and 264 + .71*(x-9) <= y <= 452 + .35*(x-9):
        return 12
    radius = ((x-529)**2 + (y-431)**2)**.5
    if not 209 <= radius <= 413:
        return None
    if radius < 285:
        return min(CATALOG, key=lambda n: (CENTRES[n-1][0]-x)**2 + (CENTRES[n-1][1]-y)**2)
    for i, (a, b) in enumerate(zip(DIVIDERS, DIVIDERS[1:]+DIVIDERS[:1]), 1):
        def side(line):
            u,v,s,t = line
            return (s-u)*(y-v)-(t-v)*(x-u)
        if side(a) >= 0 and side(b) <= 0:
            return i
    return None


def load_library(path):
    if not path.exists():
        return dict(files={}, extra={}, moved={}, names={})
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in ('files','extra','moved')):
        raise ValueError('Invalid BESSY II library.')
    names = data.setdefault('names', {})
    if not isinstance(names, dict) or any(not isinstance(v, str) or not v.strip() for v in names.values()):
        raise ValueError('Invalid local name.')
    if any(not isinstance(p, str) for p in data['files'].values()):
        raise ValueError('Invalid RML path.')
    if any(type(n) is not int or n not in CATALOG for n in data['moved'].values()):
        raise ValueError('Invalid section number.')
    for row in data['extra'].values():
        if (not isinstance(row, dict) or type(row.get('section')) is not int or
                row['section'] not in CATALOG or
                not all(isinstance(row.get(k), str) for k in ('name','parent'))):
            raise ValueError('Invalid local beamline.')
    return data


def catalog(data):
    lines = {}
    for number, group in CATALOG.items():
        for name, branches in group.items():
            lines[name] = (data['moved'].get(name, number), name,
                           {name+' / '+b: b for b in branches})
    for key, row in data['extra'].items():
        if not row['parent']:
            lines[key] = (data['moved'].get(key, row['section']), row['name'], {})
    for key, row in data['extra'].items():
        if row['parent'] in lines:
            lines[row['parent']][2][key] = row['name']
    # Display names can change without altering a row's identity or its file.
    names = data.get('names', {})
    for key, (number, name, children) in lines.items():
        lines[key] = (number, names.get(key, name),
                      {k: names.get(k, b) for k, b in children.items()})
    return lines


class Hall:
    def __init__(self, app):
        self.app = app
        self.path = app._settings_file.with_name('bessy_ii.json')
        with Image.open(Path(__file__).with_name('assets')/'bessy_ii.png') as plan:
            self.image = plan.copy()
        self.defaults = {}
        self.number = None
        self.hover = None
        self.key = None
        self.data = dict(files={}, extra={}, moved={}, names={})
        self.query = tk.StringVar(app.root)
        self.section = tk.StringVar(app.root, 'All sections')
        page = app.tabs['bessy']
        page.columnconfigure(0, weight=5, uniform='hall')
        page.columnconfigure(1, weight=4, uniform='hall')
        page.rowconfigure(1, weight=1)
        title = ttk.Frame(page, style='Card.TFrame')
        title.grid(row=0, column=0, sticky='ew', padx=16, pady=10)
        ttk.Label(title, text='BESSY II', font=(app.font, 16, 'bold'), style='Card.TLabel').pack(side='left')
        ttk.Label(title, text='Choose your section', style='Card.TLabel').pack(side='left', padx=16)
        self.canvas = tk.Canvas(page, bd=0, highlightthickness=0, bg='white')
        self.canvas.grid(row=1, column=0, sticky='nsew', padx=(14,6), pady=(0,12))
        self.canvas.bind('<Configure>', self.draw)
        self.canvas.bind('<Motion>', self.motion)
        self.canvas.bind('<Leave>', lambda e: self.highlight(None))
        self.canvas.bind('<Button-1>', self.click)
        choose = ttk.Frame(page, style='Card.TFrame')
        choose.grid(row=0, column=1, sticky='ew', padx=14, pady=10)
        combo = ttk.Combobox(choose, textvariable=self.section, state='readonly', width=13,
                             values=['All sections']+[f'Section {i}' for i in CATALOG])
        combo.pack(side='left')
        combo.bind('<<ComboboxSelected>>', lambda e: self.choose(combo.current() or None))
        ttk.Button(choose, text='Clear', command=lambda: self.choose(None)).pack(side='right')
        ttk.Label(choose, text='Find', style='Card.TLabel').pack(side='left', padx=6)
        search = ttk.Entry(choose, textvariable=self.query, width=9)
        search.pack(side='left', expand=True, fill='x', padx=(0,5))
        search.bind('<Escape>', lambda e: self.choose(None))
        side = ttk.Frame(page, style='Card.TFrame')
        side.grid(row=1, column=1, sticky='nsew', padx=14, pady=(0,12))
        side.columnconfigure(0, weight=1)
        side.rowconfigure(0, weight=1)
        tree = self.tree = ttk.Treeview(side, columns=('file',), selectmode='browse', height=4)
        tree.heading('#0', text='Beamline / branch', anchor='w')
        tree.column('#0', width=260, minwidth=110)
        tree.heading('file', text='RML file', anchor='w')
        tree.column('file', width=170, minwidth=90)
        tree.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(side, command=tree.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        tree.configure(yscrollcommand=scroll.set)
        tree.bind('<<TreeviewSelect>>', self.selected)
        tree.bind('<ButtonRelease-1>', self.expand)
        tree.bind('<Double-Button-1>', self.open_row)
        tree.bind('<F2>', lambda e: self.rename())
        tree.bind('<Return>', lambda e: self.activate())
        self.title = ttk.Label(side, style='Card.TLabel', font=(app.font,11,'bold'))
        self.title.grid(row=1, column=0, sticky='ew', pady=(10,3))
        self.detail = ttk.Label(side, style='Card.TLabel', wraplength=350)
        self.detail.grid(row=2, column=0, sticky='ew', pady=(0,10))
        side.bind('<Configure>', lambda e: self.wrap(e.width))
        actions = ttk.Frame(side, style='Card.TFrame')
        actions.grid(row=3, column=0, sticky='ew')
        self.assign_button = ttk.Button(actions, text='Assign RML…', command=self.assign)
        self.assign_button.pack(side='left')
        self.unlink = ttk.Button(actions, text='Unlink', command=self.remove)
        self.unlink.pack(side='left', padx=5)
        self.use = ttk.Button(actions, text='Use beamline', style='Run.TButton', command=self.activate)
        self.use.pack(side='right')
        tools = ttk.Frame(side, style='Card.TFrame')
        tools.grid(row=4, column=0, sticky='ew', pady=(8,0))
        self.add = ttk.Button(tools, text='+ Beamline', command=lambda: self.create(False))
        self.branch = ttk.Button(tools, text='+ Branch', command=lambda: self.create(True))
        self.move = ttk.Button(tools, text='Move…', command=self.relocate)
        self.rename_button = ttk.Button(tools, text='Rename…', command=self.rename)
        self.delete = ttk.Button(tools, text='Delete', command=self.delete_local)
        for button in (self.add, self.branch, self.rename_button, self.move, self.delete):
            button.configure(width=-1)
            button.pack(side='left', padx=(0,4))
        self.query.trace_add('write', self.search)
        page.bind('<Map>', self.refresh, add='+')

    def wrap(self, width):
        for label in (self.title, self.detail):
            if label.cget('wraplength') != width-20:
                label.configure(wraplength=max(120,width-20))

    def draw(self, event):
        w,h = event.width,event.height
        self.scale = s = min(w/950, h/900)
        self.left, self.top = (w-950*s)/2, (h-900*s)/2
        self.canvas.delete('all')
        self.photo = ImageTk.PhotoImage(self.image.resize((max(1,round(950*s)), max(1,round(900*s))),
                                                         Image.Resampling.LANCZOS), master=self.canvas)
        self.canvas.create_image(w/2,h/2,image=self.photo)
        self.badges()

    def badges(self):
        if not hasattr(self,'scale'):
            return
        c = self.canvas
        c.delete('badge')
        for i,(x,y) in enumerate(CENTRES,1):
            X,Y = self.left+x*self.scale, self.top+y*self.scale
            radius = max(8,round(21*self.scale))
            fill = '#205ac5' if i == self.number else '#dbe9ff' if i == self.hover else '#ffffff'
            c.create_oval(X-radius,Y-radius,X+radius,Y+radius,fill=fill,outline='#205ac5',
                          width=2 if i in (self.number,self.hover) else 1,tags='badge')
            c.create_text(X,Y,text=str(i),font=(self.app.font,-max(10,round(radius*1.05)),'bold'),
                          fill='white' if i == self.number else '#122744',tags='badge')

    def hit(self,event):
        return section_at((event.x-self.left)/self.scale, (event.y-self.top)/self.scale)

    def motion(self,event):
        self.highlight(self.hit(event))

    def highlight(self,number):
        if number != self.hover:
            self.hover = number
            self.canvas.configure(cursor='hand2' if number else '')
            self.badges()

    def click(self,event):
        number = self.hit(event)
        if number:
            self.choose(number)

    def search(self,*_):
        if self.query.get().strip():
            self.number = None
            self.section.set('All sections')
        self.populate()

    def choose(self,number):
        self.number = number
        self.section.set(f'Section {number}' if number else 'All sections')
        self.query.set('')

    def file_for(self, key):
        # Even a missing manual target must never silently select another RML.
        return self.data['files'].get(key, self.defaults.get(key, ''))

    def refresh(self,event=None):
        try:
            self.data = load_library(self.path)
            if not self.defaults:
                self.defaults = default_files()
        except (OSError,ValueError) as error:
            messagebox.showerror('BESSY II',str(error),parent=self.app.root)
        self.populate(self.key)

    def populate(self, focus=None):
        tree = self.tree
        tree.delete(*tree.get_children())
        self.lines = catalog(self.data)
        self.parents = {}
        term = self.query.get().strip().casefold()
        for key,(n,name,children) in sorted(self.lines.items(),key=lambda entry: entry[1][:2]):
            if self.number and n != self.number:
                continue
            def filename(item):
                return Path(self.file_for(item)).name
            full = term in (name+' '+filename(key)).casefold()
            matches = [k for k,b in children.items() if full or term in (b+' '+filename(k)).casefold()]
            if not full and not matches:
                continue
            prefix = '' if self.number else f'{n:02}   '
            value = filename(key) or (f'{len(children)} branches' if children else 'missing rml')
            tree.insert('', 'end', iid=key, text=prefix+name, values=(value,),
                        open=bool(term or focus in children))
            for child in matches:
                self.parents[child] = key
                tree.insert(key,'end',iid=child,text=children[child],values=(filename(child) or 'missing rml',))
        roots = tree.get_children()
        if len(roots) == 1 and self.number:
            tree.item(roots[0], open=True)
        selected = focus if focus and tree.exists(focus) else roots[0] if roots else None
        if selected:
            tree.selection_set(selected)
            tree.focus(selected)
            tree.see(selected)
        self.selected()
        self.badges()

    def open_row(self, event):
        tree = self.tree
        row = tree.identify_row(event.y)
        if (row and tree.identify_region(event.x, event.y) in ('tree', 'cell')
                and 'indicator' not in tree.identify_element(event.x, event.y)):
            tree.selection_set(row)
            tree.focus(row)
            self.selected()
            self.activate()
        return 'break'

    def expand(self,event):
        row = self.tree.identify_row(event.y)
        if row and self.tree.get_children(row) and 'indicator' not in self.tree.identify_element(event.x,event.y):
            self.tree.item(row,open=True)

    def selected(self,*_):
        rows = self.tree.selection()
        self.key = key = rows[0] if rows else None
        self.parent = self.parents.get(key,key)
        file = self.file_for(key)
        group = bool(key and self.tree.get_children(key))
        if not key:
            title, detail = 'No match', 'Clear the search or choose a section.'
        else:
            n,name,children = self.lines[self.parent]
            title = f'Section {n}   ·   {name}'
            if key in children:
                title += '   /   '+children[key]
            if file:
                origin = 'Manual' if key in self.data['files'] else 'Default'
                status = '' if Path(file).is_file() else 'missing rml  ·  '
                detail = f'{origin}  ·  {status}{file}'
            elif group:
                detail = 'Expand the beamline and select a branch to assign its RML.'
            else:
                detail = 'missing rml'
            if self.parent in PROVISIONAL and self.parent not in self.data['moved']:
                title += '   ·   Provisional grouping'
        self.title.configure(text=title)
        self.detail.configure(text=detail)
        restore = key in self.defaults and key in self.data['files']
        self.unlink.configure(text='Use default' if restore else 'Unlink')
        for button,enabled in ((self.use,file and Path(file).is_file()),(self.unlink,file or restore),
                               (self.assign_button,key and (not group or file)),(self.branch,key),
                               (self.add,self.number),(self.move,key),(self.rename_button,key),(self.delete,key in self.data['extra'])):
            button.configure(state='normal' if enabled else 'disabled')

    def save(self,group,key,value,focus=None):
        try:
            data = load_library(self.path)
            if group == 'extra' and value is None:
                children = [k for k, row in data['extra'].items() if row['parent'] == key]
                for item in [key, *children]:
                    for collection in ('extra', 'files', 'moved', 'names'):
                        data[collection].pop(item, None)
            elif value is None:
                data[group].pop(key,None)
            else:
                data[group][key] = value
            _atomic_json(self.path,data)
            self.data = data
            if group == 'files' and self.tree.exists(key):
                # Rebuilding the list collapses other sections and scrolls the
                # selected branch away from its original position.
                count = len(self.lines[key][2]) if key in self.lines else 0
                file = self.file_for(key)
                label = Path(file).name if file else (f'{count} branches' if count else 'missing rml')
                self.tree.set(key, 'file', label)
                self.tree.selection_set(key)
                self.tree.focus(key)
                self.selected()
            else:
                self.populate(focus or key)
        except (OSError, ValueError) as exc:
            messagebox.showerror('Could not save BESSY II library',str(exc),parent=self.app.root)

    def valid(self,path):
        try:
            inspect_rml(path)
            return True
        except Exception as exc:
            messagebox.showerror('Cannot open RML',f'{path}\n\n{exc}',parent=self.app.root)
            self.selected()
            return False

    def assign(self):
        from .workbench_gui import ask_open_file
        key = self.key
        old = self.file_for(key) or self.app.variables['rml_path'].get()
        file = ask_open_file(parent=self.app.root,title='Assign RML',initialdir=str(Path(old).parent),
                             filetypes=[('RAY beamline','*.rml *.xml')])
        if file and self.valid(file):
            self.save('files',key,str(Path(file).resolve()))

    def remove(self):
        key = self.key
        restore = key in self.defaults and key in self.data['files']
        prompt = 'Restore the default RML?' if restore else 'Remove this assignment?'
        if messagebox.askyesno('RML', prompt+' The file will be kept.', parent=self.app.root):
            self.save('files', key, '' if key in self.defaults and not restore else None)

    def activate(self):
        file = self.file_for(self.key)
        if not file:
            if self.key:
                self.tree.item(self.key,open=True)
            return
        if self.app.busy or self.app._cooling_running:
            messagebox.showinfo('BESSY II','Wait for the running calculation to finish.',parent=self.app.root)
            return
        if self.valid(file):
            self.app._activate_beamline_rml(Path(file),show_error=True)
            self.app._persist_settings()
            self.app._nav_open('rml')

    def create(self,branch):
        parent = self.parent if branch else ''
        n = self.lines[parent][0] if parent else self.number
        prompt = 'Branch for '+self.lines[parent][1] if parent else f'Beamline in section {n}'
        name = (simpledialog.askstring('BESSY II',prompt,parent=self.app.root) or '').strip()
        if not name:
            return
        names = self.lines[parent][2].values() if parent else [v[1] for v in self.lines.values() if v[0]==n]
        if name.casefold() in {s.casefold() for s in names}:
            messagebox.showinfo('BESSY II','This name already exists.',parent=self.app.root)
            return
        self.choose(n)
        self.save('extra',uuid4().hex,dict(section=n,parent=parent,name=name))

    def rename(self):
        key = self.key
        if not key:
            return
        n, line, children = self.lines[self.parent]
        branch = key != self.parent
        current = children[key] if branch else line
        prompt = 'Branch for ' + line if branch else f'Beamline in section {n}'
        name = simpledialog.askstring('Rename', prompt, initialvalue=current, parent=self.app.root)
        if not name or not name.strip() or name.strip() == current:
            return
        name = name.strip()
        siblings = children if branch else {k: v[1] for k, v in self.lines.items() if v[0] == n}
        if any(k != key and v.casefold() == name.casefold() for k, v in siblings.items()):
            messagebox.showinfo('Rename', 'This name already exists.', parent=self.app.root)
            return
        self.choose(n)
        self.save('names', key, name)

    def delete_local(self):
        row = self.data['extra'].get(self.key)
        name = self.data['names'].get(self.key) or (row and row['name'])
        if row and messagebox.askyesno('BESSY II', f"Delete {name} and its local branches? "
                                      'The RML files will be kept.', parent=self.app.root):
            self.save('extra', self.key, None, row['parent'])

    def relocate(self):
        parent = self.parent
        n,name,_ = self.lines[parent]
        target = simpledialog.askinteger('BESSY II',f'Move {name} and all branches to section',
                                         initialvalue=n,minvalue=1,maxvalue=16,parent=self.app.root)
        if target and target != n:
            self.choose(target)
            self.save('moved',parent,target)
