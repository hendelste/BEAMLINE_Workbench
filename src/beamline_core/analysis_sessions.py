"""Named working copies and a sequential queue using the standard GUI worker."""

import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog
from .configuration import validate_config

LOCAL = {"output_dir", "diode_dir", "ray_executable"}


def snapshot(app, mode):
    config = {k: v.get() for k, v in app.variables.items() if k not in LOCAL}
    return dict(
        config=config,
        mode=mode,
        auto=sorted(app._rml_auto_fields),
        energy=app.point_energy.get(),
        c=app.point_c.get(),
        sampling=app.point_sampling.get(),
    )


def restore(app, item):
    from .workbench_gui import _SCAN_INTERNAL

    if app.busy:
        raise ValueError("Wait for the current calculation.")
    cfg = {
        k: v for k, v in item["config"].items() if k in app.variables and k not in LOCAL
    }
    path = Path(cfg["rml_path"])
    if path.suffix.lower() != ".rml" or not path.is_file():
        raise ValueError(f"Cannot locate {path}")
    app._activate_beamline_rml(path)
    if not app._scan_rml_document():
        raise ValueError("Beamline could not be loaded.")
    cfg.update({k: v.get() for k, v in app.variables.items() if k in LOCAL})
    app._set_config(cfg)
    app._rml_auto_fields = set(item.get("auto", [])).intersection(
        app.RML_CONTROL_FIELDS
    )
    app.scan_engine.set(_SCAN_INTERNAL)
    app.point_energy.set(item["energy"])
    app.point_c.set(item["c"])
    app.point_sampling.set(item["sampling"])
    validate_config(app._raw_config())


class Sessions(ttk.Frame):
    def __init__(self, parent, lab):
        super().__init__(parent)
        self.lab = lab
        self.app = lab.app
        self.items = []
        self.undo = []
        self.redo = []
        self.pending = []
        self.running = False
        self.kind = tk.StringVar(self, "Point")
        self.name = tk.StringVar(self)
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=6)
        ttk.Label(bar, text="Name").pack(side="left")
        ttk.Entry(bar, textvariable=self.name, width=20).pack(side="left")
        ttk.Combobox(
            bar,
            textvariable=self.kind,
            width=8,
            values=["Point", "Scan"],
            state="readonly",
        ).pack(side="left")
        self.buttons(
            bar,
            [
                ("Add current", self.add),
                ("Restore", self.apply),
                ("Remove", self.remove),
                ("Undo restore", lambda: self.back(self.undo, self.redo)),
                ("Redo", lambda: self.back(self.redo, self.undo)),
            ],
        )
        self.list = tk.Listbox(
            self, selectmode="extended", exportselection=False, height=7
        )
        self.list.pack(fill="both", expand=True)
        self.list.bind("<Double-1>", lambda e: self.lab.safe(self.apply))
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=6)
        self.buttons(
            bar,
            [
                ("Save session…", self.save),
                ("Open session…", self.load),
                ("Run selected", self.start),
                ("Stop queue", self.stop),
            ],
        )
        ttk.Label(
            self,
            text="Select multiple rows with Ctrl or Shift. Jobs run in list order with the internal tracer. "
            "Save stores this list and plot choices. Restore updates the main window.",
        ).pack(anchor="w")
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=6)
        ttk.Label(bar, text="Find current input").pack(side="left")
        search = ttk.Entry(bar)
        search.pack(side="left")
        self.inputs = ttk.Treeview(self, columns=("value",), height=6)
        self.inputs.heading("#0", text="Parameter")
        self.inputs.heading("value", text="Current input")
        self.inputs.pack(fill="both", expand=True)

        def find(*_):
            self.inputs.delete(*self.inputs.get_children())
            for k, v in sorted(self.app.variables.items()):
                if search.get().strip().lower().replace(" ", "_") in k.lower():
                    self.inputs.insert("", "end", text=k, values=(v.get(),))

        search.bind("<KeyRelease>", find)
        self.buttons(bar, [("Refresh", find)])
        find()

    def buttons(self, bar, pairs):
        for label, cb in pairs:
            ttk.Button(bar, text=label, command=lambda f=cb: self.lab.safe(f)).pack(
                side="left", padx=2
            )

    def update_list(self):
        self.list.delete(0, "end")
        for s in self.items:
            self.list.insert(
                "end",
                f"{s['name']}   ·   {Path(s['config']['rml_path']).name}   ·   {s['mode']}   "
                + (
                    f"{s['energy']} eV   c={s['c']}"
                    if s["mode"] == "Point"
                    else f"{s['config'].get('energy_min_ev')}–{s['config'].get('energy_max_ev')} eV"
                ),
            )

    def add(self):
        item = snapshot(self.app, self.kind.get())
        if not Path(item["config"]["rml_path"]).is_file():
            raise ValueError("Choose an RML first.")
        self.items.append(
            dict(item, name=self.name.get() or f"Job {len(self.items) + 1}")
        )
        self.update_list()
        self.list.selection_set("end")

    def remove(self):
        for i in reversed(self.list.curselection()):
            self.items.pop(i)
        self.update_list()

    def apply(self):
        item = self.items[self.list.curselection()[0]]
        self.undo.append(snapshot(self.app, self.kind.get()))
        self.redo.clear()
        restore(self.app, item)
        self.kind.set(item["mode"])

    def back(self, src, dst):
        if src:
            current = snapshot(self.app, self.kind.get())
            restore(self.app, src[-1])
            self.kind.set(src.pop()["mode"])
            dst.append(current)

    def save(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json")
        if path:
            Path(path).write_text(
                json.dumps(
                    dict(
                        schema=1,
                        jobs=self.items,
                        view=self.lab.view.get(),
                        metric=self.lab.metric.get(),
                        palette=self.lab.palette.get(),
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )

    def load(self):
        path = filedialog.askopenfilename(
            parent=self, filetypes=[("Session", "*.json")]
        )
        if path:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            if d.get("schema") != 1 or not isinstance(d.get("jobs"), list):
                raise ValueError("Unknown session format.")
            self.items = d["jobs"]
            self.update_list()
            self.lab.view.set(d["view"])
            self.lab.metric.set(d["metric"])
            self.lab.palette.set(d["palette"])
            self.lab.refresh()

    def start(self):
        if self.running or self.app.busy:
            raise ValueError("Worker already active.")
        self.pending = [self.items[i] for i in self.list.curselection()]
        if not self.pending:
            raise ValueError("Select at least one job.")
        self.undo.append(snapshot(self.app, self.kind.get()))
        self.redo.clear()
        self.running = True
        self.step()

    def step(self):
        if not self.pending:
            self.running = False
            self.lab.status.set("Queue completed.")
            return
        try:
            item = self.pending.pop(0)
            restore(self.app, item)
            self.lab.status.set("Running " + item["name"])
            self.previous = self.app.result
            self.app.start_calculation(
                point_action="point" if item["mode"] == "Point" else None
            )
            self.after(350, self.poll)
        except Exception as exc:
            self.running = False
            self.lab.status.set(f"Queue stopped · {exc}")

    def poll(self):
        if not self.running:
            return
        if self.app.busy:
            self.after(350, self.poll)
        elif self.app._scan_error_message.get() or self.app.result is self.previous:
            self.running = False
            self.lab.status.set("Queue stopped · " + self.app.status.get())
        else:
            self.step()

    def stop(self):
        if self.running:
            self.running = False
            self.pending.clear()
            if self.app.busy:
                self.app.cancel_calculation()
            self.lab.status.set("Queue stopped.")
