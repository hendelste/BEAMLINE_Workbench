"""Analysis window. Plotting is read-only. Recalculations require explicit action."""

import csv
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import RectangleSelector, MultiCursor
from .analysis_plots import draw, integrate, VIEWS, METRICS
from .analysis_sessions import Sessions
from .results import load_result
from .studies import trials


class Lab(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title("Analysis · Beamline Workbench")
        self.geometry(
            f"{min(1150, self.winfo_screenwidth() - 60)}x{min(800, self.winfo_screenheight() - 90)}"
        )
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        self.status = tk.StringVar(self)
        self.view = tk.StringVar(self, "Profiles")
        self.metric = tk.StringVar(self, next(iter(METRICS.values())))
        self.palette = tk.StringVar(self, "inferno")
        self.bundles = []
        self.measurement = None
        self.widgets = []
        self.data = []
        self.book = ttk.Notebook(self)
        self.book.pack(fill="both", expand=True)
        ttk.Label(self, textvariable=self.status, wraplength=950).pack(
            anchor="w", padx=8, pady=4
        )
        self.plot = ttk.Frame(self.book)
        self.book.add(self.plot, text="Results & comparison")
        bar = self.bar(self.plot)
        self.buttons(
            bar,
            [
                ("Use current as A", self.current),
                ("Open A…", lambda: self.open(0)),
                ("Open B…", lambda: self.open(1)),
                ("Clear B", self.clear),
                ("Measurement…", self.measure),
                ("Clear measurement", self.unmeasure),
            ],
        )
        bar = self.bar(self.plot)
        for var, values, width in [
            (self.view, VIEWS, 16),
            (self.metric, list(METRICS.values()), 28),
            (self.palette, ["inferno", "magma", "coolwarm", "viridis", "turbo"], 11),
        ]:
            cb = ttk.Combobox(
                bar, state="readonly", textvariable=var, values=values, width=width
            )
            cb.pack(side="left", padx=2)
            cb.bind("<<ComboboxSelected>>", self.refresh)
        self.buttons(
            bar, [("Figure…", self.save), ("CSV…", lambda: self.csv(self.data))]
        )
        from matplotlib import rc_context, rcParamsDefault

        with rc_context(
            {
                k: rcParamsDefault[k]
                for k in (
                    "figure.facecolor",
                    "axes.facecolor",
                    "axes.edgecolor",
                    "axes.labelcolor",
                    "text.color",
                    "xtick.color",
                    "ytick.color",
                )
            }
        ):
            self.figure = Figure(layout="constrained", facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, self.plot)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.sessions = Sessions(self.book, self)
        self.book.add(self.sessions, text="Sessions & queue")
        self.setup_study()
        self.book.bind(
            "<<NotebookTabChanged>>",
            lambda _: self.refresh() if self.book.index("current") == 0 else None,
        )
        self.current()

    def bar(self, p):
        f = ttk.Frame(p)
        f.pack(fill="x", pady=3)
        return f

    def safe(self, func):
        try:
            func()
        except Exception as exc:
            self.status.set(str(exc))

    def buttons(self, p, items):
        for text, cmd in items:
            ttk.Button(p, text=text, command=lambda f=cmd: self.safe(f)).pack(
                side="left", padx=2
            )

    def current(self):
        if self.app.result is not None:
            self.bundles[:1] = [self.app.result]
        self.refresh()

    def clear(self):
        del self.bundles[1:]
        self.refresh()

    def open(self, index):
        if index > len(self.bundles):
            raise ValueError("Load result A first.")
        path = filedialog.askopenfilename(parent=self, filetypes=[("Result", "*.npz")])
        if path:
            self.bundles[index : index + 1] = [load_result(Path(path))]
            self.refresh()

    def key(self):
        return next(k for k, v in METRICS.items() if v == self.metric.get())

    def unmeasure(self):
        self.measurement = None
        self.refresh()

    def measure(self):
        from tkinter.simpledialog import askstring

        mode = askstring(
            "Measurement",
            "Enter X or Y for position [µm] and intensity, or E for energy [eV] and the selected metric. Two numeric columns, comma or space.",
            parent=self,
        )
        if not mode:
            return
        mode = mode.strip().lower()
        if mode not in ("x", "y", "e"):
            raise ValueError("Choose X, Y or E.")
        path = filedialog.askopenfilename(parent=self)
        if path:
            try:
                a = np.loadtxt(path, delimiter=",", ndmin=2)
            except ValueError:
                a = np.loadtxt(path, ndmin=2)
            if a.shape[1] != 2 or not np.isfinite(a).all() or len(a) < 2:
                raise ValueError(
                    "Expected two finite numeric columns and at least two rows."
                )
            self.measurement = (self.key() if mode == "e" else mode, a)
            self.view.set("Energy curves" if mode == "e" else "Profiles")
            self.refresh()

    def refresh(self, *_):
        from matplotlib import rc_context, rcParamsDefault

        for widget in self.widgets:
            if isinstance(widget, MultiCursor):
                widget.disconnect()
            else:
                widget.disconnect_events()
        self.widgets = []
        self.data = []
        self.figure.clear()
        try:
            if not self.bundles:
                raise ValueError(
                    "Trace a point, then click Use current as A. You can also open a saved NPZ."
                )
            with rc_context(
                {
                    k: rcParamsDefault[k]
                    for k in (
                        "axes.facecolor",
                        "axes.edgecolor",
                        "axes.labelcolor",
                        "axes.titlecolor",
                        "text.color",
                        "xtick.color",
                        "ytick.color",
                        "axes.prop_cycle",
                        "legend.facecolor",
                    )
                }
            ):
                self.data, maps = draw(
                    self.figure,
                    self.bundles,
                    self.view.get(),
                    self.key(),
                    self.measurement,
                    self.palette.get(),
                )
                self.canvas.draw()
            self.toolbar.update()

            def select(start, end):
                if self.toolbar.mode or start.xdata is None or end.xdata is None:
                    return
                box = sorted([start.xdata, end.xdata]) + sorted(
                    [start.ydata, end.ydata]
                )
                out = []
                for name, (z, ext) in zip("AB", maps.values()):
                    value = integrate(z, ext, box)
                    total = integrate(z, ext, ext)
                    label = f"{name} {value:.5g} ph/s"
                    if self.view.get() == "Difference":
                        label = f"Δ {value:.5g} ph/s"
                    elif total:
                        label += f" ({100 * value / total:.2f}% of image)"
                    out.append(label)
                self.status.set(
                    f"ROI {1000 * (box[1] - box[0]):.4g} × {1000 * (box[3] - box[2]):.4g} µm   ·   "
                    + "   ·   ".join(out)
                )

            for ax in maps:
                self.widgets.append(
                    RectangleSelector(ax, select, button=[1], useblit=True)
                )
            if len(maps) > 1:
                self.widgets.append(
                    MultiCursor(
                        self.canvas, list(maps), horizOn=True, color="cyan", lw=0.8
                    )
                )
            r = self.bundles[0]["exact_values"][0]
            text = "A · first point · " + str(
                r.get("statistics_status", "No quality assessment")
            )
            if r.get("rp_se") is not None:
                text += f"   ·   E/ΔE {r['resolving_power']:.5g} ± {r['rp_se']:.3g}"
            if self.view.get() == "Coherence model":
                text = "Model only. The footprint is assumed incoherent. This is not a prediction of actual beamline coherence."
            elif maps:
                text += "   ·   Drag a rectangle for integrated flux."
            elif self.view.get() == "Profiles":
                text += "   ·   Shading covers 80% of photons per projection. Dotted line at half maximum."
            elif self.view.get() == "Pareto":
                text += "   ·   Maximize flux and resolution, minimize FWHM area. CSV includes front membership."
            self.status.set(text)
        except Exception as exc:
            self.figure.clear()
            self.figure.text(
                0.5, 0.5, str(exc), ha="center", color="#173662", wrap=True
            )
            self.canvas.draw_idle()
            self.status.set(str(exc))

    def save(self):
        if not self.data:
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".pdf",
            filetypes=[("Vector PDF", "*.pdf"), ("SVG", "*.svg"), ("PNG", "*.png")],
        )
        if path:
            self.figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")

    def csv(self, data):
        if data:
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv")
            if path:
                with open(path, "w", encoding="utf-8-sig", newline="") as f:
                    csv.writer(f).writerows(data)

    def setup_study(self):
        p = ttk.Frame(self.book)
        self.book.add(p, text="Resolution & tolerances")
        ttk.Label(
            p,
            text="Use one internal point as A. Each row retraces its RML at fixed statistics. "
            "Sensitivity cases change one assumption at a time. They are not additive. "
            "Tolerance draws apply independent normal errors to each mirror, crystal and grating in its local frame. "
            "Seed 905. Enter zero draws for sensitivity only.",
            wraplength=850,
        ).pack(anchor="w", pady=8)
        bar = self.bar(p)
        self.study_vars = []
        for label, value in [
            ("Draws", "0"),
            ("Rotation σ around X [µrad]", "1"),
            ("Shift σ along Y [µm]", "1"),
        ]:
            ttk.Label(bar, text=label).pack(side="left")
            v = tk.StringVar(self, value)
            self.study_vars.append(v)
            ttk.Entry(bar, width=7, textvariable=v).pack(side="left")
        self.abort = threading.Event()
        self.running = False
        self.study = []
        self.buttons(
            self.bar(p),
            [
                ("Run study", self.run),
                ("Stop", self.abort.set),
                ("CSV…", lambda: self.csv(self.study)),
            ],
        )
        self.columns = [
            "#",
            "Case",
            "Rays",
            "Flux [ph/s]",
            "E/ΔE",
            "X [µm]",
            "Y [µm]",
            "X center [µm]",
            "Y center [µm]",
            "Flux rel. SE",
        ]
        self.table = ttk.Treeview(p, columns=self.columns, show="headings")
        scroll = ttk.Scrollbar(p, command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        for c in self.columns:
            self.table.heading(c, text=c)
            self.table.column(c, width=40 if c == "#" else 128 if c == "Case" else 95)
        self.table.pack(fill="both", expand=True)

    def run(self):
        if self.running or not self.bundles:
            raise ValueError("Load A and wait for any active study.")
        n, x, y = [v.get() for v in self.study_vars]
        args = (self.bundles[0], int(n), float(x), float(y))
        self.study = [self.columns]
        self.table.delete(*self.table.get_children())
        self.abort.clear()
        self.running = True
        events = queue.Queue()

        def cancel():
            if self.abort.is_set():
                raise InterruptedError("Study stopped.")

        def worker():
            try:
                for row in trials(*args, cancel):
                    events.put(row)
                events.put("Study complete.")
            except Exception as exc:
                events.put(f"Study ended · {exc}")

        def poll():
            while not events.empty():
                row = events.get()
                if isinstance(row, str):
                    self.running = False
                    if row == "Study complete." and len(self.study) > 5:
                        draws = np.asarray([r[3:7] for r in self.study[5:]], float)
                        valid = np.isfinite(draws[:, 0])
                        if valid.any():
                            low, mid, high = np.percentile(draws[valid, 0], [5, 50, 95])
                            row += f" Flux P5 / P50 / P95 = {low:.4g} / {mid:.4g} / {high:.4g} ph/s ({valid.sum()} of {len(draws)} draws)."
                            if valid.sum() < 40:
                                row += " Exploratory only. Few draws."
                    self.status.set(row)
                    return
                self.study.append(row)
                self.table.insert(
                    "",
                    "end",
                    values=[
                        f"{v:.5g}" if isinstance(v, float) else str(v) for v in row
                    ],
                )
            self.after(200, poll)

        self.status.set("Tracing working point A…")
        threading.Thread(target=worker, daemon=True).start()
        poll()
