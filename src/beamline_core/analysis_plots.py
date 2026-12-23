"""Plot and export the same quantities. All data operations use physical coordinates."""

import numpy as np
from .science import pareto

METRICS = dict(
    beamline_flux="Flux [ph/s per 0.1% BW]",
    resolving_power="E / ΔE",
    spot_hor_um="X FWHM [µm]",
    spot_ver_um="Y FWHM [µm]",
    transmission_percent="Transmission [%]",
    other_harmonics_pct="Other source harmonics [%]",
    axuv_current_A="AXUV [A]",
    gaasp_current_A="GaAsP [A]",
)
VIEWS = (
    "Profiles",
    "Footprint",
    "Difference",
    "Convergence",
    "Polarization",
    "Harmonics",
    "Energy curves",
    "Energy map",
    "Pareto",
    "Timing",
    "Scan difference",
    "Coherence model",
    "Enclosed flux",
)


def footprint(bundle):
    p = bundle["metadata"].get("experiment_point", {}).get("footprint")
    if not p or not p.get("density"):
        raise ValueError("Trace a point with footprints first.")
    name = next(iter(p["density"]))
    return np.array(p["density"][name], float), np.array(p["extent"], float), name


def overlaps(edges, target):
    return np.maximum(
        0.0,
        np.minimum(target[1:, None], edges[1:])
        - np.maximum(target[:-1, None], edges[:-1]),
    )


def integrate(z, extent, box):
    x, y = (
        np.linspace(*extent[i : i + 2], n + 1) for i, n in zip((0, 2), z.shape[::-1])
    )
    return float(
        (overlaps(y, np.array(box[2:])) @ z @ overlaps(x, np.array(box[:2])).T).item()
    )


def diff(a, b):
    za, ea, na = footprint(a)
    zb, eb, nb = footprint(b)
    if na != nb:
        raise ValueError("Choose footprints from the same tracer.")
    grid = []
    for i, n in zip((0, 2), za.shape[::-1]):
        grid.append(np.linspace(min(ea[i], eb[i]), max(ea[i + 1], eb[i + 1]), n + 1))

    def rebin(z, ext):
        wx, wy = [
            overlaps(np.linspace(*ext[i : i + 2], n + 1), t)
            for i, n, t in zip((0, 2), z.shape[::-1], grid)
        ]
        return wy @ z @ wx.T / (np.diff(grid[1])[:, None] * np.diff(grid[0]))

    return (
        rebin(zb, eb) - rebin(za, ea),
        [v for t in grid for v in (t[0], t[-1])],
        "B − A",
    )


def matched(a, b, key):
    """Match only measured coordinates, never interpolate between harmonic branches."""

    def index(bundle):
        pgm = bundle["metadata"].get("scan_axis") == "energy_c"
        result = {}
        for r in bundle["exact_values"]:
            if r.get(key) is None or not np.isfinite(r[key]):
                continue
            coord = (r["energy_eV"], r["cff"] if pgm else None, r.get("harmonic"))
            if coord in result:
                raise ValueError("Ambiguous scan. More than one row at a coordinate.")
            result[coord] = r[key]
        return result

    x, y = index(a), index(b)
    rows = [
        [*coord, v, y[coord], y[coord] - v, 100 * (y[coord] - v) / v if v else None]
        for coord, v in x.items()
        if coord in y
    ]
    if not rows:
        raise ValueError("No common energy, c and harmonic with a finite metric.")
    return rows


def visibility(z, extent, energy):
    """Incoherent secondary source model. Baseline divided by propagation distance."""
    result = []
    wavelength_mm = 1.239841984e-3 / energy
    for i, axis in enumerate(("X", "Y")):
        flux = z.sum(axis=i)
        if flux.sum() <= 0:
            raise ValueError("Empty image.")
        edges = np.linspace(*extent[2 * i : 2 * i + 2], len(flux) + 1)
        step = edges[1] - edges[0]
        # Fourier transform of piecewise constant intensity up to sampling Nyquist.
        n = 16 * len(flux)
        freq = np.fft.rfftfreq(n, step)
        modulus = np.abs(np.fft.rfft(flux, n)) / flux.sum() * np.sinc(freq * step)
        result.append((axis, freq * wavelength_mm * 1e6, modulus))
    return result


def draw(fig, bundles, view, key, measurement=None, cmap="inferno"):
    fig.clear()
    rows = bundles[0]["exact_values"]
    if not len(rows):
        raise ValueError("Open a completed result.")
    data = []
    axes = []
    maps = {}
    labels = []
    if view in (
        "Profiles",
        "Enclosed flux",
        "Convergence",
        "Polarization",
        "Harmonics",
        "Coherence model",
    ):
        if any(len(b["exact_values"]) != 1 for b in bundles):
            raise ValueError(
                "This view requires a single point. Use Trace point for each result."
            )
    if view in ("Polarization", "Harmonics", "Coherence model"):
        bundles = bundles[:1]
    for tag, b in zip("AB", bundles):
        r = b["exact_values"][0]
        from pathlib import Path

        name = Path(b["metadata"]["config"]["rml_path"]).stem
        coord = f" · {r['energy_eV']:g} eV" if len(b["exact_values"]) == 1 else ""
        if coord and b["metadata"].get("scan_axis") == "energy_c":
            coord += f" · c={r['cff']:g}"
        labels.append(f"{tag}  {name}{coord}")
    fig.suptitle(
        ("\n" if sum(map(len, labels)) > 95 else "     /     ").join(labels),
        fontsize=11,
    )
    if view in ("Footprint", "Difference", "Energy map"):
        series = (
            [diff(*bundles)] if view == "Difference" and len(bundles) == 2 else None
        )
        if view == "Difference" and not series:
            raise ValueError("Load result B for the signed B − A difference.")
        if view == "Footprint":
            series = list(map(footprint, bundles))
        axes = fig.subplots(
            1, len(series or bundles), squeeze=False, sharex=True, sharey=True
        )[0].tolist()
        if series:
            data = [["Panel", "X [mm]", "Y [mm]", "Density [ph/s/mm²]"]]
            lim = max(np.max(np.abs(z)) for z, _, _ in series) or 1
            for tag, ax, (z, ext, title) in zip("AB", axes, series):
                delta = view == "Difference"
                image = ax.imshow(
                    z,
                    extent=ext,
                    origin="lower",
                    aspect="auto",
                    interpolation="nearest",
                    cmap="coolwarm" if delta else cmap,
                    vmin=-lim if delta else 0,
                    vmax=lim,
                )
                ax.set(
                    title=title if delta else tag + " · " + title,
                    xlabel="X [mm]",
                    ylabel="Y [mm]",
                )
                maps[ax] = (z, ext)
                x, y = [
                    np.linspace(*ext[i : i + 2], n + 1)
                    for i, n in zip((0, 2), z.shape[::-1])
                ]
                for j, k in np.ndindex(z.shape):
                    data.append(
                        [
                            title if delta else tag,
                            (x[k] + x[k + 1]) / 2,
                            (y[j] + y[j + 1]) / 2,
                            z[j, k],
                        ]
                    )
            unit = "Δ density [ph/s/mm²]" if delta else "Density [ph/s/mm²]"
        else:
            data = [["Panel", "Energy [eV]", "c", METRICS[key]]]
            vals = [
                r[key]
                for b in bundles
                for r in b["exact_values"]
                if r.get(key) is not None
            ]
            if not vals:
                raise ValueError(
                    "No values for this metric. Use a tagged undulator trace for harmonics."
                )
            for tag, ax, b in zip("AB", axes, bundles):
                pgm = b["metadata"].get("scan_axis") == "energy_c"
                points = [
                    [r["energy_eV"], r["cff"] if pgm else 0, r[key]]
                    for r in b["exact_values"]
                    if r.get(key) is not None
                ]
                if not points:
                    raise ValueError("Metric unavailable for " + tag)
                x, y, z = np.array(points).T
                image = ax.scatter(
                    x, y, c=z, cmap=cmap, marker="s", vmin=0, vmax=max(vals) or 1
                )
                ax.set(title=tag, xlabel="Energy [eV]", ylabel="c" if pgm else "")
                if not pgm:
                    ax.set_yticks([])
                data.extend([[tag, xv, yv if pgm else "", zv] for xv, yv, zv in points])
            unit = METRICS[key]
        fig.colorbar(image, ax=axes, label=unit, shrink=0.8)
    elif view == "Scan difference":
        if len(bundles) != 2:
            raise ValueError("Load result B for a paired scan comparison.")
        pairs = matched(*bundles, key)
        data = [
            [
                "Energy [eV]",
                "c",
                "H",
                "A " + METRICS[key],
                "B " + METRICS[key],
                "Δ",
                "Δ [%]",
            ],
            *pairs,
        ]
        for ax, i, label in zip(
            fig.subplots(2, 1, sharex=True),
            (5, 6),
            ("B − A · " + METRICS[key], "Change [%]"),
        ):
            groups = {}
            for row in pairs:
                if row[i] is not None:
                    groups.setdefault(tuple(row[1:3]), []).append((row[0], row[i]))
            for (c, h), pts in groups.items():
                ax.plot(
                    *zip(*sorted(pts)),
                    ".-",
                    label=("" if c is None else f"c={c:g}")
                    + ("" if not h else f" H{h}"),
                )
            ax.axhline(0, color=".45", lw=0.8)
            ax.set_ylabel(label)
            if 1 < len(groups) < 9:
                ax.legend(fontsize=8)
        ax.set_xlabel("Matched energies [eV]")
    elif view == "Coherence model":
        if len(rows) != 1:
            raise ValueError("Use a single point for this model.")
        z, extent, _ = footprint(bundles[0])
        data = [["Projection", "Baseline/distance [µrad]", "Visibility"]]
        ax = fig.subplots()
        for name, x, y in visibility(z, extent, rows[0]["energy_eV"]):
            ax.plot(x, y, label=name)
            data.extend([[name, u, v] for u, v in zip(x, y)])
        ax.set(
            title="Model only · footprint treated as an incoherent secondary source",
            xlabel="Baseline / propagation distance [µrad]",
            ylabel="Far-field visibility",
            ylim=(0, 1.05),
        )
        ax.legend()
    elif view == "Enclosed flux":
        data = [
            ["Panel", "Axis", "Fraction [%]", "Low [µm]", "High [µm]", "Width [µm]"]
        ]
        for k, ax in zip("xy", fig.subplots(1, 2)):
            for tag, b in zip("AB", bundles):
                p = b["exact_values"][0].get("profiles", {}).get(k)
                if not p:
                    raise ValueError("Trace a point with profiles first.")
                widths = []
                for pct in (50, 80, 90, 95):
                    lo, hi = p["intervals"][str(pct)]
                    data.append([tag, k, pct, lo, hi, hi - lo])
                    widths.append(hi - lo)
                ax.plot([50, 80, 90, 95], widths, "o-", label=tag)
            ax.set(
                xlabel="Enclosed photons [%]",
                ylabel=k.upper() + " · shortest interval [µm]",
            )
            ax.legend()
    elif view == "Profiles":
        axes = list(fig.subplots(2, 1))
        data = [["Panel", "Axis", "Position [µm]", "Normalized density"]]
        for tag, b in zip("AB", bundles):
            r = b["exact_values"][0]
            for k, ax in zip("xy", axes):
                p = r.get("profiles", {}).get(k)
                if not p:
                    raise ValueError(
                        "Run a new internal point trace with profile statistics."
                    )
                se = r.get(k + "_se_um")
                label = (
                    f"{tag} · {p['shape']} · FWHM {p['width']:.4g}"
                    + (f" ± {se:.2g}" if se is not None else "")
                    + " µm"
                )
                a, c = p["intervals"]["80"]
                (line,) = ax.plot(
                    p["x"], p["y"], label=label + f" · 80% in {c - a:.4g} µm"
                )
                ax.axvspan(a, c, alpha=0.09, color=line.get_color())
                ax.axhline(0.5, color="0.5", ls=":", lw=0.7)
                ax.set(xlabel=k.upper() + " [µm]", ylabel="Relative density")
                data.extend([[tag, k, x, y] for x, y in zip(p["x"], p["y"])])
                if tag == "A" and measurement is not None and measurement[0] == k:
                    x, y = measurement[1].T
                    if y.max() <= 0:
                        raise ValueError("Measurement needs a positive maximum.")
                    ax.plot(x, y / y.max(), "k.", label="Measurement")
                    data.extend([["Measured", k, u, v] for u, v in zip(x, y / y.max())])
                ax.legend(fontsize=8)
    elif view in ("Polarization", "Harmonics"):
        stages = dict(
            sorted(
                rows[0].get("stokes", {}).items(),
                key=lambda item: int(item[0].split()[0]),
            )
        )
        if not stages:
            raise ValueError("Run a new internal trace.")
        ax = fig.subplots()
        pos = np.arange(len(stages))
        keys = (
            ["Q", "U", "V"]
            if view == "Polarization"
            else sorted(set().union(*(s["orders"] for s in stages.values())), key=int)
        )
        if not keys:
            raise ValueError("No undulator order tags for this source.")
        bottom = np.zeros(len(pos))
        data = [
            [
                "A · first point",
                "S0 [ph/s]",
                *[k if view == "Polarization" else "H" + k + " [%]" for k in keys],
            ]
        ]
        display = keys
        if view == "Harmonics":
            display = [
                k
                for k in keys
                if max(s["orders"].get(k, 0) / s["S0"] for s in stages.values())
                >= 0.001
            ]
            if len(display) < len(keys):
                display = display + ["Other"]
        for k in display:
            if view == "Polarization":
                ax.plot([s[k] for s in stages.values()], pos, "o-", label=k + "/S0")
            else:
                h = np.array(
                    [100 * s["orders"].get(k, 0) / s["S0"] for s in stages.values()]
                )
                if k == "Other":
                    h = np.maximum(0, 100 - bottom)
                ax.barh(
                    pos,
                    h,
                    left=bottom,
                    label="Other (<0.1% each)" if k == "Other" else "H" + k,
                )
                bottom += h
        for name, s in stages.items():
            data.append(
                [
                    name,
                    s["S0"],
                    *[
                        s[k]
                        if view == "Polarization"
                        else 100 * s["orders"].get(k, 0) / s["S0"]
                        for k in keys
                    ],
                ]
            )
        ax.set_yticks(pos, list(stages), fontsize=8)
        ax.invert_yaxis()
        ax.set(
            title=f"A · {rows[0]['energy_eV']:g} eV",
            xlabel="Normalized Stokes · projected horizontal basis"
            if view == "Polarization"
            else "Source harmonics [% of transmitted flux]",
        )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1, 1),
            fontsize=8,
            ncol=1 + len(display) // 14,
        )
    elif view == "Timing":
        ax = fig.subplots()
        data = [["Panel", "Source [s]", "Transport [s]", "Total [s]", "Cache hits"]]
        for tag, b in zip("AB", bundles):
            p = [
                r["performance"]
                for r in b["exact_values"]
                if r.get("performance") and not r.get("cache_hit")
            ]
            if not p:
                raise ValueError("No new timings. Cached points are excluded.")
            data.append(
                [
                    tag,
                    *[
                        sum(t.get(k, 0) for t in p)
                        for k in (
                            "source_s",
                            "transport_s",
                            "total_s",
                            "source_cache_hits",
                        )
                    ],
                ]
            )
        left = 0
        for i, k in enumerate(("Source", "Transport", "Remaining"), 1):
            v = np.array([r[i] for r in data[1:]]) - (left if i == 3 else 0)
            ax.barh([r[0] for r in data[1:]], v, left=left, label=k)
            left = left + v
        ax.set_xlabel("Sum of recorded worker times [s]")
        ax.legend()
    else:
        ax = fig.subplots()
        data = [
            [
                "Panel",
                "Energy [eV]",
                "c",
                "Rays",
                METRICS[key],
                "Flux relative error",
                "Pareto",
                "E/ΔE",
                "X [µm]",
                "Y [µm]",
                "Flux [ph/s]",
            ]
        ]
        for tag, b in zip("AB", bundles):
            records = b["exact_values"]
            pgm = b["metadata"].get("scan_axis") == "energy_c"
            if view == "Convergence":
                status = records[0].get("statistics_status", "unknown")
                records = [
                    dict(
                        r, energy_eV=records[0]["energy_eV"], cff=records[0].get("cff")
                    )
                    for r in records[0].get("adaptive_trace_history", [])
                ]
            front = set(pareto(records)) if view == "Pareto" else set()
            grouped = {}
            for i, r in enumerate(records):
                c = r.get("cff") if pgm else None
                n = r.get("number_rays", r.get("actual_number_rays"))
                data.append(
                    [
                        tag,
                        r["energy_eV"],
                        c,
                        n,
                        r.get(key),
                        r.get("flux_relative_error"),
                        i in front if view == "Pareto" else "",
                        r.get("resolving_power"),
                        r.get("spot_hor_um"),
                        r.get("spot_ver_um"),
                        r.get("beamline_flux"),
                    ]
                )
                if view == "Pareto":
                    if r.get("resolving_power") and r.get("beamline_flux"):
                        grouped.setdefault(i in front, []).append(
                            (r["resolving_power"], r["beamline_flux"])
                        )
                elif r.get(key) is not None:
                    grouped.setdefault(c, []).append(
                        (n if view == "Convergence" else r["energy_eV"], r[key])
                    )
            if not grouped:
                raise ValueError("No suitable samples for " + tag + " and this metric.")
            for group, values in grouped.items():
                x, y = zip(*sorted(values))
                if view == "Pareto":
                    ax.scatter(
                        x,
                        y,
                        marker="*" if group else ".",
                        label=tag + (" · front" if group else " · other"),
                    )
                else:
                    suffix = (
                        status
                        if view == "Convergence"
                        else ""
                        if group is None
                        else f"c={group:g}"
                    )
                    ax.plot(
                        x, y, ".-" if tag == "A" else "x--", label=tag + " " + suffix
                    )
        if (
            view == "Energy curves"
            and measurement is not None
            and measurement[0] == key
        ):
            ax.plot(*measurement[1].T, "k.", label="Measured")
            data.extend(
                [
                    ["Measured", x, "", "", y, "", "", "", "", "", ""]
                    for x, y in measurement[1]
                ]
            )
        ax.set(
            xlabel={
                "Pareto": "E / ΔE",
                "Convergence": "Launched rays per estimate",
            }.get(view, "Energy [eV]"),
            ylabel=METRICS["beamline_flux" if view == "Pareto" else key],
        )
        if len(ax.lines) + len(ax.collections) < 10:
            ax.legend(fontsize=8)
        ax.grid(alpha=0.22)
    return data, maps
