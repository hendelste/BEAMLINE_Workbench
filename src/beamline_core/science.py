"""Photon-weighted analysis of a point. Only JSON-native summaries leave the worker."""

import math
import numpy as np
from .widths import _point_width, _point_effective_samples


def enclosed(x, w):
    """Shortest interval containing the requested empirical photon fraction."""
    order = np.argsort(x)
    x = x[order]
    c = np.r_[0.0, np.cumsum(w[order])]
    c /= c[-1]
    result = {}
    for pct in (50, 80, 90, 95):
        targets = c[:-1] + pct / 100.0
        end = np.searchsorted(c, targets)
        end = end[end <= len(x)] - 1
        i = int(np.argmin(x[end] - x[: len(end)]))
        result[str(pct)] = [float(x[i]), float(x[end[i]])]
    return result


def profile(x, w):
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    valid = (w > 0) & np.isfinite(x) & np.isfinite(w)
    x, w = x[valid], w[valid]
    if not len(x) or np.ptp(x) <= 0:
        return {}
    intervals = enclosed(x, w)
    # Display the core without letting outliers set the bin width.
    a, b = intervals["95"]
    span = b - a
    if not span > 0:
        return {}
    y, edges = np.histogram(x, 180, (a - 0.35 * span, b + 0.35 * span), weights=w)
    centers = (edges[1:] + edges[:-1]) / 2
    z = gaussian_filter1d(y, 3.0)
    z /= z.max()
    peaks = find_peaks(z, prominence=0.16, height=0.28, distance=9)[0]
    middle = np.average(x, weights=w)
    sigma = math.sqrt(np.average((x - middle) ** 2, weights=w))
    width = _point_width(x, w, pad_empty_edges=True)
    shape = "Single peak"
    if _point_effective_samples(w) < 80:
        shape = "Low statistics"
    elif len(peaks) > 1:
        shape = "Multiple peaks"
    elif abs(middle - centers[z.argmax()]) > 0.35 * sigma:
        shape = "Asymmetric"
    elif width > 2.85 * sigma:
        shape = "Flat / aperture-like"
    elif width < 1.8 * sigma:
        shape = "Core with tails"
    elif abs(width / sigma - 2.355) < 0.2:
        shape = "Gaussian-like"
    return dict(
        intervals=intervals,
        shape=shape,
        x=centers.tolist(),
        y=z.tolist(),
        peak=float(centers[z.argmax()]),
        width=float(width),
    )


def jackknife(x, w, groups, energy=None, window=None):
    """Delete one independent scramble at a time. Return one standard error."""
    values = []
    for group in range(4):
        keep = groups != group
        if keep.all():
            return None
        width = _point_width(
            x[keep], w[keep], pad_empty_edges=energy is None, window=window
        )
        if not math.isfinite(width) or width <= 0:
            return None
        values.append(energy / width if energy is not None else width * 1000)
    return float(np.std(values) * math.sqrt(3))


class Diagnostics:
    def __init__(self, full):
        self.full = full
        self.stages = {}
        self.seconds = {}
        self.wings = []

    def record(self, element, packets, n, polarization, axis, ev_joule):
        if not len(packets.energy):
            return
        w = packets.watts * n / (packets.energy * ev_joule)
        # Horizontal reference perpendicular to propagation and global -Y.
        s = axis(packets.direction, np.array([0.0, -1.0, 0.0]))
        fs, uv = polarization(packets, s)
        values = np.array([w.sum(), w @ (2 * fs - 1), w @ uv.real, w @ uv.imag])
        name = f"{element['index']} · {element['name']}"
        total, orders = self.stages.setdefault(name, (np.zeros(4), {}))
        total += values
        if packets.undulator_order is not None:
            sums = np.bincount(packets.undulator_order.astype(int), w)
            for i in np.flatnonzero(sums):
                orders[str(i)] = orders.get(str(i), 0.0) + float(sums[i])

    def finish(self, hits, groups, stats, nominal, harmonic, batches, cancel):
        n = stats["actual_number_rays"]
        stages = {}
        for name, (v, h) in self.stages.items():
            if v[0] > 0:
                stages[name] = dict(
                    S0=float(v[0] / n),
                    Q=float(v[1] / v[0]),
                    U=float(v[2] / v[0]),
                    V=float(v[3] / v[0]),
                    orders={k: value / n for k, value in h.items()},
                )
        stats["stokes"] = stages
        if not len(hits):
            return
        last = next(reversed(stages.values()), None)
        if last and harmonic and last["orders"]:
            stats["other_harmonics_pct"] = 100 * max(
                0.0, 1.0 - last["orders"].get(str(int(harmonic)), 0.0) / last["S0"]
            )
        if not self.full:
            return
        w = hits[:, 3]
        stats["profiles"] = {}
        for i, k in enumerate(("x", "y")):
            cancel()
            stats["profiles"][k] = profile(1000 * hits[:, i], w)
            stats[k + "_se_um"] = jackknife(hits[:, i], w, groups)
        if stats.get("resolution_window_pct"):
            energies, weights, reps = [hits[:, 2]], [w], [groups]
            for index, spectrum, group in self.wings:
                energies.append(spectrum[:, 0])
                weights.append(spectrum[:, 1] * batches[index][0] / n)
                reps.append(group)
            half = nominal * stats["resolution_window_pct"] / 200
            stats["rp_se"] = jackknife(
                np.concatenate(energies),
                np.concatenate(weights),
                np.concatenate(reps),
                nominal,
                (nominal - half, nominal + half),
            )


def pareto(rows):
    """Maximise flux and resolution while minimising spot area and optional power."""
    power = all("power_W" in row for row in rows)
    criteria = ["beamline_flux", "resolving_power", "spot_hor_um", "spot_ver_um"]
    if power:
        criteria.append("power_W")
    x = np.array([[r.get(k) for k in criteria] for r in rows], float)
    if not len(x):
        return []
    valid = np.isfinite(x).all(axis=1) & (x > 0).all(axis=1)
    x[:, 2] *= x[:, 3]
    x = np.delete(x, 3, axis=1)
    x[:, :2] *= -1
    front = []
    for i in np.where(valid)[0][np.argsort(x[valid, 0])]:
        if front:
            others = x[front]
            if ((others <= x[i]).all(axis=1) & (others < x[i]).any(axis=1)).any():
                continue
            remove = (others >= x[i]).all(axis=1) & (others > x[i]).any(axis=1)
            front = [j for j, drop in zip(front, remove) if not drop]
        front.append(int(i))
    return front
