"""Physical axis labels and missing-value explanations for scan figures."""
import numpy as np

from .widths import MIN_WIDTH_EFFECTIVE_SAMPLES


def surface_coordinates(values, scale):
    values = np.asarray(values, dtype=float)
    if str(scale).lower() == "log" and np.all(values > 0):
        return np.log10(values)
    return values


def surface_ticks(ax, axis, values, scale):
    if str(scale).lower() != "log" or np.min(values) <= 0:
        return False
    ticks = np.geomspace(np.min(values), np.max(values), min(len(values), 5))
    getattr(ax, "set_" + axis + "ticks")(np.log10(ticks), [f"{v:.5g}" for v in ticks])
    return True


def missing_metric(bundle, field):
    if field not in ("resolving_power", "spot_hor_um", "spot_ver_um"):
        return None
    if np.any(np.isfinite(bundle["fields"].get(field, np.nan))):
        return None
    if field == "resolving_power" and bundle["metadata"].get("resolution_note"):
        return bundle["metadata"]["resolution_note"]
    counts = [row.get("effective_sample_size") for row in bundle.get("exact_values") or ()]
    counts = [x for x in counts if x is not None and np.isfinite(x)]
    if not counts:
        return None
    if max(counts) < MIN_WIDTH_EFFECTIVE_SAMPLES:
        return f"FWHM unavailable · fewer than {MIN_WIDTH_EFFECTIVE_SAMPLES} effective rays. Increase sampling."
    return "FWHM unavailable · check profile span and both half-height crossings."


def width_status(metadata, matrices, recorded, ci, ei):
    missing = [label for key, label in (("spot_hor_um", "X"), ("spot_ver_um", "Y"),
                                        ("resolving_power", "E/dE"))
               if key in matrices and not np.isfinite(matrices[key][ci, ei])]
    notes = []
    if "E/dE" in missing and metadata.get("resolution_note"):
        missing.remove("E/dE")
        notes.append("E/dE not applicable to fixed optics")
    if missing:
        effective = recorded.get("effective_sample_size")
        reason = "check profile span and half-height crossings"
        if effective is not None and effective < MIN_WIDTH_EFFECTIVE_SAMPLES:
            reason = "low effective sample size"
        notes.append(", ".join(missing) + " unavailable - " + reason)
    return " / ".join(notes) or "available"
