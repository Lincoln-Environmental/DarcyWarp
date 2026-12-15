"""Check sensitivity to repeated survey levels and to local RML damping."""

import numpy as np
import pandas as pd

from twin_collect import LABELS, SOURCE, array, save
from twin_rml import RADII
from twin_sensitivity import OUT

SENSITIVE = ["h_g40_0008", "h_g40_0013", "h_g40_0039", "h_g40_0178"]


def audit(d, m, y, folder=OUT):
    """Retain all targets in fitting. Show the contribution of dry-sensitive rows."""
    t = d.t
    wells = t.h.copy()
    wells["top_m"] = d.m.model.interfaces[wells.k, wells.i, wells.j]
    wells["bottom_m"] = t.bot
    wells["dry_value_m"] = t.dry
    names = ["site", "group", "k", "i", "j", "measured"]
    focus = wells.loc[wells.site.isin(SENSITIVE)]
    rows = []
    ledger = pd.read_csv(SOURCE / "observations.csv")
    np.testing.assert_array_equal(ledger.name.to_numpy()[: len(wells)], wells.name)
    for name, sub in focus.groupby(names):
        ix = sub.index.to_numpy()
        base = sub.iloc[0]
        meta = dict(zip(names, name, strict=True)) | {
            "rows": len(ix),
            "weight": base.weight,
            "top_m": base.top_m,
            "bottom_m": base.bottom_m,
            "dry_value_m": base.dry_value_m,
            "target_minus_bottom_m": base.measured - base.bottom_m,
        }
        models = {"uniform": ledger.standard.to_numpy()[None, :]}
        for draw, label in LABELS.items():
            models[f"centre_{draw}"] = ledger[label].to_numpy()[None, :]
            models[f"members_{draw}"] = y[m.draw.to_numpy() == draw]
        for label, values in models.items():
            response = values[:, ix]
            dry = response == t.dry[ix]
            wet = response[~dry]
            e = response - t.y[ix]
            rows.append(
                {
                    **meta,
                    "model": label,
                    "members": len(response),
                    "dry_rows": dry.sum(),
                    "members_any_dry": dry.any(1).sum(),
                    "wet_mean_m": wet.mean() if len(wet) else np.nan,
                    "mean_phi": np.sum((e * t.w[ix]) ** 2, axis=1).mean(),
                }
            )
    save(rows, "survey_audit", folder)
    ix = t.t.site.isin(SENSITIVE[:2]).to_numpy()
    assert ix.sum() == 16
    contrast = []
    for label, values in (
        [("uniform", ledger.standard.to_numpy()[None, : t.number])]
        + [(f"centre_{draw}", array(f"jac_{draw}")["fine"][None, :]) for draw in LABELS]
        + [(f"members_{draw}", y[m.draw.to_numpy() == draw]) for draw in LABELS]
    ):
        phi = ((values - t.y) * t.w) ** 2
        mult = np.ones(t.number)
        for _, sub in focus[focus.site.isin(SENSITIVE[:2])].groupby(names):
            mult[sub.index] = 1 / len(sub)
        contrast.append(
            {
                "model": label,
                "members": len(values),
                "mean_phi": phi.sum(1).mean(),
                "two_bores_phi": phi[:, ix].sum(1).mean(),
                "remaining_phi": phi[:, ~ix].sum(1).mean(),
                "one_per_target_phi": (phi @ mult).mean(),
            }
        )
    save(contrast, "survey_effect", folder)


def spread(d, m, z, trials):
    """Reference covariance only, ignoring bounds and wet/dry switches."""
    R = d.L / d.unit
    inverse = np.linalg.inv(R)
    table = []
    rows = []
    for draw in LABELS:
        part = m.draw == draw
        jac = array(f"jac_{draw}")
        j = (d.t.w / d.unit)[:, None] * jac["J"] @ inverse
        s, v = np.linalg.svd(j, full_matrices=False)[1:]
        fraction = 1 / (1 + s**2)
        covariance = (v.T * fraction) @ v
        a = z[part] @ R.T
        initial = trials[(trials.draw == draw) & (trials.trial == 0)]
        final = trials[(trials.draw == draw) & trials.chosen]
        mean = np.sqrt(a.var(axis=0, ddof=1).sum())
        table.append(
            {
                "draw": draw,
                "parameters": d.n,
                "effective_dimension": (1 - fraction).sum(),
                "prior_rms_radius": np.sqrt(d.n),
                "linear_unbounded_rms_radius": np.sqrt(fraction.sum()),
                "empirical_rms_radius": mean,
                "median_initial_distance": initial.prior_distance.median(),
                "median_chosen_distance": final.prior_distance.median(),
                "first_at_radius": (initial.prior_distance > RADII[0] * 0.99).sum(),
                "first_worse_than_centre": (
                    m.loc[part, "initial_loss"] > m.loc[part, "centre_loss"]
                ).sum(),
            }
        )
        empirical = z[part].std(0, ddof=1)
        reference = np.sqrt((inverse @ covariance @ inverse.T).diagonal())
        for name, v0, v1 in zip(d.names, reference, empirical, strict=True):
            rows.append(
                {
                    "draw": draw,
                    "parameter": name,
                    "linear_sd_transformed": v0,
                    "sample_sd_transformed": v1,
                    "sd_ratio": v1 / v0,
                }
            )
    save(table, "spread")
    save(rows, "control_spread")
