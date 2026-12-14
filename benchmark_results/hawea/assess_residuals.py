"""Sensitivity to correlated model discrepancy estimated only from calibration."""

import numpy as np
import pandas as pd

from assess_audit import WINDOWS, noise_scales, observed
from assess_tangent import OUT, save
from joint_adjoint import RESULT
from joint_predictions import scores
from joint_run import SITES


def residuals():
    obs = pd.read_csv(RESULT / "observations.csv")
    obs = obs[obs.group.isin(["h_hf", "h_hf_riv"])].copy()
    obs["error"] = obs.measured - obs.joint
    r = obs.pivot(index="nper", columns="site", values="error")[SITES].dropna()
    assert len(r) == 138 and np.all(np.diff(r.index) == 1)
    cov = r.cov()
    cov.index.name = "site"
    save(cov.reset_index(), "residual_covariance")
    save(
        pd.DataFrame(
            {
                "site": SITES,
                "sigma": noise_scales(),
                "mean": r.mean().values,
                "sd": r.std().values,
                "lag1": [r[c].autocorr() for c in SITES],
                "first": int(r.index.min()),
                "last": int(r.index.max()),
            }
        ),
        "residual_source",
    )
    return (r - r.mean()).values


def blocks(r, length, n, seed=5619):
    """Circular block bootstrap. All sites share the same indices."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, len(r), (n, (86 + length - 1) // length))
    stride = np.arange(length)
    idx = (start[:, :, None] + stride) % len(r)
    return r[idx.reshape(n, -1)[:, :86]]


def marginal(values, history, actual):
    """Exact equal-weight mixture of all members and past errors at one site."""
    x = (values[:, None, :] + history[None, :, None]).reshape(-1, len(actual))
    x.sort(axis=0)
    n = len(x)
    lo, hi = np.quantile(x, [0.1, 0.9], axis=0)
    # Half the mean pairwise absolute distance via sorted ranks.
    rank = 2.0 * np.arange(n) + (1 - n)
    crps = np.abs(x - actual).mean(axis=0) - (rank @ (x - x[0])) / n**2
    return pd.DataFrame(
        {
            "mean": x.mean(axis=0),
            "measured": actual,
            "low80": lo,
            "high80": hi,
            "crps_m": crps,
            "interval_score_m": hi
            - lo
            + 10 * (np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)),
            "inside": (lo <= actual) & (actual <= hi),
        }
    )


def compare_marginals(history):
    """Score the same discrepancy distribution without block sampling noise."""
    obs = observed().iloc[:52]
    with np.load(OUT / "ensemble.npz") as x:
        fields = {
            "hybrid16": x["predicted_forcing"][:16],
            "hybrid24": x["predicted_forcing"][:24],
            "hybrid128": x["predicted_forcing"],
            "ies16": x["ies_forcing"],
            "global16": x["global_forcing"],
        }
    rows, results = [], []
    for method, field in fields.items():
        tables = []
        for j, site in enumerate(SITES):
            ok = obs[site].notna()
            t = marginal(
                field[:, :52, j][:, ok], history[:, j], obs.loc[ok, site].to_numpy()
            )
            tables.append(t.assign(method=method, site=site, week_ending=obs.index[ok]))
        all_sites = pd.concat(tables, ignore_index=True)
        results.append(all_sites)
        for site, data in [("all", all_sites), *all_sites.groupby("site")]:
            rows.append(
                {
                    "method": method,
                    "site": site,
                    "n": len(data),
                    "members": len(field),
                    "histories": len(history),
                    "inside": data.inside.sum(),
                    "coverage80": data.inside.mean(),
                    "width_m": (data.high80 - data.low80).mean(),
                    "crps_m": data.crps_m.mean(),
                    "interval_score_m": data.interval_score_m.mean(),
                    "rmse_m": np.sqrt(((data["mean"] - data.measured) ** 2).mean()),
                }
            )
    save(pd.concat(results, ignore_index=True), "marginal_predictions")
    save(pd.DataFrame(rows), "marginal_scores")


def analyse():
    r = residuals()
    compare_marginals(r)
    with np.load(OUT / "ensemble.npz") as x:
        physical = {"hybrid": x["predicted"], "combined": x["predicted_forcing"]}
    obs = observed()
    rows = []
    tables = []
    for size in (4, 13, 26):
        draws = blocks(r, size, 128)
        values = {k: x + draws for k, x in physical.items()}
        for name, (i, j) in WINDOWS.items():
            p, t = scores(
                {k: v[:, i:j] for k, v in values.items()}, obs.iloc[i:j], noise_scales()
            )
            t = t[t.interval == "model"].copy()
            t["interval"] = "resampled_residual"
            t["block_weeks"] = size
            t["period"] = name
            rows.append(t)
            if name == "all" and size == 13:
                p = p[[k for k in p if not k.startswith("observation_")]]
                tables.append(p)
    save(pd.concat(rows), "residual_scores")
    save(pd.concat(tables), "residual_predictions")


if __name__ == "__main__":
    analyse()
