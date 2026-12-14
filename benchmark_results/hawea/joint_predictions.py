"""Score later heads and summarise realised pumping impacts and predictive EOFs."""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from joint_adjoint import RESULT
from joint_results import save
from joint_run import FLUX, SITES


def intervals(x, sd):
    """Central 80% bands of a finite mixture, with identical Gaussian noise per site."""
    if sd is None:
        return tuple(np.quantile(x, [0.1, 0.9], axis=0))
    out = []
    for q in (0.10, 0.90):
        lo = x.min(axis=0) - 10 * sd
        hi = x.max(axis=0) + 10 * sd
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            low = ndtr((mid - x) / sd).mean(axis=0) < q
            lo = np.where(low, mid, lo)
            hi = np.where(low, hi, mid)
        out.append(0.5 * (lo + hi))
    return tuple(out)


def distance(d, sig):
    if sig is None:
        return np.abs(d)
    return d * (2 * ndtr(d / sig) - 1) + sig * np.sqrt(2 / np.pi) * np.exp(
        -0.5 * (d / sig) ** 2
    )


def scores(draws, obs, sigma):
    """Use the same valid observations for all methods and both interval conventions."""
    cols = []
    rows = []
    actual = obs.to_numpy()
    for label, x in draws.items():
        avg = np.mean(x, axis=0)
        diff = avg - actual
        out = pd.DataFrame(
            {
                "scenario": label,
                "week_ending": np.repeat(obs.index, len(SITES)),
                "site": np.tile(SITES, len(obs)),
                "measured": actual.ravel(),
                "mean": avg.ravel(),
                "sd": np.std(x, axis=0, ddof=int(len(x) > 1)).ravel(),
            }
        )
        for kind, sig in [("model", None), ("observation", sigma)]:
            lo, hi = intervals(x, sig)
            out[kind + "_low80"] = lo.ravel()
            out[kind + "_high80"] = hi.ravel()
            width = hi - lo
            inside = (lo <= actual) & (actual <= hi)
            a = distance(x - actual, sig).mean(axis=0)
            c = distance(
                x[:, None] - x[None, :], None if sig is None else np.sqrt(2.0) * sig
            ).mean(axis=(0, 1))
            crps = a - 0.5 * c
            loss = width + 10 * (
                np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
            )
            for j, key in enumerate(["all", *SITES]):
                idx = np.isfinite(actual)
                if j:
                    idx &= np.arange(actual.shape[1]) == j - 1
                if not idx.any():
                    continue
                rows.append(
                    {
                        "scenario": label,
                        "interval": kind,
                        "site": key,
                        "n": idx.sum(),
                        "rmse_m": np.sqrt(np.mean(diff[idx] ** 2)),
                        "bias_m": diff[idx].mean(),
                        "inside": inside[idx].sum(),
                        "coverage80": inside[idx].mean(),
                        "width_m": width[idx].mean(),
                        "interval_score_m": loss[idx].mean(),
                        "crps_m": crps[idx].mean(),
                    }
                )
        cols.append(out)
    return pd.concat(cols, ignore_index=True), pd.DataFrame(rows)


def modes(values, names, dates, prefix, folder=RESULT):
    # Centre across members at each time and site. Keep the original physical units in the loadings.
    m = len(values)
    x = values.reshape(m, -1)
    sd = x.std(axis=0, ddof=1)
    keep = sd > max(1e-9, 1.0e-9 * sd.max())
    Z = (x[:, keep] - x[:, keep].mean(axis=0)) / sd[keep]
    u, s, vt = np.linalg.svd(Z / np.sqrt(m - 1), full_matrices=False)
    r = np.sum(s > s[0] * 1.0e-10)
    load = np.zeros((x.shape[1], r))
    load[keep] = vt[:r].T * s[:r] * sd[keep, None]
    np.testing.assert_allclose(
        np.linalg.norm(load, axis=1)[keep], sd[keep], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        np.sqrt(m - 1) * u[:, :r] @ load[keep].T,
        x[:, keep] - x[:, keep].mean(axis=0),
        atol=1e-6,
    )
    frac = s[:r] ** 2 / (s @ s)
    np.savez_compressed(
        folder / (prefix + "_modes.npz"),
        names=names,
        dates=np.array(dates, dtype=str),
        mean=x.mean(axis=0),
        load=load,
        scores=u[:, :r] * np.sqrt(m - 1),
        keep=keep,
        sd=sd,
    )
    return pd.DataFrame(
        {
            "output": prefix,
            "mode": np.arange(r) + 1,
            "fraction": frac,
            "cumulative": frac.cumsum(),
            "retained_columns": keep.sum(),
            "total_columns": len(keep),
        }
    )


def statistics(x):
    lo, med, hi = np.quantile(x, [0.1, 0.5, 0.9])
    return {
        "mean": np.mean(x),
        "sd": np.std(x, ddof=1),
        "q10": lo,
        "median": med,
        "q90": hi,
    }


def calibrated_intervals(data):
    # Only the directly simulated rows. Seasonal summaries have zero PEST weight.
    t = pd.read_csv(RESULT / "observations.csv").iloc[
        : data["selected_prediction"].shape[1]
    ]
    out = t[["name", "group", "site", "nper", "measured", "weight", "joint"]].copy()
    for key in ("start", "selected"):
        x = data[key + "_prediction"]
        lo, hi = intervals(x, None)
        out[key + "_low80"] = lo
        out[key + "_high80"] = hi
        out[key + "_mean"] = x.mean(axis=0)
        out[key + "_sd"] = x.std(axis=0, ddof=1)
    save(out, "calibration_intervals")


def spread(ensembles):
    # Use finite-population spread for all comparisons, including the four fixed years.
    with np.load(RESULT / "reference.npz") as a:
        groups = {**ensembles, "forcing_only": a["heads"]}
    rows = []
    for key, x in groups.items():
        v = np.var(x, axis=0)
        for j, site in enumerate([*SITES, "all"]):
            s = v[:, j] if j < len(SITES) else v
            rows.append(
                {
                    "case": key,
                    "site": site,
                    "n_models": len(x),
                    "n_values": s.size,
                    "rms_spread_m": np.sqrt(np.mean(s)),
                    "mean_spread_m": np.sqrt(s).mean(),
                }
            )
    save(pd.DataFrame(rows), "spread")


def predictions(data):
    calibrated_intervals(data)
    obs = pd.read_csv("later_heads.csv", index_col="week_ending")[SITES]
    sigma = (
        pd.read_csv("heads.csv").groupby("site").sigma.median().loc[SITES].to_numpy()
    )
    ensembles = {k: data[k + "_heads"] for k in ("start", "hybrid", "analogue")}
    spread(ensembles)
    frame, s = scores(ensembles, obs, sigma)
    save(frame, "later_predictions")
    save(s, "later_scores")
    # Split by contiguous halves to keep each half balanced over the forcing years.
    n = len(ensembles["hybrid"])
    for part, ix in [("first", slice(None, n // 2)), ("last", slice(n // 2, None))]:
        _, half = scores({k: v[ix] for k, v in ensembles.items()}, obs, sigma)
        half["part"] = part
        if part == "first":
            split = half
        else:
            split = pd.concat([split, half], ignore_index=True)
    save(split, "later_split")
    print(s[s.site == "all"].to_string(index=False))
    drop = data["hybrid_heads"] - data["pump_heads"]
    base = data["hybrid_flux"]
    pumped = data["pump_flux"]
    flows = pumped - base
    rows = []
    for key, columns in [
        ("repeat", base),
        ("increased_pumping", pumped),
        ("difference", flows),
        ("analogue", data["analogue_flux"]),
    ]:
        net = columns[:, :, 5:11].sum(axis=-1)
        for name, x in [*zip(FLUX, columns.transpose(2, 0, 1)), ("net_stream", net)]:
            rows.append(
                dict(
                    scenario=key,
                    quantity=name,
                    unit="m3/day",
                    **statistics(x.mean(axis=1)),
                )
            )
    for j, name in enumerate(SITES):
        rows.append(
            dict(
                scenario="drawdown",
                quantity=name,
                unit="m",
                **statistics(drop[:, :, j].mean(axis=1)),
            )
        )
        rows.append(
            dict(
                scenario="peak_drawdown",
                quantity=name,
                unit="m",
                **statistics(drop[:, :, j].max(axis=1)),
            )
        )
    table = pd.DataFrame(rows)
    save(table, "impacts")
    spec = []
    for name, arr, keys in [
        ("heads", ensembles["hybrid"], SITES),
        ("analogue", ensembles["analogue"], SITES),
        ("drawdown", drop, SITES),
        ("stream", base[:, :, 5:11], FLUX[5:11]),
        ("budget", base[:, :, :11], FLUX[:11]),
        ("budget_change", flows[:, :, :11], FLUX[:11]),
    ]:
        spec.append(modes(arr, keys, obs.index, name))
    save(pd.concat(spec), "spectrum")
    # Timewise statistics, with each member paired to itself in the pumping scenario.
    rows = []
    for label, arr, keys in [
        ("baseline", base, FLUX),
        ("pump", pumped, FLUX),
        ("change", flows, FLUX),
        ("drawdown", drop, SITES),
    ]:
        for j, name in enumerate(keys):
            for w, date in enumerate(obs.index):
                rows.append(
                    dict(
                        scenario=label,
                        quantity=name,
                        week_ending=date,
                        unit="m" if label == "drawdown" else "m3/day",
                        **statistics(arr[:, w, j]),
                    )
                )
    save(pd.DataFrame(rows), "weekly_impacts")
