"""Independent lookup of timing, attainment, dryness, identifiability and hindcast checks."""

import numpy as np
import pandas as pd

from assess_tangent import DATES, OUT, TAG, WORK, save
from joint_adjoint import CACHE
from joint_fit import Fit
from joint_physics import NAMES
from joint_predictions import scores
from joint_run import SITES

WINDOWS = {"complete": (0, 52), "mixed": (52, 78), "repeated": (78, 86), "all": (0, 86)}


def observed():
    return pd.read_csv("later_heads.csv", index_col="week_ending")[SITES]


def noise_scales():
    return pd.read_csv("heads.csv").groupby("site").sigma.median().loc[SITES].to_numpy()


def deterministic():
    obs = observed()
    a = np.load(WORK / "later_100_fine.npz")
    b = np.load(CACHE / f"{TAG}_fine_repeat.npz")
    c = np.load(WORK / "later_100_response.npz")
    sources = {
        "repeat_end": b["heads"],
        "actual_end": a["ends"],
        "actual_mean": a["means"],
        "weekly_mean": c["means"],
    }
    predictions = []
    summaries = []
    for key, (lo, hi) in WINDOWS.items():
        collection = {k: x[None, lo:hi] for k, x in sources.items()}
        p, s = scores(collection, obs.iloc[lo:hi], noise_scales())
        s = s[s.interval == "observation"].copy()
        s["period"] = key
        summaries.append(s)
        if key == "all":
            predictions.append(p)
    df = pd.concat(summaries)
    save(df, "hindcast_scores")
    save(pd.concat(predictions), "hindcast")
    print(df[(df.site == "all") & (df.period == "complete")].to_string(index=False))


def river(a):
    m = a.dom
    z, _y, _J = a.start(TAG)
    m.set_field(*a.field(z))
    t = a.t
    states = np.load(CACHE / f"{TAG}_heads.npy", mmap_mode="r")
    records = []
    for g in pd.read_csv(OUT / "gaugings.csv").itertuples():
        p = g.period
        low, high = t.ranges[g.group - 1]
        times = np.cumsum(m.model.periods[p][1])
        idx = np.arange(7 * p - 6, 7 * p + 1)
        vals = []
        wet = []
        full = []
        inflow = []
        for step in idx:
            f = m.period(p)
            q, slope, _cross = m.leakage(f, states[step])
            vals.append(q[low:high].sum())
            full.append(q[low : 154 if g.group == 3 else high].sum())
            wet.append(np.count_nonzero(slope[low:high]))
            inflow.append(f.inflow[0] - q[:high].sum())
        assert abs(vals[4] - g.model_m3_day) < 1e-5
        obs_day = (pd.Timestamp(g.date) - DATES[p - 1]).days + 0.5
        approx = np.interp(obs_day, times, vals)
        records.append(
            {
                "period": p,
                "group": g.group,
                "target": g.archived_m3_day,
                "first": vals[0],
                "fifth": vals[4],
                "last": vals[-1],
                "minimum": min(vals),
                "maximum": max(vals),
                "noon_interpolated": approx,
                "mean_time_weighted": np.average(vals, weights=m.model.periods[p][1]),
                "all_parameter_reaches": full[4],
                "n_connected": wet[4],
                "n_total": high - low,
                "minimum_flow_past_group": min(inflow),
                "fifth_error_sigma": (vals[4] - g.archived_m3_day) / g.sigma_m3_day,
            }
        )
    report = pd.DataFrame(records)
    save(report, "exchange_timing")
    print(report.round(2).to_string(index=False))


def dry(a):
    t = a.t
    y = a.start(TAG)[1][: len(t.h)]
    d = y == t.dry
    rows = t.h[d][
        ["name", "site", "k", "i", "j", "nper", "zone", "measured", "weight"]
    ].copy()
    rows["bottom"] = t.bot[d]
    rows["published_fallback"] = y[d]
    rows["minimum_error_m"] = np.maximum(rows.measured - rows.bottom, 0)
    rows["lower_bound_phi"] = (rows.weight * rows.minimum_error_m) ** 2
    rows["published_phi"] = (
        rows.weight * (rows.published_fallback - rows.measured)
    ) ** 2
    rows["obs_above_bottom"] = rows.measured > rows.bottom
    save(rows, "dry")
    print(
        "dry",
        rows.obs_above_bottom.sum(),
        rows.lower_bound_phi.sum(),
        rows.published_phi.sum(),
    )


def tradeoffs(a):
    with np.load(WORK / "tangent.npz") as d:
        A = d["A"][:, :42]
    rows = []
    for label in ["original", "split"]:
        x = A.copy()
        names = NAMES.copy()
        if label == "original":
            x = x[:, :41]
        else:
            x[:, 37] -= x[:, 41]
            names[6] = "non_irrigated"
            names.append("irrigated")
        G = a.w[:, None] * x
        C = np.linalg.inv(np.eye(x.shape[1]) + G.T @ G)[31:, 31:]
        sd = np.sqrt(np.diag(C))
        for j, i in zip(*np.tril_indices(len(names), -1)):
            rows.append(
                {
                    "model": label,
                    "a": names[i],
                    "b": names[j],
                    "correlation": C[i, j] / (sd[i] * sd[j]),
                    "sd_a": sd[i],
                    "sd_b": sd[j],
                }
            )
    save(pd.DataFrame(rows), "correlation")
    tab = pd.read_csv(OUT / "correlation.csv")
    print(tab.loc[tab.correlation.abs().nlargest(4).index].to_string(index=False))


def run():
    deterministic()
    a = Fit()
    river(a)
    dry(a)
    tradeoffs(a)
    with np.load(WORK / "tangent.npz") as d:
        prev = np.load(CACHE / f"{TAG}_extra.npz")["J"]
        save(
            pd.DataFrame(
                [
                    {
                        "n_steps": 1807,
                        "columns": d["A"].shape[1],
                        "n_draws": 128,
                        "seconds": float(d["seconds"]),
                        "max_linear_error": float(d["error"]),
                        "max_J_difference": abs(a.start(TAG)[2] - d["A"][:, :41]).max(),
                        "max_tail_difference": abs(prev - d["A"][:, 42:74]).max(),
                    }
                ]
            ),
            "derivatives",
        )


if __name__ == "__main__":
    run()
