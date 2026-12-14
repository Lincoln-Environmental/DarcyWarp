"""Test the weekly response approximation and separate subsequent validation from fitting."""

import numpy as np
import pandas as pd

from assess_analysis import design, later_scores, predict, response, schedule
from assess_audit import observed
from assess_fit import CASES
from assess_members import hybrid
from assess_tangent import OUT, WORK, save
from joint_run import FLUX

FINE = ("continuation", "low_floor", "zoned", "correlated")


def comparison(a, b):
    d = a - b
    return {
        "count": a.size,
        "rms_reference": np.sqrt((b * b).mean()),
        "bias": d.mean(),
        "rmse": np.sqrt((d * d).mean()),
        "max_abs": abs(d).max(),
        "rel": np.linalg.norm(d) / max(np.linalg.norm(b), 1.0e-12),
    }


def tangent_check():
    with np.load(WORK / "finite_difference.npz") as q:
        x = dict(q)
    d = response("later", 120)
    rows = []
    for key, col in [("means", "dmean"), ("ends", "dhead"), ("flux", "dflux")]:
        derivative = d[col] @ x["direction"]
        rows.append(dict(output=key, **comparison(derivative, x[key])))
        if key == "flux":
            for i, v in enumerate(FLUX):
                rows.append(
                    dict(output=v, **comparison(derivative[:, i], x[key][:, i]))
                )
    save(pd.DataFrame(rows), "finite_difference")
    np.savez_compressed(
        OUT / "forecast_test.npz",
        **x,
        dmean=d["dmean"] @ x["direction"],
        dhead=d["dhead"] @ x["direction"],
        dflux=d["dflux"] @ x["direction"],
    )


def read(path):
    with np.load(WORK / (path + ".npz")) as f:
        return dict(f)


def net(x):
    return x[..., 5:11].sum(-1) / 86.4


def effects(base, stress):
    diff = stress["flux"] - base["flux"]
    return {
        "head": base["means"],
        "drawdown": base["means"] - stress["means"],
        "pumped": diff[..., 2] / 86.4,
        "stream": net(diff),
        "lake": diff[..., 3] / 86.4,
    }


def cases():
    obs = observed().values[:52]
    experiments = []
    summary = []
    table = {}
    params = {}

    def add(case, res, b, s, row):
        e = effects(b, s)
        err = e["head"][:52] - obs
        summary.append(
            {
                "case": case,
                "resolution": res,
                "published_phi": row.published_phi,
                "river_phi": row.river_phi,
                "regular_rmse": row.regular_rmse,
                "recharge": row.recharge,
                "irrigated": row.irrigated,
                "n": np.isfinite(err).sum(),
                "rmse_m": np.sqrt(np.nanmean(err**2)),
                "bias_m": np.nanmean(err),
                "peak_0367_m": e["drawdown"][:52, 2].max(),
                "pump_lps": e["pumped"][:52].mean(),
                "stream_lps": e["stream"][:52].mean(),
                "max_closure": max(abs(x["flux"][:, -1]).max() for x in [b, s]),
            }
        )
        table[case + "_" + res] = e["head"]

    base = pd.read_csv(WORK / "fit_continuation.csv").iloc[0]
    add("joint", "fine", read("later_100_fine"), read("later_120_fine"), base)
    add("joint", "weekly", response(), response("later", 120), base)
    for case in CASES:
        t = pd.read_csv(WORK / f"fit_{case}.csv")
        experiments.append(t)
        params[case] = read("fit_" + case)["z"]
        add(
            case,
            "weekly",
            read("check_fit_" + case + "_100"),
            read("check_fit_" + case + "_120"),
            t[t.accepted].iloc[-1],
        )
        if case in FINE:
            v = pd.read_csv(WORK / f"verify_{case}.csv")
            v["accepted"] = np.nan
            experiments.append(v)
            add(
                case,
                "fine",
                read("check_verify_" + case + "_100"),
                read("check_verify_" + case + "_120"),
                v.iloc[0],
            )
    save(pd.concat(experiments, ignore_index=True), "trials")
    save(pd.DataFrame(summary), "variants")
    np.savez_compressed(OUT / "variants.npz", **table, **params)


def paired_scores(samples):
    """Resample the same weeks for all methods, retaining missingness and cross-site dependence."""
    obs = observed().to_numpy()[:52]
    count = np.isfinite(obs).sum(1)
    errors = {method: x[:, :52].mean(0) - obs for method, x in samples.items()}
    sq = {k: np.nansum(e**2, axis=1) for k, e in errors.items()}
    rows = []
    for length in (4, 13, 26):
        rng = np.random.default_rng(230521 + length)
        index = (
            rng.integers(0, 52, (10000, (52 + length - 1) // length, 1))
            + np.arange(length)
        ) % 52
        index = index.reshape(len(index), -1)[:, :52]

        def score(v, index=index):
            return (v[index].sum(1) / count[index].sum(1)) ** 0.5

        for k, v in sq.items():
            if k == "hybrid24":
                continue
            diff = score(v) - score(sq["hybrid24"])
            observed_delta = np.sqrt(v.sum() / count.sum()) - np.sqrt(
                sq["hybrid24"].sum() / count.sum()
            )
            rows.append(
                {
                    "method": k,
                    "reference": "hybrid24",
                    "block": length,
                    "replicates": len(diff),
                    "rmse_difference_m": observed_delta,
                    "negative_fraction": (diff < 0).mean(),
                    "q10": np.quantile(diff, 0.1),
                    "q90": np.quantile(diff, 0.9),
                }
            )
    save(pd.DataFrame(rows), "paired_errors")


def budget_match(predicted):
    """Use first draws in order, limited by the faster smoother schedule."""
    timing = pd.read_csv(OUT / "timing.csv")
    members = pd.read_csv(OUT / "members.csv")
    obs = observed().to_numpy()[:52]
    seconds = members.cpu_seconds.fillna(members.cpu_seconds.median()).to_numpy()
    rows = []
    for num, jobs in timing.groupby("workers"):
        limit = jobs.loc[
            (jobs.method != "hybrid") & (jobs.forward_calls == 48), "scheduled_s"
        ].min()
        extra = jobs.sensitivity_pass_wall_s.max()
        durations = np.array(
            [schedule(seconds[:i], num) for i in range(len(seconds) + 1)]
        )
        for label, upfront in [("reused", 0.0), ("full", extra)]:
            fits = np.flatnonzero(durations + upfront <= limit)
            n = int(fits.max()) if len(fits) else 0
            rmse = np.nan
            if n:
                errors = predicted[:n, :52].mean(axis=0) - obs
                rmse = np.sqrt(np.nanmean(errors**2))
            rows.append(
                {
                    "workers": num,
                    "sensitivity": label,
                    "budget_s": limit,
                    "sensitivity_s": upfront,
                    "members": n,
                    "forward_calls": 2 * n,
                    "cpu_imputed": members.cpu_seconds.iloc[:n].isna().sum(),
                    "scheduled_s": durations[n] + upfront if n else np.nan,
                    "median_phi": members.phi_kept.iloc[:n].median() if n else np.nan,
                    "later_rmse_m": rmse,
                }
            )
    save(pd.DataFrame(rows), "budget_match")


def validation():
    h = hybrid()
    base = response()
    increased = response("later", 120)
    fine = read("later_100_fine")
    fup = read("later_120_fine")
    rows = []
    samples = {}
    archive = {}

    def check(label, i, approx, ref):
        for k in approx:
            rows.append(
                dict(
                    method=label,
                    member=i,
                    quantity=k,
                    **comparison(approx[k][:52], ref[k][:52]),
                )
            )

    weekly = read("centre_weekly_100")
    check(
        "weekly_centre",
        -1,
        effects(weekly, read("centre_weekly_120")),
        effects(fine, fup),
    )
    with np.load(OUT / "ensemble.npz") as q:
        z = dict(q)
    for method, n in [("hybrid", 128), ("ies", 16), ("global", 16)]:
        coef = design(h, z[method if method == "hybrid" else method + "16"][:n])
        table = []
        for item in [base, increased]:
            table.append({k: predict(coef, item, k) for k in ("means", "flux")})
        inferred = effects(*table)
        actual = []
        for i in range(n):
            a = read(f"check_{method}_{i}_100")
            if method == "hybrid":
                b = read(f"check_{method}_{i}_120")
                exact = effects(a, b)
            else:
                exact = {"head": a["means"]}
            check(method, i, {k: inferred[k][i] for k in exact}, exact)
            actual.append(exact)
        output = {k: np.stack([d[k] for d in actual]) for k in actual[0]}
        for k, v in output.items():
            archive[method + "_" + k] = v
        # Compare at identical resolution. Apply only the centre time-step adjustment to later scores.
        adj = output["head"] + (fine["means"] - weekly["means"])
        samples[method] = adj
        if method == "hybrid":
            samples["hybrid16"] = adj[:16]
            samples["hybrid24"] = adj[:24]
    save(pd.DataFrame(rows), "approximation")
    table = later_scores(samples, None)
    save(table, "nonlinear_scores")
    paired_scores(samples)
    budget_match(samples["hybrid"])
    np.savez_compressed(
        OUT / "nonlinear.npz", **archive, centre=weekly["means"], fine=fine["means"]
    )


if __name__ == "__main__":
    tangent_check()
    cases()
    validation()
