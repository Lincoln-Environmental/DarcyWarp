"""Summarise the all-data fit, in-sample residuals and projected uncertainty."""

import argparse
import shutil

import numpy as np
import pandas as pd
from scipy.special import ndtri

from full_fit import Fit
from history import OUT, WORK


def save(frame, stem):
    frame.to_csv(OUT / (stem + ".csv"), index=False, float_format="%.12g")


def summary(t, fields):
    h = t.group.str.startswith("h_")
    active = t.weight > 0
    regular = t.group.isin(["h_hf", "h_hf_riv"])
    # Reporting only. Every year enters the same fit with the published weights.
    years = (
        pd.to_datetime(t.loc[regular, "model_date"]) - pd.DateOffset(months=6)
    ).dt.year
    groups = [
        ("all", t),
        ("active", t[active]),
        ("positive_heads", t[h & active]),
        ("regular", t[regular]),
        ("fixed_dry", t[t.dry_baseline]),
        ("other_positive_heads", t[active & h & ~t.dry_baseline]),
        *t.groupby("group"),
        *t[regular].groupby("site"),
        *((f"regular_jul{y}_jun{y + 1}", s) for y, s in t[regular].groupby(years)),
    ]
    rows = []
    for label, s in groups:
        row = {"subset": label, "n": len(s), "positive": sum(s.weight > 0)}
        for field in fields:
            residual = s[field] - s.measured
            row[field + "_phi"] = np.sum((s.weight * residual) ** 2)
            if label not in ("all", "active"):
                row[field + "_rmse"] = np.sqrt(np.mean(residual**2))
                row[field + "_bias"] = residual.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def local(fit, tag, J, t):
    # Parameters outside the retained subspace keep their prior variance.
    # Only head variation inside the retained subspace is propagated here.
    G = fit.w[:, None] * J
    _, values, vt = np.linalg.svd(G / np.sqrt(fit.strength), full_matrices=False)
    variance = 1.0 / (1.0 + values**2)
    delta = fit.D @ vt.T
    prior = np.asarray(fit.B.power(2).sum(axis=1)).ravel()
    change = (delta**2) @ (1 - variance)
    assert np.all((change >= -1e-15) & (change <= prior + 1e-14))
    u = np.load(WORK / f"{tag}_params.npy")
    logk = fit.D @ u
    cells = pd.DataFrame(
        np.array(np.where(fit.domain.active)).T, columns=["k", "i", "j"]
    )
    cells["initial_k_m_day"] = fit.domain.kt
    cells["fitted_k_m_day"] = fit.domain.kt * np.exp(logk)
    cells["delta_log_k"] = logk
    cells["prior_sd_log_k"] = np.sqrt(prior)
    cells["post_sd_log_k"] = np.sqrt(np.maximum(prior - change, 0.0))
    cells.to_csv(
        OUT / "cell_k.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    sd = np.linalg.norm((J @ vt.T) * np.sqrt(variance), axis=1)
    t["projected_sd"] = np.r_[sd, np.full(len(t) - len(sd), np.nan)]
    width = ndtri(0.90) * np.hypot(t.projected_sd, t.sigma)
    t["low80"] = t.fitted - width
    t["high80"] = t.fitted + width
    # Standardized EOFs of modelled heads, without measurement noise.
    selected = fit.targets.t.group.isin(["h_hf", "h_hf_riv"]).to_numpy()
    X = J[selected] @ vt.T * np.sqrt(variance)
    U, s, _ = np.linalg.svd(X / sd[selected, None], full_matrices=False)
    modes = pd.DataFrame(
        U * s * sd[selected, None], columns=[f"eof{i + 1}" for i in range(len(s))]
    )
    modes.insert(0, "name", fit.targets.t.name[selected].to_numpy())
    save(modes, "regular_modes")
    # Per-reading variance shares are invariant to the sign convention of an EOF.
    shares = pd.DataFrame((U * s) ** 2, columns=modes.columns[1:])
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, atol=1e-9)
    shares.insert(0, "site", fit.targets.t.site[selected].to_numpy())
    save(shares.groupby("site", as_index=False).mean(), "regular_site_shares")
    save(
        pd.DataFrame(
            {
                "mode": np.arange(len(s)) + 1,
                "fraction": s**2 / (s @ s),
                "cumulative": np.cumsum(s**2) / (s @ s),
            }
        ),
        "regular_spectrum",
    )
    save(
        pd.DataFrame(
            {
                "direction": np.arange(len(values)) + 1,
                "singular_value": values,
                "posterior_sd": np.sqrt(variance),
            }
        ),
        "parameter_spectrum",
    )
    np.savez_compressed(
        OUT / "local.npz", directions=fit.z, update=u, J=J, scale=np.sqrt(fit.strength)
    )
    return cells


def report(tag, others):
    OUT.mkdir(exist_ok=True, parents=True)
    fit = Fit()
    target = fit.targets
    t = pd.concat([target.t, target.seasonal], ignore_index=True)
    t.rename(columns={"pest_sim": "archived"}, inplace=True)
    t["baseline"] = target.complete(fit.base)
    t["dry_baseline"] = False
    t.loc[: len(target.h) - 1, "dry_baseline"] = fit.base[: len(target.h)] == target.dry
    t["positive"] = t.weight > 0
    fields = ["archived", "baseline"]
    log = [
        {
            "field": "baseline",
            "phi": fit.phi(fit.base),
            "objective": fit.phi(fit.base),
            "prior_penalty": 0.0,
            "max_abs_log_change": 0.0,
        }
    ]
    for name in [*others, tag]:
        label = name if name != tag else "fitted"
        u = np.load(WORK / f"{name}_params.npy")
        with np.load(WORK / f"{name}.npz") as data:
            pred = data["pred"]
            np.testing.assert_allclose(fit.D @ u, data["logk"], atol=1.0e-12)
        if label == "fitted":
            verified = np.load(WORK / f"{name}_verified.npy")
            delta = np.max(abs(verified - pred) * fit.w)
            np.testing.assert_allclose(
                verified * fit.w, pred * fit.w, rtol=0, atol=1.0e-5
            )
            pred = verified
        t[label] = target.complete(pred)
        fields.append(label)
        log.append(
            {
                "field": label,
                "phi": fit.phi(pred),
                "objective": fit.loss(u, pred),
                "prior_penalty": fit.strength * (u @ u),
                "max_abs_log_change": abs(fit.D @ u).max(),
            }
        )
    assert log[-1]["objective"] < min(row["objective"] for row in log[:-1])
    t["dry_fitted"] = False
    t.loc[: len(target.h) - 1, "dry_fitted"] = verified[: len(target.h)] == target.dry
    t["weighted_residual"] = t.weight * (t.fitted - t.measured)
    with np.load(WORK / f"{tag}_tangent.npz") as final:
        np.testing.assert_allclose(
            final["pred"] * fit.w, verified * fit.w, atol=1.0e-5, rtol=0
        )
        cells = local(fit, tag, final["J"], t)
        final_error = float(final["err"])
    with (
        np.load(WORK / "tangent.npz") as forward,
        np.load(WORK / "reverse.npz") as back,
    ):
        checks = {
            "adj_tangent_relative_error": float(forward["relative"]),
            "max_reverse_solve_residual": float(back["err"]),
            "max_prior_tangent_residual": float(forward["err"]),
            "max_fit_tangent_residual": final_error,
            "max_weighted_native_difference": delta,
        }
    save(pd.DataFrame([checks]), "verification")
    save(t, "observations")
    report = summary(t, fields)
    save(report, "scores")
    save(pd.DataFrame(log), "trials")
    shutil.copyfile(WORK / f"{tag}_balance.csv", OUT / "balance.csv")
    shutil.copyfile(WORK / f"{tag}_start.csv", OUT / "start.csv")
    shutil.copyfile(WORK / f"{tag}_steps.csv", OUT / "newton.csv")
    shutil.copyfile(WORK / f"{tag}.dw", OUT / "fitted.dw")
    np.save(OUT / "controls.npy", fit.z @ u)
    print(report.to_string(index=False))
    print(pd.DataFrame(log).to_string(index=False))
    print(
        "SD reduction",
        np.quantile(
            1.0 - cells.post_sd_log_k / cells.prior_sd_log_k, [0, 0.5, 0.95, 1.0]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted")
    parser.add_argument("others", nargs="*")
    args = parser.parse_args()
    report(args.accepted, args.others)
