"""Matched comparisons of continued and two-step Hāwea hybrid ensembles."""

import numpy as np
import pandas as pd

from adaptive_centre import OUT
from adaptive_collect import collect
from adaptive_rml import LIMIT
from assess_audit import observed
from blank_fit import Design
from blank_run import domain, metrics
from twin_collect import array, offset, save, split
from twin_impacts import SOURCES, fidelity, impacts, series, summaries
from twin_report import controls, paired, quantify, residuals
from twin_rml import N
from twin_sensitivity import LABELS, WEEKS
from twin_sensitivity import OUT as BASE


def impacts_change(a, b, folder):
    rows = []
    for source, j in SOURCES.items():
        before = summaries(series(a["levels"], a["flux"], j))
        after = summaries(series(b["levels"], b["flux"], j))
        for group, use in split(a["draw"]):
            for metric in before:
                x = before[metric][use]
                y = after[metric][use]
                diff = y - x
                rows.append({
                    "group": group,
                    "source": source,
                    "metric": metric,
                    "old_median": np.median(x),
                    "new_median": np.median(y),
                    "old_sd": x.std(ddof=1),
                    "new_sd": y.std(ddof=1),
                    "old_q10": np.quantile(x, .1),
                    "old_q90": np.quantile(x, .9),
                    "new_q10": np.quantile(y, .1),
                    "new_q90": np.quantile(y, .9),
                    "mean_change": diff.mean(),
                    "count_lower": np.sum(diff < 0),
                    "change_q10": np.quantile(diff, .1),
                    "change_q90": np.quantile(diff, .9),
                })
    save(rows, "pumping_change", folder)


def time_blocks(a, b, folder):
    """New minus old RMSE with sites, perturbations and missingness matched."""
    truth = observed().iloc[:WEEKS].to_numpy()
    count = np.isfinite(truth).sum(1)
    rows = []
    for source, j in SOURCES.items():
        for group, use in split(a["draw"]):
            raw = np.stack([data["levels"][use, j] for data in [a, b]])
            e = raw.mean(1) - truth
            squared = np.nansum(e**2, axis=2)
            rms = np.sqrt(squared.sum(1) / count.sum())
            for length in (4, 13, 26):
                rng = np.random.default_rng(230521 + length)
                start = rng.integers(0, WEEKS, (10000, (WEEKS+length-1)//length, 1))
                ii = ((start + np.arange(length)) % WEEKS).reshape(len(start), -1)[:, :WEEKS]
                rmse = np.sqrt(squared[:, ii].sum(2) / count[ii].sum(1))
                difference = rmse[1] - rmse[0]
                rows.append({
                    "group": group,
                    "source": source,
                    "weeks": length,
                    "repeats": len(difference),
                    "two_step_rmse_m": rms[0],
                    "adaptive_rmse_m": rms[1],
                    "delta_m": rms[1] - rms[0],
                    "p10_delta_m": np.quantile(difference, .1),
                    "p90_delta_m": np.quantile(difference, .9),
                    "fraction_lower": np.mean(difference < 0),
                })
    save(rows, "rmse_change", folder)


def comparisons(folder):
    rows = []
    for stage, root in [("two_step", BASE), ("adaptive", folder)]:
        s = pd.read_csv(root / "scores.csv")
        rows.append(s.assign(stage=stage))
    save(pd.concat(rows, ignore_index=True), "prediction_comparison", folder)


def trajectories(before, after, folder):
    """Carry rejected and stopped members forward unchanged for each trial count."""
    d = Design(domain(False))
    log = pd.read_csv(folder / "trials.csv")
    m = pd.read_csv(folder / "members.csv")
    trials = array("trials", folder)
    z = before["z"].copy()
    y = before["pred"].copy()
    loss = m.old_loss.to_numpy().copy()
    by_pair = {
        (draw, i): j for j, (draw, i) in enumerate(
            zip(before["draw"], before["member"], strict=True)
        )
    }
    rows = []
    for step in range(LIMIT + 1):
        proposed = log[log.trial == step]
        for a in proposed[proposed.accepted].itertuples():
            ix = by_pair[(a.draw, a.member)]
            z[ix] = trials["z"][a.Index]
            y[ix] = trials["pred"][a.Index]
            loss[ix] = a.loss
        for key, mask in split(before["draw"]):
            active = proposed if key=="both" else proposed[proposed.draw == int(key)]
            fit = metrics(d.t, y[mask].mean(0))
            phi = np.sum(((y[mask] - d.t.y) * d.t.w)**2, axis=1)
            rows.append({
                "group": key,
                "extra": step,
                "proposed": len(active),
                "accepted": active.accepted.sum(),
                "median_radius": active.radius.median(),
                "median_gain": active.actual_gain.clip(lower=0).median(),
                "median_randomised_loss": np.median(loss[mask]),
                "median_phi": np.median(phi),
                "phi_of_mean": fit["phi"],
                "regular_rmse_m": fit["regular_rmse"],
                "rms_prior_radius": np.sqrt((z[mask] @ d.L.T / d.unit).var(0, ddof=1).sum()),
            })
    np.testing.assert_array_equal(z, after["z"])
    np.testing.assert_array_equal(y, after["pred"])
    save(rows, "progress", folder)


def point_results(folder):
    d = Design(domain(False))
    truth = observed().iloc[:WEEKS].to_numpy()
    rows = []
    for draw in LABELS:
        ref = array(f"jac_{draw}")
        base = array(f"base_{draw}")
        point = array(f"point_{draw}", folder)
        dl, dq = offset(draw)
        for method in ("original", "continued"):
            src = base if method=="original" else point
            levels = src["levels"] + dl[:2]
            flux = src["flux"] + dq[:2]
            shift = (levels[0] - levels[1]) * 1000
            error = levels[0] - truth
            j = int(point["choice"]) if method=="continued" else -1
            z = point["z"][j] if j>=0 else ref["z"]
            y = point["pred"][j] if j>=0 else ref["fine"]
            f = metrics(d.t, y)
            penalty = np.linalg.norm(d.L @ z)**2
            rows.append({
                "draw": draw,
                "method": method,
                "phi": f["phi"],
                "penalty": penalty,
                "penalised": f["phi"] + penalty,
                "regular_rmse_m": f["regular_rmse"],
                "later_rmse_m": np.sqrt(np.nanmean(error**2)),
                "later_bias_m": np.nanmean(error),
                "recharge": np.exp(z[-5]),
                "depletion_lps": (flux[1,:,5:11] - flux[0,:,5:11]).sum(1).mean()/86.4,
                "peak_0367_mm": shift[:,2].max(),
                "peak_0415_mm": shift[:,3].max(),
                "trials": len(point["z"]) if method=="continued" else 0,
                "accepted": point["accepted"].sum() if method=="continued" else 0,
            })
    save(rows, "points", folder)


def checks(folder):
    d = Design(domain(False))
    rows = []
    for draw in LABELS:
        j = array(f"centre_{draw}", folder)
        f = array(f"direction_{draw}", folder)
        g = array(f"gradient_{draw}", folder)
        fd = (f["plus"] - f["minus"]) / (2 * f["step"])
        rel = np.linalg.norm(d.t.w * (j["J"] @ f["v"] - fd)) / np.linalg.norm(d.t.w * fd)
        rows.append({
            "draw": draw,
            "directions": j["Q"].shape[1],
            "adjoint_relative": float(j["relative"]),
            "jacobian_fd_relative": rel,
            "randomised_gradient_fd_relative": float(g["relative"]),
            "randomised_fd": float(g["numerical"]),
            "randomised_adjoint": float(g["adjoint"]),
        })
    save(rows, "derivatives", folder)


def report(n=N, folder=OUT, check_fine=True):
    before, after = collect(n, folder)
    # Use exactly the same historical errors for both protocols.
    quantify(after, residuals(folder), folder)
    controls(after, folder)
    paired(after, folder)
    impacts(after, folder)
    impacts_change(before, after, folder)
    time_blocks(before, after, folder)
    trajectories(before, after, folder)
    if check_fine:
        fidelity(after, folder)
        point_results(folder)
        checks(folder)
    if n == N:
        comparisons(folder)


if __name__ == "__main__":
    report()
