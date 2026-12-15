"""Package the full decision history, selected controls and paired forecasts."""

import numpy as np
import pandas as pd

from adaptive_centre import CACHE, OUT
from adaptive_rml import read
from blank_fit import Design
from blank_run import domain, metrics
from twin_collect import (
    RUNS,
    array,
    offset,
    parameter_tables,
    raw_statistics,
    save,
    split,
)
from twin_diagnostics import audit
from twin_rml import N
from twin_sensitivity import LABELS
from twin_sensitivity import OUT as BASE


def original(n=N):
    a = array("ensemble")
    trials = array("trials")
    use = a["member"] < n
    select = pd.read_csv(BASE / "members.csv")[use]["index"].to_numpy()
    return {k: (v[use] if k != "scenarios" else v) for k, v in a.items()} | {
        k: trials[k][select] for k in ("pred", "raw")
    }


def summary(d, initial, data, members, folder):
    t = d.t
    fits = []
    for key, mask in split(data["draw"]):
        m = members[mask]
        for stage, run in [("two_step", initial), ("adaptive", data)]:
            z = run["z"][mask]
            pred = run["pred"][mask]
            e = (pred - t.y) * t.w
            phi = (e**2).sum(1)
            penalty = ((z @ d.L.T) ** 2).sum(1)
            r = e / d.unit - run["noise"][mask]
            p = z @ d.L.T / d.unit - run["prior"][mask]
            fit = metrics(t, pred.mean(0))
            fits.append(
                {
                    "group": key,
                    "stage": stage,
                    "members": len(z),
                    "median_randomised_loss": np.median((r**2).sum(1) + (p**2).sum(1)),
                    "median_phi": np.median(phi),
                    "median_penalty": np.median(penalty),
                    "median_penalised": np.median(phi + penalty),
                    "phi_of_mean": fit["phi"],
                    "rmse_of_mean_m": fit["regular_rmse"],
                    "bias_of_mean_m": fit["bias"],
                    "rms_prior_radius": np.sqrt((z @ d.L.T / d.unit).var(0, ddof=1).sum()),
                    "median_recharge": np.median(np.exp(z[:, -5])),
                    "phi_better_than_two_step": int((phi < m.old_phi.to_numpy() - 1.e-7).sum()),
                }
            )
    save(fits, "calibration", folder)


def collect(n=N, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    d = Design(domain(False))
    t = d.t
    initial = original(n)
    log, people, plans = [], [], []
    trial_fields = ("z", "pred", "raw", "projection", "half_gradient")
    saved = {k: [] for k in trial_fields}
    fields = ("z", "pred", "raw", "raw_levels", "raw_flux", "levels", "flux")
    new = {k: [] for k in fields}
    centres = {draw: array(f"jac_{draw}")["z"] for draw in LABELS}
    offsets = {draw: offset(draw) for draw in LABELS}
    for pos, (draw, i) in enumerate(
        zip(initial["draw"], initial["member"], strict=True)
    ):
        fit = read(CACHE / f"fit_{draw}_{i:03}.npz")
        b = read(CACHE / f"future_{draw}_{i:03}.npz")
        np.testing.assert_array_equal(initial["z"][pos], fit["origin"])
        np.testing.assert_array_equal(b["z"], fit["picked"])
        np.testing.assert_array_equal(fit["shifts"], initial["shifts"][pos])
        k = int(fit["choice"])
        tags = {"draw": draw, "member": i}
        start = len(log)
        for j, z in enumerate(fit["z"]):
            for field in trial_fields:
                saved[field].append(fit[field][j])
            score = metrics(t, fit["pred"][j])
            directions, linear, replay, gradient = fit["adjoint"][j]
            log.append(
                {
                    **tags,
                    "trial": j + 1,
                    "origin_trial": int(fit["from_index"][j]) + 1,
                    "accepted": fit["accepted"][j],
                    "chosen": j == k,
                    "before": fit["old_loss"][j],
                    "loss": fit["loss"][j],
                    "predicted_gain": fit["predicted"][j],
                    "actual_gain": fit["old_loss"][j] - fit["loss"][j],
                    "ratio": fit["ratio"][j],
                    "radius": fit["radius"][j],
                    "step_norm": fit["size"][j],
                    "distance_from_centre": np.linalg.norm(d.L @ (z - centres[draw])) / d.unit,
                    "changed_rows": fit["wet_changes"][j],
                    "directions": int(directions),
                    "adjoint_linear_error": linear,
                    "adjoint_replay_m": replay,
                    "gradient_error": gradient,
                    "penalty": np.linalg.norm(d.L @ z) ** 2,
                    **score,
                    **raw_statistics(
                        fit["trace"][j], fit["closure"][j], fit["retries"][j]
                    ),
                }
            )
        for j, scenario in enumerate(RUNS):
            plans.append(
                {
                    **tags,
                    "scenario": scenario,
                    **raw_statistics(b["trace"][j], b["flux"][j, :, -1], b["retries"][j]),
                }
            )
        z = fit["picked"]
        y = fit["pred"][k] if k >= 0 else initial["pred"][pos]
        raw = fit["raw"][k] if k >= 0 else initial["raw"][pos]
        before = metrics(t, initial["pred"][pos])
        after = metrics(t, y)
        old = initial["raw"][pos, :len(t.h)] == t.dry
        dry = raw[:len(t.h)] == t.dry
        loss = fit["loss"][k] if k >= 0 else fit["old_loss"][0]
        people.append(
            {
                **tags,
                "index": start + k if k >= 0 else -1,
                "choice": k + 1,
                "attempts": len(fit["z"]),
                "accepted": fit["accepted"].sum(),
                "stopped": str(fit["stopped"]),
                "old_loss": fit["old_loss"][0],
                "loss": loss,
                "gain": fit["old_loss"][0] - loss,
                "old_phi": before["phi"],
                "phi": after["phi"],
                "old_rmse_m": before["regular_rmse"],
                "rmse_m": after["regular_rmse"],
                "old_penalty": np.linalg.norm(d.L @ fit["origin"])**2,
                "penalty": np.linalg.norm(d.L @ z)**2,
                "wet_to_dry": (dry & ~old).sum(),
                "dry_to_wet": (old & ~dry).sum(),
                "old_recharge": np.exp(fit["origin"][-5]),
                "recharge": np.exp(z[-5]),
                "distance_moved": np.linalg.norm(d.L @ (z - fit["origin"])) / d.unit,
                "seconds_fit": float(fit["seconds"]),
                "seconds_future": float(b["seconds"]),
            }
        )
        dl, dq = offsets[draw]
        values = (z, y, raw, b["levels"], b["flux"], b["levels"] + dl, b["flux"] + dq)
        for key, val in zip(fields, values, strict=True):
            new[key].append(val)
    m = pd.DataFrame(people)
    save(m, "members", folder)
    save(log, "trials", folder)
    save(plans, "forecast_checks", folder)
    data = initial | {k: np.stack(v) for k, v in new.items()}
    np.savez_compressed(folder / "ensemble.npz", **data)
    np.savez_compressed(folder / "trials.npz", **{k: np.stack(v) for k, v in saved.items()})
    parameter_tables(d, m, data["z"], folder)
    summary(d, initial, data, m, folder)
    audit(d, m, data["pred"], folder)
    return initial, data
