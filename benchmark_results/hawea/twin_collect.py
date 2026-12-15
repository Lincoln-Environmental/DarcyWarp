"""Package the nonlinear RML evaluations, flows and physical parameters for independent checks."""

import numpy as np
import pandas as pd

from blank_fit import Design
from blank_results import physical
from blank_run import domain, metrics
from twin_rml import N
from twin_sensitivity import CACHE, LABELS, OUT, SOURCE

BASINS = ("14", "34", "both")
RUNS = ("fixed", "fixed_pump", "inputs", "inputs_pump")


def save(t, name, folder=OUT):
    pd.DataFrame(t).to_csv(folder / (name + ".csv"), index=False, float_format="%.12g")


def array(name, folder=OUT):
    with np.load(folder / (name + ".npz")) as f:
        return dict(f)


def split(draw):
    for key in BASINS:
        yield key, np.ones(len(draw), dtype=bool) if key == "both" else draw == int(key)


def offset(draw):
    result = array(f"base_{draw}")
    fine = []
    for suffix in ("100", "120"):
        with np.load(SOURCE / f"{LABELS[draw]}_{suffix}.npz") as f:
            fine.append((f["means"], f["flux"]))
    dl = np.stack([f[0] for f in fine]) - result["levels"]
    dq = np.stack([f[1] for f in fine]) - result["flux"]
    return np.tile(dl, (2, 1, 1)), np.tile(dq, (2, 1, 1))


def raw_statistics(trace, closure, retries):
    return {
        "steps": len(trace),
        "max_normalised_residual_m": abs(trace[:, 3]).max(),
        "max_closure_m3_day": abs(closure).max(),
        "retries": int(retries),
    }


def parameter_tables(d, m, x, folder=OUT):
    parameters = np.stack([physical(d, row) for row in x])
    values = pd.DataFrame(parameters, columns=d.names)
    save(pd.concat([m[["draw", "member"]], values], axis=1), "parameters", folder)
    p = []
    for key, idx in split(m.draw.to_numpy()):
        group = parameters[idx]
        for j, name in enumerate(d.names):
            v = group[:, j]
            p.append(
                {
                    "group": key,
                    "parameter": name,
                    "p10": np.quantile(v, 0.1),
                    "median": np.median(v),
                    "p90": np.quantile(v, 0.9),
                    "fraction_lower_bound": np.isclose(
                        x[idx, j], d.lower[j], atol=1e-8, rtol=0
                    ).mean(),
                    "fraction_upper_bound": np.isclose(
                        x[idx, j], d.upper[j], atol=1e-8, rtol=0
                    ).mean(),
                }
            )
    save(p, "parameter_ranges", folder)


def collect(n=N):
    d = Design(domain(False))
    t = d.t
    trials = []
    members = []
    plans = []
    calibrations = []
    forecasts = []
    diagnostics = []
    for draw in LABELS:
        jac = array(f"jac_{draw}")
        fd = array(f"test_{draw}")
        z = jac["z"]
        dl, dq = offset(draw)
        diagnostics.append(
            {
                "draw": draw,
                "controls": d.n,
                "adjoint_directions": jac["Q"].shape[1],
                "tangent_adjoint_relative": float(jac["relative"]),
                "fd_relative": float(fd["relative"]),
                "max_linear": max(
                    float(jac["linear_error"]), float(jac["reverse_error"])
                ),
                "baseline_rms_m": np.sqrt(np.mean(dl[0] ** 2)),
                "max_drawdown_adjustment_mm": np.max(abs(dl[1] - dl[0])) * 1000,
                "mean_depletion_adjustment_lps": (dq[1, :, 5:11] - dq[0, :, 5:11])
                .sum(axis=1)
                .mean()
                / 86.4,
            }
        )
        for i in range(n):
            with np.load(CACHE / f"fit_{draw}_{i:03}.npz") as f:
                a = dict(f)
            k = int(a["choice"])
            with np.load(CACHE / f"future_{draw}_{i:03}.npz") as f:
                b = dict(f)
            np.testing.assert_array_equal(a["z"][k], b["z"])
            meta = {"draw": draw, "member": i}
            start = len(trials)
            for j, theta in enumerate(a["z"]):
                pred = a["pred"][j]
                record = metrics(t, pred)
                stats = raw_statistics(a["trace"][j], a["closure"][j], a["retries"][j])
                trials.append(
                    {
                        **meta,
                        "trial": j,
                        "chosen": j == k,
                        "randomised_loss": a["loss"][j],
                        "prior_distance": np.linalg.norm(d.L @ (theta - z)) / d.unit,
                        **record,
                        **stats,
                    }
                )
                calibrations.append((theta, pred, a["raw"][j]))
            for j, scenario in enumerate(RUNS):
                plans.append(
                    {
                        **meta,
                        "scenario": scenario,
                        **raw_statistics(
                            b["trace"][j], b["flux"][j, :, -1], b["retries"][j]
                        ),
                    }
                )
            new = a["pred"][k]
            dry = new[: len(t.h)] == t.dry
            old = jac["fine"][: len(t.h)] == t.dry
            members.append(
                {
                    **meta,
                    "index": start + k,
                    "chosen": k,
                    "attempts": len(a["z"]),
                    "centre_loss": float(a["centre_loss"]),
                    "initial_loss": a["loss"][0],
                    "final_loss": a["loss"][k],
                    "initial_phi": a["phi"][0],
                    "phi": a["phi"][k],
                    "regular_rmse_m": trials[start + k]["regular_rmse"],
                    "dry": dry.sum(),
                    "wet_to_dry": (dry & ~old).sum(),
                    "dry_to_wet": (old & ~dry).sum(),
                    "recharge_factor": np.exp(a["z"][k, -5]),
                    "rain": np.exp(a["shifts"][0]),
                    "inlet": np.exp(a["shifts"][1]),
                    "demand": np.exp(a["shifts"][2]),
                    "lake_m": a["shifts"][3],
                    "river_m": a["shifts"][4],
                    "fit_seconds": float(a["seconds"]),
                    "future_seconds": float(b["seconds"]),
                }
            )
            forecasts.append(
                (
                    a["prior"],
                    a["noise"],
                    a["shifts"],
                    b["levels"],
                    b["flux"],
                    b["levels"] + dl,
                    b["flux"] + dq,
                )
            )
    save(diagnostics, "sensitivity")
    save(members, "members")
    save(trials, "trials")
    save(plans, "forecast_checks")
    controls, estimates, raw = map(np.stack, zip(*calibrations, strict=True))
    m = pd.DataFrame(members)
    x = controls[m["index"].to_numpy()]
    np.savez_compressed(OUT / "trials.npz", z=controls, pred=estimates, raw=raw)
    labels = ("prior", "noise", "shifts", "raw_levels", "raw_flux", "levels", "flux")
    data = {
        key: np.stack(v)
        for key, v in zip(labels, zip(*forecasts, strict=True), strict=True)
    }
    np.savez_compressed(
        OUT / "ensemble.npz", draw=m.draw, member=m.member, scenarios=RUNS, z=x, **data
    )
    parameter_tables(d, m, x)
    fits = []
    for key, idx in split(m.draw.to_numpy()):
        y = estimates[m["index"].to_numpy()[idx]]
        rec = metrics(t, y.mean(axis=0))
        part = m[idx]
        fits.append(
            {
                "group": key,
                "members": len(y),
                "median_initial_phi": part.initial_phi.median(),
                "median_final_phi": part.phi.median(),
                "phi_of_mean": rec["phi"],
                "rmse_of_mean_m": rec["regular_rmse"],
                "second_chosen": (part.chosen == 1).sum(),
                "shorter_steps_chosen": (part.chosen >= 2).sum(),
                "changed_wet_dry": ((part.wet_to_dry + part.dry_to_wet) > 0).sum(),
            }
        )
    save(fits, "calibration")
    from twin_diagnostics import audit, spread

    audit(d, m, estimates[m["index"].to_numpy()])
    spread(d, m, x, pd.DataFrame(trials))
    print(pd.DataFrame(fits).to_string(index=False), flush=True)
