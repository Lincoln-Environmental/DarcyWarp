"""Publish the joint five-year fit and reference-model checks."""

import shutil

import numpy as np
import pandas as pd

from full_report import summary
from joint_adjoint import CACHE, RESULT
from joint_covariance import curvature
from joint_fit import Fit
from joint_physics import BASE, HIGH, LOW, NAMES, SCALE
from joint_prior import Smooth
from joint_run import FLUX


def save(t, name):
    t.to_csv(RESULT / (name + ".csv"), index=False, float_format="%.12g")


def calibrated(tag):
    RESULT.mkdir(parents=True, exist_ok=True)
    a = Fit()
    m = a.dom
    space = np.load(CACHE / "space.npz")
    smooth = Smooth(m, float(space["edge_sd"]))
    z, y, J = a.start(tag)
    k, x = a.field(z)
    controls = space["mean"] + space["V"] @ z[: a.n]
    np.testing.assert_allclose(smooth.B @ controls, k, atol=1e-10)
    m.set_field(k, x)
    C, prior_sd, post_sd = curvature(a, J)
    np.savez_compressed(
        RESULT / "local.npz",
        V=space["V"],
        origin=space["mean"],
        z=z,
        J=J,
        C=C,
        scale=a.unit,
        extra=np.load(CACHE / f"{tag}_extra.npz")["J"],
        edge_sd=smooth.sd,
        names=np.asarray(NAMES),
        seed=622017,
    )
    t = (
        pd.read_csv("results/continuous/observations.csv")
        .drop(
            columns=[
                "first",
                "half",
                "weighted_residual",
                "low80",
                "high80",
                "projected_sd",
            ]
        )
        .rename(columns={"fitted": "k_only", "dry_fitted": "dry_k_only"})
    )
    v = np.load(CACHE / f"{tag}_verified.npy")
    np.testing.assert_allclose(v, y, rtol=1.0e-10, atol=1e-6)
    t["joint"] = a.t.complete(v)
    t["weighted_residual"] = t.weight * (t.joint - t.measured)
    t["dry_joint"] = False
    nh = len(a.t.h)
    t.loc[: nh - 1, "dry_joint"] = v[:nh] == a.t.dry
    save(t, "observations")
    scores = summary(t, ["archived", "baseline", "k_only", "joint"])
    save(scores, "scores")
    np.testing.assert_allclose(
        t.weighted_residual @ t.weighted_residual, a.score(z, y)[0], atol=1e-7
    )
    rows = []
    zero = np.zeros_like(smooth.seed)
    for label, c, r in [
        ("baseline", zero, np.zeros_like(x)),
        ("k_only", smooth.seed, np.zeros_like(x)),
        ("joint", controls, x),
    ]:
        data = float(scores.iloc[0][label + "_phi"])
        kcost, hcost = smooth.penalty(c) * a.unit**2
        fcost = a.unit**2 * (r @ r)
        contrast = smooth.ref / smooth.sd + smooth.M @ c
        rows.append(
            {
                "field": label,
                "phi": data,
                "anchor_k": kcost,
                "homogeneity": hcost,
                "other_parameters": fcost,
                "total": data + kcost + hcost + fcost,
                "edges": len(smooth.i),
                "rms_log_k_difference": smooth.sd * np.sqrt(np.mean(contrast**2)),
            }
        )
    save(pd.DataFrame(rows), "objective")
    np.testing.assert_allclose(
        rows[1]["total"] - rows[2]["total"],
        a.score(*a.start()[:2])[2] - a.score(z, y)[2],
        atol=2e-7,
    )
    sd = np.sqrt(C.diagonal()[a.n :])
    table = pd.DataFrame(
        {
            "parameter": NAMES,
            "reference": BASE,
            "low": BASE * np.exp(LOW * SCALE),
            "high": BASE * np.exp(HIGH * SCALE),
            "fitted": BASE * m.mult,
            "change_factor": m.mult,
            "at_lower": np.isclose(x, LOW),
            "at_upper": np.isclose(x, HIGH),
            "local_unbounded_sd_log": sd * SCALE,
            "prior_sd_log": SCALE,
        }
    )
    save(table, "parameters")
    cells = pd.DataFrame(np.argwhere(m.active), columns=["k", "i", "j"])
    cells["K_original"] = m.kt
    cells["K_fitted"] = m.kt * np.exp(k)
    cells["Sy_original"] = m.original[0]
    cells["Sy_fitted"] = m.sy
    cells["Ss_original"] = m.original[1]
    cells["Ss_fitted"] = m.ss
    cells["prior_sd_lnK"] = prior_sd
    cells["local_sd_lnK"] = post_sd
    cells.to_csv(
        RESULT / "cells.csv.gz",
        index=False,
        float_format="%.11g",
        compression={"method": "gzip", "mtime": 0},
    )
    with np.load(CACHE / f"{tag}.npz") as fit:
        flows = pd.DataFrame(fit["flux"], columns=FLUX)
        steps = pd.DataFrame(
            fit["trace"],
            columns=[
                "index",
                "iterations",
                "factorizations",
                "head_error",
                "max_flow_error",
            ],
        )
    flows.insert(0, "step", [s for _, s, _ in m.seq])
    flows.insert(0, "period", [p for p, _, _ in m.seq])
    flows.insert(2, "days", [m.model.periods[p][1][s] for p, s, _ in m.seq])
    save(flows, "budget")
    save(steps, "steps")
    for item in ["fd", "balance", "carry"]:
        shutil.copyfile(CACHE / f"{tag}_{item}.csv", RESULT / f"{item}.csv")
    shutil.copyfile(CACHE / f"{tag}.dw", RESULT / "fitted.dw")
    shutil.copyfile(CACHE / f"{tag}_mf6.zip", RESULT / "fitted-mf6.zip")
    lin = np.load(CACHE / f"{tag}_J.npz")
    extra = np.load(CACHE / f"{tag}_extra.npz")
    np.testing.assert_allclose(extra["pred"], y, atol=1e-7, rtol=0)
    update = a.solve(z, y, J) - z
    save(
        pd.DataFrame(
            [
                {
                    "accepted": tag,
                    "reverse_tangent_error": float(
                        np.load(CACHE / "kpass.npz")["transpose"]
                    ),
                    "final_linear_error": float(lin["err"]),
                    "extra_error": float(extra["err"]),
                    "remaining_projected_gain": 1
                    - a.score(z + update, y + J @ update)[2] / a.score(z, y)[2],
                    "max_native_difference": np.max(abs(v - y)),
                    "n_steps": len(flows),
                }
            ]
        ),
        "checks",
    )
    print(table.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print("SD reductions", np.quantile(1.0 - post_sd / prior_sd, [0, 0.5, 0.95, 1]))


if __name__ == "__main__":
    import sys

    calibrated(sys.argv[1])
