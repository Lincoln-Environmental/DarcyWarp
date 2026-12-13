"""Evaluate every method with native MF6, separating spatial and future holdouts."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import DENSITIES, HDS, MEMBERS, MONTHS, Design, heads


def rmse(x):
    return np.sqrt(np.mean(x**2))


def predict(d, Z):
    fields = np.stack([d.properties(z) for z in Z])
    simulations = np.stack([d.forward(z) for z in Z])
    if np.any(abs(simulations) > 1e10) or not np.isfinite(simulations).all():
        raise ValueError("Invalid head in evaluation")
    return fields, simulations


def metrics(d, ref, fields, sim, p):
    ix = d.select(p)
    rest = np.setdiff1d(np.arange(d.n), ix)
    bias = sim.mean(axis=0) - ref
    future = slice(max(MONTHS) + 1, None)
    forecast = sim[:, future]
    obs = ref[future]
    lo, hi = forecast.min(axis=0), forecast.max(axis=0)
    # Empirical continuous ranked probability score, all future active heads.
    # Each sorted member has i smaller and n-1-i larger partners.
    n = len(forecast)
    ranks = 2 * np.arange(n) + 1 - n
    ordered = np.sort(forecast, axis=0).mean(axis=(1, 2))
    crps = np.mean(abs(forecast - obs)) - ranks @ ordered / n**2
    row = {
        "percent": p,
        "sites": ix.size,
        "observations": len(MONTHS) * ix.size,
        "train_mm": 1000 * rmse(bias[MONTHS][:, ix]),
        "spatial_mm": 1000 * rmse(bias[MONTHS][:, rest]) if rest.size else np.nan,
        "future_mm": 1000 * rmse(bias[future]),
        "future_sd_mm": 1000 * np.mean(forecast.std(axis=0, ddof=1)),
        "future_range_coverage_pct": 100 * np.mean((lo <= obs) & (obs <= hi)),
        "future_crps_mm": 1000 * crps,
    }
    for j, name in enumerate(["hk", "ratio", "storage"]):
        delta = fields[:, j] - d.truth[j]
        row[f"{name}_median_abs_pct"] = 100 * np.median(
            abs(np.expm1(delta.mean(axis=0)))
        )
        row[f"{name}_member_median_abs_pct"] = 100 * np.median(abs(np.expm1(delta)))
        row[f"{name}_range_coverage_pct"] = 100 * np.mean(
            (delta.min(axis=0) <= 0) & (delta.max(axis=0) >= 0)
        )
    return row


def pest(d, p, root=None, iteration=2, *, observations=None):
    root = root or Path(f"pest{p}")
    members = len(d.prior)
    cols = [f"z{i}" for i in range(d.prior.shape[1])]

    def read(step):
        return (
            pd.read_csv(root / f"case.{step}.par.csv", index_col=0)
            .loc[list(range(members)), cols]
            .to_numpy()
        )

    np.testing.assert_allclose(read(0), d.prior, rtol=1.0e-5, atol=1.0e-6)
    target = pd.read_csv(root / "case.obs_data.csv", index_col=0)
    ix = d.select(p)
    if observations is None:
        observations = heads(Path("model") / HDS)[:, d.active][MONTHS][:, ix]
    truth = observations.ravel()
    obs = [f"h{i}" for i in range(truth.size)]
    np.testing.assert_allclose(target.loc[obs, "obsval"], truth)
    noisy = pd.read_csv(root / "case.obs+noise.csv", index_col=0).loc[
        list(range(members)), obs
    ]
    np.testing.assert_allclose(
        noisy, truth + d.noise[:, :, ix].reshape(members, -1), atol=6e-5
    )
    phi = pd.read_csv(root / "case.phi.actual.csv")
    return (
        read(iteration),
        int(phi.loc[phi.iteration == iteration, "total_runs"].item()),
        float((root / "seconds").read_text()) if (root / "seconds").exists() else None,
    )


def adjoint(p):
    files = [np.load(f"adj_{p}_{i}.npz") for i in range(MEMBERS)]
    return (
        np.stack([a["z"] for a in files]),
        sum(int(a["nfev"]) for a in files),
        sum(float(a["seconds"]) for a in files),
    )


def run():
    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    d.folder = Path("evaluation")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    out = Path("scoring")
    out.mkdir(exist_ok=True)

    def cached(name, z):
        path = out / f"{name}.npz"
        if path.exists():
            with np.load(path) as f:
                if np.array_equal(z, f["z"]):
                    return f["fields"], f["sim"]
        fields, sim = predict(d, z)
        np.savez_compressed(path, z=z, fields=fields, sim=sim)
        return fields, sim

    prior = cached("prior", d.prior)
    rows = []
    for p in DENSITIES:
        rows.append(dict(method="prior", **metrics(d, ref, *prior, p)))
        for method in ("ies", "adjoint"):
            if method == "ies":
                if not Path(f"pest{p}/seconds").exists():
                    continue
                z, count, seconds = pest(d, p)
            else:
                if not all(Path(f"adj_{p}_{i}.npz").exists() for i in range(MEMBERS)):
                    continue
                z, count, seconds = adjoint(p)
            row = dict(
                method=method,
                **metrics(d, ref, *cached(f"{method}{p}", z), p),
                evaluations=count,
                worker_seconds=seconds,
            )
            print(method, p, row["future_mm"], flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "scores.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    run()
