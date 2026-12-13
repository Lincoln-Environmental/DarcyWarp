"""Data-space, robust, iterated Gauss-Newton using the discrete DW adjoint."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from windows import Trial

CUTOFF = 2.0


def objective(z, y, d, sigma):
    r = (y - d) / sigma
    return 0.5 * (z @ z) + np.sum(r * r / (1 + np.hypot(1.0, r / CUTOFF)))


def proposal(z, y, G, d, sigma):
    # IRLS for the linearized robust subproblem with a standard normal prior.
    offset = y - d - G @ z
    cov = G @ G.T
    r = (y - d) / sigma
    for _ in range(100):
        alpha = np.linalg.solve(
            cov + np.diag(sigma**2 * np.hypot(1.0, r / CUTOFF)), -offset
        )
        new = (offset + cov @ alpha) / sigma
        if np.linalg.norm(new - r) < 1.0e-10 * (1 + np.linalg.norm(new)):
            return G.T @ alpha
        r = new
    raise ArithmeticError("IRLS did not converge")


def fit(trial, niter=3):
    t = trial.t
    t = t[t.split == "fit"]
    d = t.measured.to_numpy()
    sigma = t.sigma.to_numpy()
    z = trial.zero.copy()
    trace = []
    for it in range(niter + 1):
        y, wet, G, stats = trial.simulate(z, t)
        if not wet.all():
            raise ValueError(t[~wet].name.to_list())
        current = objective(z, y, d, sigma)
        r = (y - d) / sigma
        gradient = z + G.T @ (r / sigma / np.hypot(1.0, r / CUTOFF))
        row = {
            "iteration": it,
            "objective": current,
            "gradient_norm": np.linalg.norm(gradient),
            "rmse_m": np.sqrt(np.mean((y - d) ** 2)),
            "max_abs_log_change": abs(trial.B @ z).max(),
            "max_imbalance": stats[:, 3].max(),
        }
        trace.append(row)
        print(row, flush=True)
        if it == niter or row["gradient_norm"] < 1e-3:
            break
        step = proposal(z, y, G, d, sigma) - z
        if gradient @ step >= 0:
            raise RuntimeError("Expected descent")
        for frac in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            candidate = z + frac * step
            # Re-evaluate the nonlinear trajectory. Cache accepted sensitivities
            # for the next iteration and for the local covariance at the fit.
            prediction, valid, *_ = trial.simulate(candidate, t)
            if valid.all() and objective(
                candidate, prediction, d, sigma
            ) <= current + 1e-4 * frac * (gradient @ step):
                z = candidate
                break
        else:
            raise ArithmeticError("No acceptable step")
    return z, pd.DataFrame(trace)


def run(which):
    out = Path("results") / which
    out.mkdir(parents=True, exist_ok=True)
    trial = Trial(which)
    z, trace = fit(trial)
    trace.to_csv(out / "iterations.csv", index=False, float_format="%.10g")
    np.save(out / "controls.npy", z)
    print(trace)


if __name__ == "__main__":
    run(sys.argv[1])
