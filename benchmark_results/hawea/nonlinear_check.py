"""Propagate posterior draws through the nonlinear model at the first later date."""

from pathlib import Path

import numpy as np
import pandas as pd
from model_optimizer import PredictionEOF

from fit import CUTOFF
from windows import Trial


def compare(size=40):
    trial = Trial("temporal")
    out = Path("results/temporal")
    z = np.load(out / "controls.npy")
    fit = trial.t[trial.t.split == "fit"]
    forecast = trial.t[trial.t.nper == 131]
    y, _w, A, _ = trial.simulate(z, fit)
    center, _valid, G, _ = trial.simulate(z, forecast)
    sigma = fit.sigma.to_numpy()
    residual = y - fit.measured.to_numpy()
    noise = sigma * np.hypot(1.0, residual / sigma / CUTOFF) ** 1.5
    system = A @ A.T + np.diag(noise**2)
    rng = np.random.default_rng(2211)
    draws = []
    linear = []
    for i in range(size):
        eta = rng.normal(size=len(z))
        delta = eta - A.T @ np.linalg.solve(
            system, A @ eta + noise * rng.normal(size=len(y))
        )
        ynew, wet, *_ = trial.simulate(z + delta, forecast, False)
        if not wet.all():
            raise ValueError(("Dry forecast", i))
        draws.append(ynew)
        linear.append(center + G @ delta)
    draws = np.asarray(draws)
    linear = np.asarray(linear)
    eof = PredictionEOF.from_ensemble(draws)
    table = forecast[["name", "measured", "sigma"]].copy()
    table["center"] = center
    table["draw_mean"] = draws.mean(axis=0)
    table["linear_sd_same_draws"] = np.std(linear, axis=0, ddof=1)
    table["nonlinear_sd"] = eof.sd
    table["linearization_rmse"] = np.mean((draws - linear) ** 2, axis=0) ** 0.5
    table["correlation"] = [np.corrcoef(a, b)[0, 1] for a, b in zip(linear.T, draws.T)]
    table.to_csv(out / "draw_check.csv", index=False, float_format="%.10g")
    frame = pd.DataFrame(
        np.column_stack((linear, draws)),
        columns=[
            f"{label}_{s}" for label in ["linear", "nonlinear"] for s in forecast.site
        ],
    )
    frame.to_csv(out / "paired_draws.csv", index=False, float_format="%.10g")
    print(table.to_string(index=False))


if __name__ == "__main__":
    compare()
