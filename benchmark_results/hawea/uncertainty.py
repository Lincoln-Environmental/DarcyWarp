"""Local, conditional posterior and out-of-fit error diagnostics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from model_optimizer import PredictionEOF
from scipy.linalg import solve_triangular

from fit import CUTOFF
from windows import Trial


def posterior(B, G, fit, sigma, residual):
    # Woodbury in data space under local soft-L1 curvature.
    A = G[fit]
    var = sigma[fit] ** 2 * np.hypot(1.0, residual[fit] / sigma[fit] / CUTOFF) ** 3
    L = np.linalg.cholesky(A @ A.T + np.diag(var))

    def reduction(projected):
        return solve_triangular(L, projected, lower=True)

    T = reduction(A @ G.T)
    K = reduction((B @ A.T).T)
    sd_prior = np.asarray(B.power(2).sum(axis=1)).ravel()
    sd_fitted = sd_prior - np.sum(K**2, axis=0)
    if sd_fitted.min() < -1e-12:
        raise ArithmeticError("Negative K variance")
    post = G @ G.T - T.T @ T
    return 0.5 * (post + post.T), np.sqrt(sd_prior), np.sqrt(sd_fitted.clip(0.0))


def summary(t):
    rows = []
    for key, g in t.groupby("split", sort=False):
        for site, s in [("all", g)] + (
            list(g.groupby("site"))
            if g.site.nunique() <= 5
            else list(g.groupby("zone"))
        ):
            row = {"split": key, "subset": site, "n": len(s)}
            for variant in ("prior", "fitted"):
                r = s[variant] - s.measured
                row[variant + "_rmse_m"] = np.sqrt((r**2).mean())
                row[variant + "_bias_m"] = r.mean()
                row[variant + "_mae_m"] = abs(r).mean()
                row[variant + "_scaled_rmse"] = np.sqrt(((r / s.sigma) ** 2).mean())
                row[variant + "_coverage80"] = s.measured.between(
                    s[variant + "_low80"], s[variant + "_high80"]
                ).mean()
                row[variant + "_mean_width80_m"] = (
                    s[variant + "_high80"] - s[variant + "_low80"]
                ).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def report(which):
    trial = Trial(which)
    base = Path("results") / which
    z = np.load(base / "controls.npy")
    t = trial.t.query("split!='dry'").copy()
    y0, w0, G0, stats0 = trial.simulate(trial.zero, t)
    y, w, G, stats = trial.simulate(z, t)
    if not (w0 & w).all():
        raise ValueError(t[~(w0 & w)].name.tolist())
    train = t.split.to_numpy() == "fit"
    sigma = t.sigma.to_numpy()
    post, prior_sd, post_sd = posterior(
        trial.B, G, train, sigma, y - t.measured.to_numpy()
    )
    # The fit run uses exactly the same simulation up to the last fit target.
    trace = pd.read_csv(base / "iterations.csv")
    if not np.isclose(
        np.mean((y[train] - t.measured.to_numpy()[train]) ** 2) ** 0.5,
        trace.rmse_m.iloc[-1],
        atol=1e-7,
    ):
        raise ValueError("Out-of-sample replay differs from the fit trajectory")
    m = trial.model.model
    cells = pd.DataFrame(np.array(np.where(m.active)).T, columns=["k", "i", "j"])
    dk = trial.B @ z
    cells["initial_k_m_day"] = m.kx[m.active]
    cells["fitted_k_m_day"] = m.kx[m.active] * np.exp(dk)
    cells["delta_log_k"] = dk
    cells["prior_sd_log_k"] = prior_sd
    cells["post_sd_log_k"] = post_sd
    cells.to_csv(
        base / "cell_k.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 1},
    )
    for label, cov, center in [("prior", G0 @ G0.T, y0), ("fitted", post, y)]:
        eof = PredictionEOF.from_covariance(cov)
        t[label] = center
        t[label + "_head_sd"] = eof.sd
        t[label + "_low80"], t[label + "_high80"] = eof.intervals(
            center, probability=0.8, noise_sd=sigma
        )
        # EOFs of forecasts only, excluding measurement noise.
        out = PredictionEOF.from_covariance(cov[np.ix_(~train, ~train)])
        pd.DataFrame(
            out.loadings,
            index=t.name[~train],
            columns=[f"EOF{i + 1}" for i in range(len(out.fractions))],
        ).to_csv(base / (label + "_modes.csv"), float_format="%.10g")
        pd.DataFrame(
            {
                "mode": np.arange(1, len(out.fractions) + 1),
                "eigenvalue": out.eigenvalues,
                "fraction": out.fractions,
                "cumulative": out.fractions.cumsum(),
            }
        ).to_csv(base / (label + "_spectrum.csv"), index=False, float_format="%.10g")
    t.to_csv(base / "predictions.csv", index=False, float_format="%.10g")
    s = summary(t)
    s.to_csv(base / "scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(
        np.vstack([stats0, stats]),
        columns=["period", "step", "outer", "imbalance", "head_residual"],
    ).assign(run=["prior"] * len(stats0) + ["fitted"] * len(stats)).to_csv(
        base / "balance.csv", index=False, float_format="%.9g"
    )
    print(s[s.subset == "all"].to_string(index=False))
    print(
        "K marginal reductions", np.quantile(1 - post_sd / prior_sd, [0, 0.5, 0.95, 1])
    )


if __name__ == "__main__":
    report(sys.argv[1])
