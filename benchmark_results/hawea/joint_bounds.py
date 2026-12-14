"""Sample the bounded local Gaussian after marginalising the reduced K controls."""

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtri_exp

from joint_adjoint import RESULT
from joint_physics import BASE, HIGH, LOW, NAMES, SCALE
from joint_results import save


def truncated_normal(rng, mean, sd, low, high):
    # Work on the lower tail, even if the feasible interval is far above the mean.
    # Interpolate the two normal CDFs in log space to avoid numerical clipping.
    flip = np.where(mean < low, -1.0, 1.0)
    a = (low - mean) / sd * flip
    b = (high - mean) / sd * flip
    u = rng.random(mean.shape)
    q = np.logaddexp(np.log1p(-u) + log_ndtr(a), np.log(u) + log_ndtr(b))
    return mean + flip * sd * ndtri_exp(q)


def sample(mean, cov, first, seed=472052, chains=64, burn=128, keep=1024):
    rng = np.random.default_rng(seed)
    precision = np.linalg.inv(cov)
    sd = np.diag(precision) ** -0.5
    coef = np.eye(len(mean)) - precision / np.diag(precision)[:, None]
    x = np.tile(first, (chains, 1))
    x[::2] = rng.uniform(LOW, HIGH, size=x[::2].shape)
    trace = np.empty((keep, chains, len(mean)))
    for i in range(burn + keep):
        for j in range(len(mean)):
            mu = mean[j] + (x - mean) @ coef[j]
            x[:, j] = truncated_normal(rng, mu, sd[j], LOW[j], HIGH[j])
        if i >= burn:
            trace[i - burn] = x
    assert np.isfinite(trace).all() and np.all((trace >= LOW) & (trace <= HIGH))
    return trace


def regional():
    # Use the saved linearisation at the fitted field. The extra K tail is zero here.
    with np.load(RESULT / "local.npz") as s:
        J, C, scale, z = (s[k] for k in ["J", "C", "scale", "z"])
    t = pd.read_csv(RESULT / "observations.csv").iloc[: len(J)]
    w = t.weight.to_numpy() / scale
    G = w[:, None] * J
    b = w * (t.measured - t.joint).to_numpy() + G @ z
    m = len(NAMES)
    mu = (C @ (G.T @ b))[-m:]
    cov = C[-m:, -m:]
    trace = sample(mu, cov, z[-m:])
    half = len(trace) // 2
    a = np.concatenate(np.split(trace, 2), axis=1)
    W = a.var(axis=0, ddof=1).mean(axis=0)
    B = half * a.mean(axis=0).var(axis=0, ddof=1)
    rhat = np.sqrt((half - 1 + B / W) / half)
    if np.max(rhat) > 1.01:
        raise ArithmeticError(("split chain diagnostic", rhat))
    p = BASE * np.exp(trace.reshape(-1, m) * SCALE)
    q = np.quantile(p, [0.1, 0.5, 0.9], axis=0)
    result = pd.DataFrame(
        {
            "parameter": NAMES,
            "fitted": BASE * np.exp(z[-m:] * SCALE),
            "q10": q[0],
            "median": q[1],
            "q90": q[2],
            "mean": p.mean(axis=0),
            "sd": p.std(axis=0, ddof=1),
            "split_rhat": rhat,
        }
    )
    save(result, "bounded_local")
    print(result.to_string(index=False))


if __name__ == "__main__":
    regional()
