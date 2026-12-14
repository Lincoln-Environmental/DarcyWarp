"""Local sensitivity to recharge and the strength of preferred homogeneity."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from joint_adjoint import CACHE
from joint_fit import Fit
from joint_physics import BASE, SCALE
from joint_prior import Smooth
from joint_results import save


def profile(tag):
    a = Fit()
    z, y, J = a.start(tag)
    idx = a.n + 6
    keep = np.arange(len(z)) != idx
    G = a.w[:, None] * J
    b = a.w * (a.t.y - y) + G @ z
    A = np.vstack((G[:, keep], np.eye(keep.sum())))
    bound = tuple(item[keep] for item in a.bounds)
    rows = []
    for value in (0.50, 0.505, 0.51, 0.525, 0.55):
        fixed = z.copy()
        fixed[idx] = np.log(value / BASE[6]) / SCALE[6]
        refit = fixed.copy()
        result = lsq_linear(
            A,
            np.r_[b - G[:, idx] * fixed[idx], np.zeros(keep.sum())],
            method="bvls",
            tol=1e-12,
            bounds=bound,
        )
        if not result.success:
            raise ArithmeticError(result.message)
        refit[keep] = result.x
        for name, trial in [("fixed", fixed), ("profiled", refit)]:
            phi, prior, total = a.score(trial, y + J @ (trial - z))
            rows.append(
                {
                    "case": name,
                    "recharge": value,
                    "linear_phi": phi,
                    "shifted_penalty": prior,
                    "linear_total": total,
                    "control_distance": np.linalg.norm(trial - z),
                }
            )
    frame = pd.DataFrame(rows)
    frame["change"] = frame.linear_total - frame.groupby("case").linear_total.transform(
        "first"
    )
    save(frame, "recharge_profile")
    print(frame.round(5).to_string(index=False))


def preference(tag):
    """Vary only the penalty in the same tangent space at the K-only start."""
    a = Fit()
    z, y, J = a.start()
    G = a.w[:, None] * J
    b = a.w * (a.t.y - y) + G @ z
    with np.load(CACHE / "space.npz") as space:
        V, origin = space["V"], space["mean"]
    rows = []
    for divisor in (None, 5, 4, 3, 2.5, 1.6, 0.6):
        s = Smooth(a.dom, divisor or 3.0)
        # Quadratic plus linear part in the original coordinates V and origin.
        H = np.eye(len(z))
        H[: a.n, : a.n] = V.T @ V
        g = np.zeros_like(z)
        g[: a.n] = V.T @ origin
        if divisor:
            M = s.M @ V
            H[: a.n, : a.n] += M.T @ M
            g[: a.n] += M.T @ (s.ref / s.sd + s.M @ origin)
        L = np.linalg.cholesky(H)
        fit = lsq_linear(
            np.vstack((G, L.T)),
            np.r_[b, -np.linalg.solve(L, g)],
            bounds=a.bounds,
            method="bvls",
            tol=1e-12,
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        if divisor == 3:
            np.testing.assert_allclose(
                fit.x, np.load(CACHE / f"{tag}_z.npy"), atol=1e-7
            )
        controls = origin + V @ fit.x[: a.n]
        edge = s.ref + s.sd * (s.M @ controls)
        delta = abs(s.B @ s.mean) if divisor else np.zeros(a.dom.n)
        rows.append(
            {
                "divisor": divisor or "off",
                "prior_centre_median_abs_dlnK": np.median(delta),
                "prior_centre_p95_abs_dlnK": np.quantile(delta, 0.95),
                "linear_phi": a.score(fit.x, y + J @ (fit.x - z))[0],
                "rms_log_k_difference": np.sqrt(np.mean(edge**2)),
                "median_abs_dlnK": np.median(abs(s.B @ controls)),
                "recharge": BASE[6] * np.exp(fit.x[a.n + 6] * SCALE[6]),
            }
        )
    t = pd.DataFrame(rows)
    save(t, "preference")
    print(t.to_string(index=False))


if __name__ == "__main__":
    profile("joint1")
    preference("joint1")
