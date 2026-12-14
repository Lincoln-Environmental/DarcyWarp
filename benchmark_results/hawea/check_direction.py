"""Independent central differences through the 1,807-step nonlinear solve."""

import numpy as np
import pandas as pd

from full_fit import Fit
from history import OUT, WORK


def check():
    fit = Fit()
    with np.load(WORK / "reverse.npz") as rev:
        q, gradient = rev["q"], rev["gradient"]
    with np.load(WORK / "positive.npz") as pos, np.load(WORK / "negative.npz") as neg:
        np.testing.assert_array_equal(pos["logk"], -neg["logk"])
        direction = pos["logk"] / 1.0e-4
        dy = (pos["pred"] - neg["pred"]) / 2.0e-4
        fd = (float(pos["phi"]) - float(neg["phi"])) / 2.0e-4
    r = fit.w * (fit.base - fit.y)
    a = gradient.T @ direction
    b = q.T @ (fit.w * dy)
    analytic = 2 * (q.T @ r) @ a
    err = abs(analytic - fd) / abs(fd)
    norm = np.linalg.norm(a - b) / np.linalg.norm(b)
    print(
        "adjoint",
        analytic,
        "finite difference",
        fd,
        "relative error",
        err,
        "projected",
        norm,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        [
            {
                "epsilon": 1.0e-4,
                "adjoint_phi": analytic,
                "finite_difference_phi": fd,
                "relative_error": err,
                "projected_relative_l2": norm,
            }
        ]
    ).to_csv(OUT / "direction.csv", index=False, float_format="%.12g")
    if not max(err, norm) < 0.01:
        raise ArithmeticError("Investigate transient derivative discrepancy")


if __name__ == "__main__":
    check()
