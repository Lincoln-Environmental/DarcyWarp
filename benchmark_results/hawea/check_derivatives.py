"""Centered directional differences against re-solved nonlinear trajectories."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from windows import Trial


def check(which, start=0):
    trial = Trial(which)
    out = Path("results") / which
    out.mkdir(exist_ok=True, parents=True)
    z = (
        trial.zero
        if which == "temporal" and not start
        else np.load(out / "controls.npy")
    )
    rng = np.random.default_rng(345)
    rows = []
    if which == "temporal":
        dates = [118, 196, 248] if start else [1, 40, 92]
        tests = [trial.t[trial.t.nper == p] for p in dates]
    else:
        tests = [trial.t[trial.t.split != "dry"]]
    for t in tests:
        _y, w, G, _ = trial.simulate(z, t)
        direction = rng.normal(size=len(z))
        dh = G @ direction
        for eps in (0.002, 0.001):
            a, wa, *_ = trial.simulate(z + eps * direction, t, False)
            b, wb, *_ = trial.simulate(z - eps * direction, t, False)
            if not (w & wa & wb).all():
                raise ValueError("Target changed wet/dry state")
            fd = (a - b) / (2 * eps)
            err = np.linalg.norm(fd - dh) / max(np.linalg.norm(dh), 1.0e-12)
            row = {
                "first": t.nper.min(),
                "last": t.nper.max(),
                "n": len(t),
                "eps": eps,
                "relative_l2": err,
                "max_abs_error": np.max(abs(fd - dh)),
                "adjoint_norm": np.linalg.norm(dh),
                "fd_norm": np.linalg.norm(fd),
            }
            print(row, flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        out
        / (
            "derivatives_fitted.csv"
            if start or which == "spatial"
            else "derivatives_prior.csv"
        ),
        index=False,
        float_format="%.10g",
    )
    if max(row["relative_l2"] for row in rows) > 0.01:
        raise ArithmeticError(
            "Investigate finite-difference agreement or active-set changes"
        )


if __name__ == "__main__":
    check(sys.argv[1], int("fitted" in sys.argv))
