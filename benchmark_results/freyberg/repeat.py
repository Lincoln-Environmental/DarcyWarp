"""Paired noise/outlier challenges on six independent, preassigned test cases."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.adjoint import REGIONAL
from freyberg.design import MONTHS, SIGMA
from freyberg.robust import center, initialize
from freyberg.score import rmse
from freyberg.stress import Native, create, data

# density, clustered, recharge factor
CASES = {
    9201: (1, False, 0.85),
    9202: (1, True, 1.15),
    9203: (2, True, 1.1),
    9204: (2, False, 0.9),
    9205: (3, False, 1.25),
    9206: (3, True, 0.75),
}


def run(seed):
    p, clustered, rch = CASES[seed]
    create(p, seed, clustered=clustered, recharge=rch)
    _, ix, noisy = data()
    rows = []
    native = Native("eval")
    reuse = None
    archive = {"ix": ix}
    for contaminated in (False, True):
        y = noisy.copy()
        if contaminated:
            rng = np.random.default_rng(seed + 2000)
            bad = rng.choice(y.size, round(0.05 * y.size), replace=False)
            y.flat[bad] += SIGMA * 10 * rng.choice([-1, 1], size=len(bad))
        np.savez("data.npz", ix=ix, y=y, p=p, seed=seed)
        reuse = initialize(reuse=reuse)
        center(None, posterior=False)
        center(posterior=False)
        archive[f"target_{int(contaminated)}"] = y
        for name in ("gaussian", "map"):
            with np.load(name + ".npz") as f:
                z = f["z"]
                archive[f"{name}_{int(contaminated)}"] = z
                sim, _ = native.solve(z)
                replay = np.max(abs(sim[MONTHS][:, ix] - f["sim"])) * 1000
                if replay > 0.5:
                    raise ArithmeticError("Unexpected native head discrepancy")
                with np.load("truth.npz") as a:
                    err = 1000 * rmse(sim[7:] - a["reference"][7:])
                rows.append(
                    {
                        "seed": seed,
                        "percent": p,
                        "clustered": clustered,
                        "outliers": contaminated,
                        "method": name,
                        "future_mm": err,
                        "recharge": rch,
                        "estimate": np.exp(REGIONAL[-1] * z[-1]),
                        "replay_mm": replay,
                        "steps": int(f["nit"]),
                        "rejected": int(f["rejected"]),
                        "status": str(f["status"]),
                    }
                )
                print(rows[-1], flush=True)
    np.savez_compressed("repeat.npz", **archive)
    pd.DataFrame(rows).to_csv(Path("repeat.csv"), index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]))
