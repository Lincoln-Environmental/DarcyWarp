"""Audit iteration-limited center fits without changing the primary stop rule."""

import numpy as np
import pandas as pd

from freyberg.adjoint import Inverse
from freyberg.robust import CUTOFF, optimize, preconditioner
from freyberg.score import rmse
from freyberg.stress import Native, data


def refine():
    p, ix, y = data()
    with np.load("data.npz") as a:
        seed = int(a["seed"])
    with np.load("second.npz") as a:
        np.testing.assert_array_equal(a["y"], y)
        np.testing.assert_array_equal(a["ix"], ix)
        j = a["j"]
    rows = []
    for tag, cutoff in [("map", CUTOFF), ("gaussian", None)]:
        with np.load(tag + ".npz") as a:
            if a["nit"] < 30:
                continue
            z = a["z"]
        inv = Inverse(regional=True, fast=True)
        new, info = optimize(
            inv, ix, y, np.zeros_like(z), z, preconditioner(j), 60, cutoff
        )
        native = Native("refined")
        with np.load("truth.npz") as truth:
            for label, x in (("before", z), ("after", new)):
                sim = native.solve(x)[0]
                info[label + "_mm"] = 1000 * rmse(sim[7:] - truth["reference"][7:])
        print(seed, tag, info, flush=True)
        rows.append({"seed": seed, "percent": p, "method": tag, **info})
    if rows:
        pd.DataFrame(rows).to_csv("refined.csv", index=False)


if __name__ == "__main__":
    refine()
