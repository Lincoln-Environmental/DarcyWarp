"""Hold parameters and initial head fixed and change only the repeated forcing year."""

import sys

import numpy as np
import pandas as pd

from joint_adjoint import CACHE, RESULT
from joint_fit import Fit
from joint_forecast import future, weekly
from joint_predictions import scores
from joint_results import save
from joint_run import SITES


def reference(tag):
    f = Fit()
    f.dom.set_field(*f.field(np.load(CACHE / f"{tag}_z.npy")))
    weekly(f.dom)
    start = np.load(CACHE / f"{tag}_weekly.npz")["end"]
    items = []
    for i in range(4):
        trial = CACHE / (f"{tag}_repeat.npz" if i == 3 else f"{tag}_year{i}.npz")
        if not trial.is_file():
            np.savez(trial, **future(f.dom, start, year=i))
        with np.load(trial) as d:
            items.append(dict(d))
        print("start period", 51 + i * 52, flush=True)
    data = {k: np.stack([a[k] for a in items]) for k in items[0]}
    np.savez_compressed(RESULT / "reference.npz", **data)
    t = pd.read_csv("later_heads.csv", index_col="week_ending")[SITES]
    sd = pd.read_csv("heads.csv").groupby("site").sigma.median().loc[SITES].to_numpy()
    draws = {"period_" + str(51 + j * 52): data["heads"][j : j + 1] for j in range(4)}
    draws["four_years"] = data["heads"]
    _, table = scores(draws, t, sd)
    save(table, "reference_scores")
    print(
        table[(table.site == "all") & (table.interval == "observation")].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    reference(sys.argv[1])
