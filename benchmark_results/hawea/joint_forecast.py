"""One week per step for ensemble screening. Fine runs keep the original schedule."""

from pathlib import Path

import numpy as np
import pandas as pd

from joint_adjoint import CACHE
from joint_physics import Targets
from joint_run import SITES, Stepper, budget, forward, indices


def weekly(dom):
    dom.seq = [dom.seq[0]] + [
        (p, 4, dom.model.dx * dom.model.dy / 7.0) for p in range(1, 259)
    ]


def future(dom, old, pump=1.0, fine=False, weeks=86, year=3):
    """Repeat one of the last four 52-week forcing sequences. Default to the final year."""
    prev = dom.pumping
    dom.pumping = pump
    dom.now = {}
    stepper = Stepper(dom)
    ids = indices(Targets(dom))
    heads, flux = [], []
    for w in range(weeks):
        p = 51 + 52 * year + w % 52
        rates = []
        if fine:
            steps = range(1 + (p - 1) * 7, 1 + p * 7)
        else:
            steps = [p]
        for step in steps:
            h, d = stepper.advance(old, step, tol=1e-8)
            rates.append(budget(dom, h, d, p))
            old = h
        heads.append(h[ids])
        weights = [1 / dom.seq[j][2] for j in steps]
        flux.append(np.average(rates, weights=weights, axis=0))
    dom.pumping = prev
    dom.now = {}
    return {
        "heads": np.array(heads),
        "flux": np.array(flux),
        "trace": np.array(stepper.stats),
    }


def extract(path):
    import hashlib

    if (
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        != "6a061ac9dbf27b12852eae7fe0c43c3c1315a5a8150eb4ff7d50d331690b16fc"
    ):
        raise ValueError("Use the pinned ORC daily series")
    t = pd.read_csv(path, comment="#")
    t.index = pd.to_datetime(t.pop("TimeStamp"), format="%d/%m/%Y %H:%M")
    t.columns = [
        "h_" + col.split("@")[1].lower().replace("/", "_") for col in t.columns
    ]
    groups = t.loc["2020-06-28":"2022-02-19", SITES].resample("W-SAT")
    truth = groups.mean().where(groups.count() == 7)
    assert truth.shape == (86, 5) and truth.count().sum() == 289
    truth.to_csv("later_heads.csv", index_label="week_ending", float_format="%.11g")


if __name__ == "__main__":
    import sys

    from joint_fit import Fit

    tag = sys.argv[1]
    a = Fit()
    z = np.load(CACHE / f"{tag}_z.npy")
    a.dom.set_field(*a.field(z))
    weekly(a.dom)
    out = forward(a.dom, tol=1.0e-8)
    np.savez(CACHE / f"{tag}_weekly.npz", **out)
    print("weekly", a.score(z, out["pred"]), flush=True)
    for mult, scenario in [(1.0, "repeat"), (1.2, "pump")]:
        r = future(a.dom, out["end"], mult)
        np.savez(CACHE / f"{tag}_{scenario}.npz", **r)
        print(scenario, r["flux"].mean(axis=0), flush=True)
