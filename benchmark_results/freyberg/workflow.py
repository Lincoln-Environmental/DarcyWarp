"""Run localized DarcyWarp IES under the cost of the full adjoint workflow."""

import sys

import numpy as np
import pandas as pd

from freyberg.budget import run
from freyberg.design import MONTHS, SIGMA, Design
from freyberg.dw_ies import Driver
from freyberg.rml_confirm import FRESH
from freyberg.sketch import ROOT


def design(n):
    d = Design("model", n)
    if n == 32:
        d.prior = np.random.default_rng(4200).standard_normal((FRESH.stop, 3 * d.n))[
            FRESH.start :
        ]
        d.noise = (
            SIGMA
            * np.random.default_rng(4201).standard_normal(
                (FRESH.stop, len(MONTHS), d.n)
            )[FRESH.start :]
        )
    elif n != 100:
        raise ValueError(n)
    return d


def costs(p):
    single = (
        pd.read_csv(ROOT / "scores.csv")
        .query("comparison=='fixed' and percent==@p")
        .iloc[0]
    )
    sketch = (
        pd.read_csv(ROOT / "randomized" / "scores.csv")
        .query("rank==160 and percent==@p")
        .iloc[0]
    )
    rml = (
        pd.read_csv(ROOT / "rml" / "scores.csv")
        .query("method=='RML' and percent==@p")
        .iloc[0]
    )
    return {
        "map_cpu": single.cpu,
        "sketch_cpu": sketch.sketch_cpu,
        "rml_cpu": rml.fit_cpu,
    }


def fit(n, p):
    cap = float(sum(costs(p).values()))
    print("cap", cap, flush=True)
    d = design(n)
    # The 32-member paired prior differs from the cached 100-member design.
    driver = Driver(n, cached=(n == 100))
    run(p, localized=True, members=n, cap=cap, driver=driver, design=d)


if __name__ == "__main__":
    fit(int(sys.argv[1]), int(sys.argv[2]))
