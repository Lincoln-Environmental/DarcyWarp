"""Allocate the cost of a completed IES checkpoint across eight randomized fits."""

import json
from pathlib import Path

import numpy as np

from freyberg.adjoint import Inverse
from freyberg.budget import LIMIT
from freyberg.design import MEMBERS


def run(p):
    info = json.loads(Path(f"big{p}/budget.json").read_text())
    assert info["iteration"] >= 1
    inv = Inverse()
    remaining = info["cpu"]
    for i in range(MEMBERS):
        inv.fit(p, i, LIMIT, remaining / (MEMBERS - i))
        with np.load(f"adj_{p}_{i}.npz") as fit:
            remaining -= float(fit["cpu"])
            assert fit["nit"] > 0
    print("remaining", p, remaining, flush=True)


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
