"""Randomized maximum likelihood from rank-160 Laplace starts."""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from freyberg.adjoint import Inverse
from freyberg.design import MONTHS, SIGMA
from freyberg.rank_test import contract
from freyberg.sketch import ROOT


def inputs(p):
    with np.load(ROOT / "fits.npz") as f:
        center = f[f"adj_fixed_{p}"]
    with np.load(ROOT / "randomized" / "posterior.npz") as f:
        v = f[f"basis{p}"][:160]
        s = f[f"s{p}"][:160]
    return center, s, v


def fit(inv, p, i, limit=12, posterior=None):
    out = Path(f"fit_{p}_{i}.npz")
    if out.exists():
        return
    d = inv.d
    ix = d.select(p)
    center, s, v = inputs(p) if posterior is None else posterior
    n = len(center)
    prior = np.random.default_rng(4200).standard_normal((i + 1, n))[-1]
    noise = np.random.default_rng(4201).standard_normal((i + 1, len(MONTHS), d.n))[-1]
    target = (inv.ref[MONTHS] + SIGMA * noise)[:, ix]
    start = time.process_time()
    path = []
    calls = 0

    def objective(u):
        nonlocal calls
        calls += 1
        z = center + contract(u, s, v)
        val, g = inv.solve(z, (ix, target))
        delta = z - prior
        return val + 0.5 * (delta @ delta), contract(g + delta, s, v)

    def record(u, value):
        path.append(
            (time.process_time() - start, calls, value, center + contract(u, s, v))
        )
        if len(path) in (1, 5, 9, 13, 17):
            print(p, i, len(path) - 1, calls, value, flush=True)

    def fun(u):
        val, g = objective(u)
        if calls == 1:
            record(u, val)
        return val, g

    def accepted(intermediate_result):
        record(intermediate_result.x, intermediate_result.fun)

    result = minimize(
        fun,
        prior,
        jac=True,
        method="L-BFGS-B",
        callback=accepted,
        options={"maxiter": limit, "ftol": 1e-10},
    )
    cpu, evals, cost, z = zip(*path, strict=True)
    assert np.max(np.abs(z)) < 6
    np.savez_compressed(
        out, cpu=cpu, evals=evals, cost=cost, z=z, status=str(result.message)
    )


if __name__ == "__main__":
    inv = Inverse()
    for i in range(int(sys.argv[1]), int(sys.argv[2])):
        for p in (10, 25, 50):
            fit(inv, p, i)
