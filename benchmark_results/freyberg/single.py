"""One deterministic MAP fit from prior draw zero, with accepted checkpoints."""

import time

import numpy as np
from scipy.optimize import minimize

from freyberg.adjoint import Inverse
from freyberg.design import MONTHS


def run(p, limit=370, *, targets=None):
    inv = Inverse()
    d = inv.d
    if targets is None:
        ix = d.select(p)
        y = inv.ref[MONTHS][:, ix]
    else:
        ix, y = targets
    path = []
    calls = 0

    def obj(z):
        nonlocal calls
        calls += 1
        val, g = inv.solve(z, (ix, y))
        return (val + 0.5 * z @ z) / y.size, (g + z) / y.size

    def accepted(intermediate_result):
        elapsed = time.process_time() - start
        path.append(
            (elapsed, calls, intermediate_result.fun, intermediate_result.x.copy())
        )
        print(len(path), elapsed, calls, intermediate_result.fun, flush=True)
        if elapsed >= limit:
            raise StopIteration

    start = time.process_time()
    fit = minimize(
        obj,
        d.prior[0],
        method="L-BFGS-B",
        jac=True,
        callback=accepted,
        bounds=[(-6.0, 6.0)] * d.prior.shape[1],
        options={"maxiter": 180, "ftol": 1e-10},
    )
    cpu, evals, cost, z = zip(*path, strict=True)
    np.savez_compressed(
        f"single{p}.npz", cpu=cpu, evals=evals, cost=cost, z=z, status=str(fit.message)
    )


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
