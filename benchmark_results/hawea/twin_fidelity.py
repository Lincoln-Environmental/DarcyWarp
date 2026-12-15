"""Replay the first sampled member per centre at the original transient resolution."""

import sys

import numpy as np

from assess_run import history, stress
from blank_fit import Design
from blank_run import Stepper, budget, domain, indices, trajectory
from twin_sensitivity import CACHE, OUT, TOL, WEEKS


def weekly_means(d, z, end, scale, shifts):
    """Time-weighted weekly means using the seven original steps."""
    m = d.m
    d.apply(z)
    history(m, "later")
    old = end.copy()
    ids = indices(d.t)
    solver = Stepper(m)
    levels = []
    rates = []
    r, h, w, l, v = shifts
    for p in range(1, WEEKS + 1):
        stress(
            m,
            p,
            scale,
            rain=np.exp(r),
            hill=np.exp(h),
            demand=np.exp(w),
            lake=l,
            river=v,
        )
        heads, flux, weights = [], [], []
        for i in range(7 * p - 6, 7 * p + 1):
            new, state = solver.advance(old, i, tol=TOL)
            weights.append(1 / m.seq[i][2])
            heads.append((old[ids] + new[ids]) * 0.5)
            flux.append(budget(m, new, state, p))
            old = new
        levels.append(np.average(heads, weights=weights, axis=0))
        rates.append(np.average(flux, weights=weights, axis=0))
    print("fine forecast", scale, shifts, flush=True)
    return (
        np.array(levels),
        np.array(rates),
        np.array(solver.stats),
        len(solver.retries),
    )


def replay(draw, cache=CACHE, folder=OUT):
    d = Design(domain(True))
    with np.load(cache / f"fit_{draw}_000.npz") as fit:
        z = fit["picked"] if "picked" in fit else fit["z"][int(fit["choice"])]
        shifts = fit["shifts"]
    d.apply(z)
    a = trajectory(d.m, d.t, unpack=False, tol=TOL)
    runs = [
        weekly_means(d, z, a["end"], scale, delta)
        for delta in (np.zeros(5), shifts)
        for scale in (1.0, 1.2)
    ]
    np.savez_compressed(
        folder / f"fine_{draw}.npz",
        z=z,
        pred=a["pred"],
        trace=a["trace"],
        closure=a["flux"][:, -1],
        retries=len(a["retries"]),
        levels=np.stack([x[0] for x in runs]),
        flux=np.stack([x[1] for x in runs]),
        future_trace=np.stack([x[2] for x in runs]),
        future_retries=[x[3] for x in runs],
    )
    print("fine replay complete", draw, flush=True)


if __name__ == "__main__":
    replay(int(sys.argv[1]))
