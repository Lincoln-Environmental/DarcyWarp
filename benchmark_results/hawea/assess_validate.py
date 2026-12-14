"""Independent forecast checks using paired nonlinear trajectories and finite differences."""

import sys

import numpy as np

from assess_response import SD
from assess_run import run
from assess_tangent import TAG, WORK
from joint_adjoint import CACHE
from joint_fit import Fit


def direction():
    # Test a simultaneous parameter, unresolved K, initial-state and forcing change.
    rng = np.random.default_rng(46973)
    v = rng.normal(size=175)
    v[42:170] /= np.sqrt(128)
    v[170:] = [0.8, -0.5, 1.0, 1.0, -0.6]
    with np.load(WORK / "draws.npz") as d:
        tail = d["extra"] @ v[42:170]
    with np.load(WORK / "tangent.npz") as d:
        delta = d["end"] @ v[:170]
    with np.load(CACHE / f"{TAG}.npz") as t:
        start, z = t["end"], t["z"]
    eps = 1.0e-4
    results = []
    for e in (eps, -eps):
        r, inflow, pumping, lake, river = e * v[-5:] * SD
        results.append(
            run(
                Fit(),
                np.r_[z, 0.0] + e * v[:42],
                start + e * delta,
                factor=1.2,
                tail=e * tail,
                tol=2e-11,
                rain=1.0 + r,
                hill=1.0 + inflow,
                demand=1.0 + pumping,
                lake=lake,
                river=river,
            )
        )
    with np.load(WORK / "later_120_response.npz") as data:
        store = {"direction": v, "eps": eps}
        for k, key in [("means", "dmean"), ("ends", "dhead"), ("flux", "dflux")]:
            exact = data[key] @ v
            fd = (results[0][k] - results[1][k]) / (2 * eps)
            print(
                k,
                "relative",
                np.linalg.norm(fd - exact) / np.linalg.norm(exact),
                "peak error",
                np.abs(fd - exact).max(),
                flush=True,
            )
            store[k] = fd
    np.savez(WORK / "finite_difference.npz", **store)


def weekly_centre():
    with np.load(CACHE / f"{TAG}_weekly.npz") as q:
        start = q["end"]
    z = np.load(CACHE / f"{TAG}_z.npy")
    for scale in (100, 120):
        result = run(Fit(), z, start, factor=scale / 100.0)
        np.savez(WORK / f"centre_weekly_{scale}.npz", **result)


def direct(method, i, fit=None):
    if fit is None:
        fit = Fit()
    folder = CACHE / f"{TAG}_members"
    if method == "hybrid":
        with np.load(folder / f"{i:03d}_choice.npz") as q:
            which = "corrected" if q["accept"] else "linear"
    else:
        which = f"{method}16_2"
    with np.load(folder / f"{i:03d}_{which}.npz") as q:
        start, z = q["end"], q["z"]
    with np.load(WORK / "draws.npz") as d:
        tail = d["extra"][:, i]
    for scale in [100, 120] if method == "hybrid" else [100]:
        fn = WORK / f"check_{method}_{i}_{scale}.npz"
        if not fn.exists():
            results = run(fit, z, start, factor=scale / 100.0, tail=tail)
            np.savez(fn, **results)


def variants(case, verify):
    prefix = "verify" if verify else "fit"
    with np.load(WORK / f"{prefix}_{case}.npz") as q:
        start, z = q["end"], q["z"]
    with np.load(WORK / f"fit_{case}.npz") as q:
        tail = q["shift"]
    if len(z) > 41:
        z[41] -= z[37]
    for scale in [100, 120]:
        fn = WORK / f"check_{prefix}_{case}_{scale}.npz"
        if not fn.exists():
            results = run(Fit(), z, start, factor=scale / 100.0, fine=verify, tail=tail)
            np.savez(fn, **results)


if __name__ == "__main__":
    task, *items = sys.argv[1:]
    if task == "centre":
        weekly_centre()
    elif task == "fd":
        direction()
    elif task in ("hybrid", "ies", "global"):
        fit = Fit()
        for i in map(int, items):
            direct(task, i, fit)
    elif task in ("fit", "verify"):
        for case in items:
            variants(case, task == "verify")
    else:
        raise ValueError(task)
