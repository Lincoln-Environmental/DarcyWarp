"""A localised iterative ensemble smoother using ensemble-space ES-MDA updates."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist

from assess_members import hybrid
from assess_tangent import WORK
from joint import run
from joint_physics import RID


def localisation(a, radius=3000.0):
    # Squared K pattern mass assigned to 100 m columns is a spatial support map.
    # The integrated taper avoids choosing one point for a nonlocal K pattern.
    m, t = a.dom, a.t
    if radius is None:
        return np.ones((a.n + 10, t.number))
    xy = np.argwhere(m.active[0]) * 100.0
    river = xy[t.routes % m.unconf]
    o = [np.array(x) for x in xy[t.cell % m.unconf]]
    for idx in t.r.reach:
        lo, hi = t.ranges[int(idx)]
        o.append(river[lo:hi].mean(axis=0))
    sensors, inv = np.unique(np.array(o), axis=0, return_inverse=True)
    L = np.ones((a.n + 10, len(sensors)))
    kernel = np.exp(-0.5 * cdist(xy, sensors, "sqeuclidean") / radius**2)
    support = (a.D.reshape(3, m.unconf, -1) ** 2).sum(axis=0)
    L[: a.n] = support.T @ kernel
    L[: a.n] /= L[: a.n].max(axis=1, keepdims=True)
    for j in range(6):
        distance = cdist(river[RID == j], sensors).min(axis=0)
        L[a.n + j] = np.exp(-0.5 * (distance / radius) ** 2)
    return L[:, inv.ravel()]


def update(h, z, y, prior_noise, L, alpha):
    """Solve a local ensemble analysis for each retained control."""
    n, k = z.shape
    a = h.fit
    Y = (y - a.t.y) * a.w
    anomaly = Y - Y.mean(axis=0)
    X = z - z.mean(axis=0)
    innovation = (np.sqrt(alpha) * prior_noise - Y).T
    proposed = z.copy()
    for j in range(k):
        product = anomaly * L[j]
        H = product @ anomaly.T + (n - 1) * alpha * np.eye(n)
        gain = np.linalg.solve(H, X[:, j]) @ product
        proposed[:, j] += gain @ innovation
    return np.clip(proposed, *a.bounds)


def noise(h, n, j):
    if j == 0:
        return h.noise[:n]
    v = np.random.default_rng(51984 + j).normal(size=(n, len(h.y)))
    v[:, h.fit.t.w == 0] = 0
    return v


def linear(h, n, local=True, iterations=2):
    a = h.fit
    L = localisation(a, 3000 if local else None)
    z = np.clip(h.prior[:n], *a.bounds)
    steps = []
    for j in range(iterations + 1):
        pred = h.y + (z - h.z) @ h.J.T + h.extra[:, :n].T
        steps.append((z, pred))
        if j < iterations:
            z = update(h, z, pred, noise(h, n, j), L, iterations)
    return steps


def simulations(h, key, z, indices):
    for i in indices:
        path = h.folder / f"{i:03d}_{key}.npz"
        cpu = time.process_time()
        existing = path.is_file()
        state = h.trial(i, z[i], key)
        elapsed = time.process_time() - cpu
        clock = WORK / f"{key}_{i}_timing.npy"
        if not existing:
            np.save(clock, [elapsed, state["elapsed"]])
        if not clock.is_file():
            raise FileNotFoundError(f"Missing timing for {key}, member {i}")
        print(key, i, state["phi"], time.ctime(), flush=True)


def nonlinear(n=16, iterations=2, local=True, workers=1):
    h = hybrid()
    L = localisation(h.fit, 3000.0 if local else None)
    z = np.clip(h.prior[:n], *h.fit.bounds)
    for j in range(iterations + 1):
        # The two analyses use exactly the same prior trajectories.
        label = "ies" if local or not j else "global"
        key = f"{label}{n}_{j}"
        if workers > 1 and j:
            np.save(WORK / f"{key}_field.npy", z)
            with ThreadPoolExecutor(workers) as pool:
                jobs = [
                    pool.submit(run, "assess_ies", "chunk", key, *range(i, n, workers))
                    for i in range(workers)
                ]
                for result in jobs:
                    result.result()
        else:
            simulations(h, key, z, range(n))
        pred = []
        timing = []
        for i in range(n):
            with np.load(h.folder / f"{i:03d}_{key}.npz") as q:
                np.testing.assert_allclose(q["z"], z[i], atol=1e-9)
                assert len(q["trace"]) == 259 and q["trace"][:, 3].max() < 1.0e-8
                pred.append(q["pred"])
                timing.append(np.load(WORK / f"{key}_{i}_timing.npy"))
        y = np.asarray(pred)
        if local or j:
            np.savez(WORK / (key + ".npz"), z=z, y=y, clock=timing)
        if j < iterations:
            z = update(h, z, y, noise(h, n, j), L, iterations)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        nonlinear()
    elif sys.argv[1] == "chunk":
        simulations(
            hybrid(),
            sys.argv[2],
            np.load(WORK / f"{sys.argv[2]}_field.npy"),
            map(int, sys.argv[3:]),
        )
    elif sys.argv[1] == "global":
        nonlinear(local=False, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    else:
        raise ValueError(sys.argv[1])
