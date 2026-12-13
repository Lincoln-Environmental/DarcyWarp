"""Prior-whitened Gauss-Newton exploration and budgeted adjoint hops."""

import numpy as np

from ..freyberg.sketch import contract, sketch


def rms(z):
    return np.sqrt(np.mean(z * z))


def factor(p, x, width, run=None):
    """Linearise the noise-weighted data map around one accepted field."""
    p.predict(x)
    p.flow.bind()
    root = p.map.root()

    def check_time():
        if run is not None and run.clock()["wall"] >= run.limits.seconds:
            raise TimeoutError("Covariance exploration reached its time budget")

    def tangent(v):
        check_time()
        return p.jvp(root @ v)

    def reverse(w):
        check_time()
        return root.T @ p.vjp(w)

    return sketch(tangent, reverse, len(x), len(p.y), width=width, checks=0, sigma=1.0)


def perturb(p, rng, scale):
    """Correlated draws with an optional regional envelope."""
    m = p.map
    z = m.root() @ rng.standard_normal(m.n)
    if scale:
        centre = m.positions[rng.integers(m.n)]
        r = np.sum(((m.positions - centre) / scale) ** 2, axis=1)
        z *= np.exp(-0.5 * r)
    return z / max(rms(z), 1.0e-12)


def novel(x, history, tol):
    return all(rms(x - y) > tol for y in history)


def probe(run, z, kind):
    p = run.p
    value, _ = p.evaluate(z, gradient=False)
    row = dict(stage=kind, weight=1.0, **p.stats, **run.clock())
    run.rows.append(row)
    run.predictions.append(p.pred.copy())
    if p.map.n < 10000:
        run.params.append(z)
    if run.best is None or value < run.best[0]:
        run.best = value, z, len(run.rows) - 1
    return value


def covariance(run, width=6):
    """Contrast equal prior lengths in a leading and a contracted direction."""
    p = run.p
    _, x, idx = run.best
    result = factor(p, x, width, run)
    s, b = result["s"], result["basis"]
    u = contract(run.rng.normal(size=len(x)), s, b)
    weak = u / np.linalg.norm(u)
    directions = [("strong", b[0]), ("weak+", weak), ("weak-", -weak)]
    selected = np.inf
    start = x
    for name, v in directions:
        if run.clock()["wall"] >= run.limits.seconds:
            raise TimeoutError("No time for additional probes")
        distance = 1.5 if p.map.n < 10000 else 0.025 * np.sqrt(len(x))
        z = np.clip(x + distance * (p.map.root() @ v), *p.map.bounds)
        phi = probe(run, z, name)
        a = run.rows[idx]
        run.events.append(
            {
                "stage": name,
                "spectrum": s.tolist(),
                "dot": result["dot"],
                "base": idx,
                "trial": len(run.rows) - 1,
                "delta_phi": phi - a["phi"],
                "distance": rms(z - x),
                "delta_head": rms((p.pred - run.predictions[idx])[p.train]),
                "delta_river": p.stats["river"] - a["river"],
                "delta_coast": p.stats["coast"] - a["coast"],
            }
        )
        if name.startswith("weak") and phi < selected:
            start = z
            selected = phi
    return start


def hops(run, first=None):
    p, limits = run.p, run.limits
    m = p.map
    scale, amplitude = 170.0, 0.08
    stale = 0
    attempts = []
    solutions = [run.best[1]]

    def retain(before, idx, old, x, z):
        nonlocal stale, scale, amplitude
        gain = 1.0 - run.best[0] / old
        distinct = novel(z, solutions, 0.01)
        keep = bool(distinct and run.rows[idx]["phi"] <= 1.02 * run.best[0])
        if keep:
            solutions.append(z)
        run.events.append(
            {
                "stage": "hop",
                "trial": before,
                "refined": idx,
                "gain": gain,
                "retained": keep,
                "distance": rms(z - x),
                "scale": scale,
                "amplitude": amplitude,
            }
        )
        if gain > limits.min_gain:
            stale = 0
            amplitude = max(0.025, amplitude * 0.65)
            scale = max(45.0, scale * 0.6)
        else:
            stale += 1
            amplitude = min(0.3, amplitude * 1.5)
            scale = min(450.0, scale * 1.6)

    if run.shared_cov:
        # Restore the first hop, including its consumed random direction.
        run.rng.normal(size=m.n)
        first_idx = next(
            i for i, r in enumerate(run.rows) if r["stage"] == "contracted"
        )
        base = int(np.argmin([r["phi"] for r in run.rows[:first_idx]]))
        idx = first_idx + int(np.argmin([r["phi"] for r in run.rows[first_idx:]]))
        attempts.append(run.params[first_idx])
        solutions = [run.params[base]]
        retain(first_idx, idx, run.rows[base]["phi"], solutions[0], run.params[idx])
    while (
        run.used() + 4 <= limits.pairs
        and run.clock()["wall"] < limits.seconds
        and stale < limits.patience
    ):
        old, x, _ = run.best
        for _ in range(8):
            if first is not None:
                trial, first = first, None
            else:
                d = perturb(p, run.rng, scale)
                trial = np.clip(x + amplitude * d, *m.bounds)
            if novel(trial, attempts + solutions, 0.01):
                break
        else:
            break
        attempts.append(trial)
        before = len(run.rows)
        left = limits.pairs - run.used()
        block = left if left <= limits.pairs * 0.32 else int(left / 2)
        z = run.stage(trial, run.used() + block, "refine")
        if len(run.rows) == before:
            break
        idx = before + int(np.argmin([r["phi"] for r in run.rows[before:]]))
        retain(before, idx, old, x, z)
    run.retained = solutions


def search(run, x, method):
    n = run.limits.pairs
    if method not in ("hop", "cov", "hybrid"):
        raise ValueError(method)
    if n < 32:
        raise ValueError("At least 32 solve pairs required for exploration")
    if not run.rows:
        run.stage(x, n // 2, "local")
    if run.clock()["wall"] >= run.limits.seconds:
        return run.best[1]
    if method == "hop" or run.shared_cov:
        hops(run)
    else:
        try:
            start = covariance(run)
        except TimeoutError:
            return run.best[1]
        if method == "cov":
            run.stage(start, n, "contracted")
        else:
            hops(run, start)
    return run.best[1]
