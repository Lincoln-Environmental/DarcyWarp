"""Independent Hāwea start with the converted geometry and published observation operator."""

import time
from pathlib import Path

import numpy as np

from joint_forecast import weekly
from joint_physics import BASE, SCALE, Joint, Targets
from joint_run import Stepper, budget, indices

WORK = Path("cache/blank")
OUT = Path("results/blank")
START = np.array([1000.0, 1000.0, 1000.0, 1000.0, 100.0, 100.0, 1.0, 1.0, 1.0, 1.0])
INIT = np.log(START / BASE) / SCALE


class Fresh(Joint):
    def __init__(self):
        super().__init__()
        with np.load("blank_zones.npz") as data:
            self.inlet = data["inlet"][self.active]
        self.groups = [np.where(self.inlet == i)[0] for i in range(4)]
        self.pieces = np.ones(4)

    def period(self, p):
        first = p not in self.now
        f = super().period(p)
        if first:
            if np.any((f.injection > 0) & (self.inlet < 0)):
                raise ValueError(("unmapped inlet", p))
            for ids, v in zip(self.groups, self.pieces, strict=True):
                f.injection[ids] *= v
            f.rhs = f.recharge + f.injection - f.abstraction
        return f


def domain(fine=True):
    m = Fresh()
    m.kt = np.full(m.n, 10.0)
    m.original = (np.full(m.n, 0.1), np.full(m.n, 1.0e-4))
    m.set_field(np.zeros(m.n), INIT)
    if not fine:
        weekly(m)
    return m


def metrics(t, y):
    e = y - t.y
    reg = t.t.group.isin(["h_hf", "h_hf_riv"]).to_numpy()
    return {
        "phi": np.sum((t.w * e) ** 2),
        "regular_rmse": np.sqrt(np.mean(e[reg] ** 2)),
        "bias": np.mean(e[reg]),
        "river_phi": np.sum((t.w[-6:] * e[-6:]) ** 2),
        "dry": np.sum(y[: len(t.h)] == t.dry),
    }


def trajectory(m, t, unpack=True, tol=1.0e-8, *, phi_limit=None):
    n = len(m.seq)
    states = np.empty((n if unpack else 1, m.n))
    monitors = []
    out = np.full(t.number, np.nan)
    # A constant numerical guess from the lake boundary, independent of the fitted model.
    f = m.period(0)
    old = np.full(m.n, f.lake[f.ghb > 0].mean())
    run = Stepper(m)
    flux = []
    cells = indices(t)
    start = time.perf_counter()
    if phi_limit is not None and unpack:
        raise ValueError("partial trajectories cannot seed a reverse solve")
    partial = 0.0
    for i, (p, s, _) in enumerate(m.seq):
        h, d = run.advance(old, i, tol=tol)
        states[i if unpack else 0] = h
        monitors.append(h[cells])
        flux.append(budget(m, h, d, p))
        if s == 4:
            ix, y, *_ = t.operator(p, h, (d.q, d.dq, d.cross))
            out[ix] = y
            if phi_limit is not None:
                # A nonnegative sum can only increase as more observations arrive.
                partial += np.sum((t.w[ix] * (y - t.y[ix])) ** 2)
                if partial > phi_limit:
                    break
        old = h
        if i % 100 == 0 or i == n - 1:
            print(
                "progress",
                i,
                round(time.perf_counter() - start, 2),
                run.stats[-1][1:4],
                flush=True,
            )
    if (phi_limit is None or partial <= phi_limit) and not np.isfinite(out).all():
        raise ArithmeticError("incomplete predictions")
    return {
        "pred": out,
        "trace": np.asarray(run.stats),
        "flux": np.asarray(flux),
        "states": states,
        "end": states[-1].copy(),
        "retries": np.array(run.retries, dtype=int),
        "elapsed": time.perf_counter() - start,
        "monitors": np.asarray(monitors),
    }


if __name__ == "__main__":
    import sys

    print("start", time.ctime())
    WORK.mkdir(exist_ok=True, parents=True)
    b = sys.argv[1]
    if b not in ("fine", "coarse"):
        raise ValueError(b)
    m = domain(fine=b == "fine")
    t = Targets(m)
    a = trajectory(m, t, unpack=b != "fine")
    print(metrics(t, a["pred"]), np.abs(a["flux"][:, -1]).max(), flush=True)
    np.savez(WORK / f"start_{b}.npz", **a)
