"""Fine-step sensitivity expansion at the published joint DW fit."""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from history import Solves
from joint_adjoint import CACHE
from joint_fit import Fit
from joint_prior import Smooth

WORK = Path("cache/assessment")
OUT = Path("results/assessment")
TAG = "joint1"
DATES = pd.date_range("2015-07-19", periods=344, freq="7D")
N = 128


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.11g")


def masks(m):
    with np.load("irrigated.npz") as s:
        return s["mask"][:, m.active[0]]


def season(p):
    return (
        0
        if p == 0
        else int(np.clip((DATES[p - 1] + pd.Timedelta(days=3)).year - 2019, 0, 2))
    )


def draws(a):
    """Keep the original 32 paired randomisations exactly. Extend by 96 new draws."""
    with np.load(CACHE / "draws.npz") as q:
        old = dict(q)
    rng = np.random.default_rng(49271)
    with np.load(CACHE / "space.npz") as space:
        s = Smooth(a.dom, float(space["edge_sd"]))
        V = space["V"]
    n = N - len(old["prior"])
    samples = np.column_stack([s.sample(rng) for _ in range(n)])
    u = V.T @ s.precision(samples)
    tail = samples - V @ u
    np.testing.assert_allclose(V.T @ s.precision(tail), 0, atol=1e-9)
    prior = np.vstack((old["prior"], np.column_stack([u.T, rng.normal(size=(n, 10))])))
    noise = np.vstack((old["noise"], rng.normal(size=(n, a.t.number))))
    noise[:, a.t.w == 0] = 0
    extra = np.column_stack([old["delta"], s.B @ tail])
    np.savez(WORK / "draws.npz", prior=prior, noise=noise, extra=extra)


def launch():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    a = Fit()
    draws(a)
    z, y, J = a.start(TAG)
    m, t = a.dom, a.t
    m.set_field(*a.field(z))
    fields = np.load(CACHE / f"{TAG}_heads.npy", mmap_mode="r")
    D = np.ascontiguousarray(
        np.column_stack((a.D, np.load(WORK / "draws.npz")["extra"]))
    )
    n = D.shape[1]
    irrig = masks(m)
    solver = Solves(m)
    clock = time.perf_counter()
    x = np.zeros((m.n, n + 11))
    out = np.zeros((len(y), x.shape[1]))
    # Include dry records' actual heads before the historical replacement rule.
    raw = np.zeros_like(out)
    level = np.zeros(len(y))
    for step, (p, s, _) in enumerate(m.seq):
        h, old = fields[step], fields[max(0, step - 1)]
        d = m.evaluate(h, old, step)
        reg, dr = m.regional(h, old, step, d)
        rhs = m.storage_old(old, step)[:, None] * x
        rhs[:, :n] += m.k_matrix(d) @ D
        rhs[:, n : n + 10] += reg
        rhs[: m.unconf, -1] += reg[: m.unconf, 6] * irrig[season(p)]
        x = solver.solve(d, rhs)
        if s == 4:
            ix, yp, i, j, v = t.operator(p, h, (d.q, d.dq, d.cross))
            np.testing.assert_allclose(yp, y[ix], atol=1e-7)
            np.add.at(out, i, v[:, None] * x[j])
            ids = t.byperiod[p]
            raw[ids] = x[t.cell[ids]]
            level[ids] = h[t.cell[ids]]
            if p in t.river:
                for k in t.river[p]:
                    start, end = t.ranges[int(t.t.reach.iloc[k])]
                    out[k, n : n + 10] += dr[start:end].sum(axis=0)
        if step % 50 == 0 or step == 1806:
            print(
                "fine tangent",
                step,
                round(time.perf_counter() - clock, 2),
                solver.error,
                flush=True,
            )
    order = np.r_[0 : a.n, n : n + 11, a.n : n]
    A = out[:, order]
    np.testing.assert_allclose(A[:, :41], J, atol=2e-7, rtol=1e-8)
    np.testing.assert_allclose(
        A[:, 42:74], np.load(CACHE / f"{TAG}_extra.npz")["J"], rtol=1e-8, atol=2e-7
    )
    np.savez(
        WORK / "tangent.npz",
        A=A,
        raw=raw[:, order],
        level=level,
        end=x[:, order],
        seconds=time.perf_counter() - clock,
        error=solver.error,
    )


if __name__ == "__main__":
    launch()
