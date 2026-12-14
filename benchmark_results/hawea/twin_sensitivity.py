"""Recompute transient sensitivities for Hāwea draws 14 and 34 in the 134-control basis."""

import sys
import time
from pathlib import Path

import numpy as np

from assess_run import history, stress
from blank_adjoint import reverse
from blank_fit import Design
from blank_run import OUT as SOURCE
from blank_run import Stepper, budget, domain, indices, trajectory
from history import Solves
from joint_physics import SCALE

OUT = Path("results/twins")
CACHE = Path("cache/twins")
LABELS = {14: "rank1", 34: "rank3"}
TOL = 1.0e-8
WEEKS = 52


def load_fit(draw):
    with np.load(SOURCE / f"{LABELS[draw]}.npz") as f:
        return f["z"], f["pred"]


def calibration(d, z):
    d.apply(z)
    return trajectory(d.m, d.t, tol=TOL)


def projected_check(d, sim, J):
    g = reverse(d.m, d.t, sim["states"], sim["pred"])
    jt = d.project(g)
    expected = g["q"].T @ (d.t.w[:, None] * J)
    rel = np.linalg.norm(expected - jt) / np.linalg.norm(expected)
    print("adjoint check", rel, flush=True)
    if rel > 1e-7:
        raise ArithmeticError("adjoint and tangent disagree")
    return {"Q": g["q"], "adj": jt, "reverse_error": g["linear"], "relative": rel}


def advance(d, solver, x, h, old, i, state):
    """Derivative of the implicit DW step including the four separate inlet fields."""
    m = d.m
    rhs = m.storage_old(old, i)[:, None] * x
    reg, dr = m.regional(h, old, i, state)
    rhs[:, : d.a] += m.k_matrix(state) @ d.k
    u = slice(m.unconf)
    rhs[u, d.a : d.b] += d.y * (reg[u, 7] / SCALE[7])[:, None]
    rhs[:, d.b : d.c] += d.s * (reg[:, 8] / SCALE[8])[:, None]
    rhs[:, d.c : d.c + 7] += reg[:, :7] / SCALE[:7]
    p = m.seq[i][0]
    f = m.period(p)
    for j, ix in enumerate(m.groups):
        rhs[ix, d.c + 7 + j] += f.injection[ix]
    return solver.solve(state, rhs), dr[:, :7] / SCALE[:7]


def tangent(d, sim):
    m, t = d.m, d.t
    solver = Solves(m)
    x = np.zeros((m.n, d.n))
    J = np.zeros((t.number, d.n))
    states = sim["states"]
    clock = time.perf_counter()
    for i, (p, s, _) in enumerate(m.seq):
        h, old = states[i], states[max(i - 1, 0)]
        a = m.evaluate(h, old, i)
        x, dr = advance(d, solver, x, h, old, i, a)
        if s == 4:
            ix, y, b, c, v = t.operator(p, h, (a.q, a.dq, a.cross))
            np.testing.assert_allclose(sim["pred"][ix], y, rtol=0, atol=1.0e-7)
            np.add.at(J, b, v[:, None] * x[c])
            for k in t.river.get(p, []):
                lo, hi = t.ranges[int(t.t.reach.iloc[k])]
                J[k, d.c : d.c + 7] += dr[lo:hi].sum(axis=0)
        if i % 50 == 0 or i == len(m.seq) - 1:
            print(
                "tangent",
                i,
                round(time.perf_counter() - clock, 2),
                solver.error,
                flush=True,
            )
    return J, solver.error


def predict(d, z, end, scale, shifts=None):
    """Follow each member's own end state through the later 52 weeks."""
    m = d.m
    d.apply(z)
    history(m, "later")
    old = end.copy()
    obs = indices(d.t)
    levels = []
    rates = []
    solver = Stepper(m)
    if shifts is None:
        shifts = np.zeros(5)
    rain, hill, demand, lake, river = shifts
    for p in range(1, WEEKS + 1):
        stress(
            m,
            p,
            scale,
            rain=np.exp(rain),
            hill=np.exp(hill),
            demand=np.exp(demand),
            lake=lake,
            river=river,
        )
        h, a = solver.advance(old, p, tol=TOL)
        levels.append((h[obs] + old[obs]) * 0.5)
        rates.append(budget(m, h, a, p))
        old = h
    return (
        np.asarray(levels),
        np.asarray(rates),
        np.array(solver.stats),
        len(solver.retries),
    )


def prepare(draw):
    OUT.mkdir(parents=True, exist_ok=True)
    d = Design(domain(False))
    z, fine = load_fit(draw)
    sim = calibration(d, z)
    print("centre", draw, d.score(z, sim["pred"]), flush=True)
    J, err = tangent(d, sim)
    check = projected_check(d, sim, J)
    np.savez_compressed(
        OUT / f"jac_{draw}.npz",
        z=z,
        J=J,
        weekly=sim["pred"],
        fine=fine,
        linear_error=err,
        trace=sim["trace"],
        closure=sim["flux"][:, -1],
        **check,
    )
    levels = []
    rates = []
    traces = []
    for factor in (1.0, 1.2):
        a, b, c, _ = predict(d, z, sim["end"], factor)
        levels.append(a)
        rates.append(b)
        traces.append(c)
    np.savez_compressed(
        OUT / f"base_{draw}.npz", levels=levels, flux=rates, trace=traces
    )
    print("complete", draw, flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]))
