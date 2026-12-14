"""Hāwea joint parameters and time-dependent sensitivities for the packed DW solver."""

import time
from types import SimpleNamespace

import numpy as np

from full_operator import Domain, bind, saturation
from history import Solves, Targets, progress
from joint_adjoint import CACHE, seed

GROUPS = ["riv_h1", "riv_h2", "riv_h3", "riv_c1", "riv_gview", "riv_john"]
NAMES = GROUPS + ["recharge", "yield_odds", "specific_storage", "net_injection"]
RID = np.repeat(np.arange(6), [44, 31, 79, 219, 31, 15])
SCALE = np.array([0.5] * 6 + [0.25, 0.35, 0.35, 0.12])
BASE = np.array(
    [
        798.5399169922,
        1259.908691406,
        3804.088867188,
        1087.937744141,
        50.0,
        50.0,
        0.5,
        1.0,
        1.0,
        1.2,
    ]
)
LOW = np.log(np.array([100] * 4 + [50, 50, 0.5, 0.3, 0.3, 0.8]) / BASE) / SCALE
HIGH = np.log(np.array([10000] * 4 + [5000, 5000, 1.2, 3.0, 3.0, 1.2]) / BASE) / SCALE


class Joint(Domain):
    def __init__(self):
        super().__init__()
        self.original = self.sy.copy(), self.ss.copy()
        self.set_field(np.zeros(self.n), np.zeros(len(SCALE)))

    def set_field(self, k, x, pumping=1.0):
        self.change(k)
        self.x = x.copy()
        self.mult = np.exp(x * SCALE)
        self.pumping = pumping
        sy, ss = self.original
        self.sy = sy * self.mult[7] / (1 + (self.mult[7] - 1) * sy / 0.6)
        self.ss = ss * self.mult[8]
        self.sto = [bind(self.ss), bind(self.sy), self.free]
        self.now = {}

    def period(self, p):
        if p not in self.now:
            base = super().period(p)
            f = SimpleNamespace(**vars(base))
            m = self.mult
            f.conduct = base.conduct * m[RID]
            f.recharge = base.recharge * m[6]
            f.injection = base.injection * m[9]
            f.abstraction = base.abstraction * self.pumping
            f.rhs = f.recharge + f.injection - f.abstraction
            f.wells = base.wells.copy()
            f.wells[:, 1] *= self.pumping
            self.now[p] = f
        return self.now[p]

    def regional(self, h, old, step, d):
        p, _, factor = self.seq[step]
        f = self.period(p)
        out = np.zeros((self.n, len(NAMES)))
        # Direct conductance derivatives propagate along any supply-limited chain.
        direct = np.zeros((419, len(NAMES)))
        direct[np.arange(419), RID] = d.q
        raw = f.conduct * (f.stage - np.maximum(f.bed, h[f.nodes]))
        if np.any(raw > d.q):
            for a, b in zip(f.chains[:-1], f.chains[1:]):
                start = a
                for j in np.flatnonzero(raw[a:b] > d.q[a:b]) + a:
                    direct[j] = -direct[start:j].sum(axis=0)
                    start = j + 1
        direct *= SCALE
        np.add.at(out, f.nodes, direct)
        out[:, 6] = f.recharge * SCALE[6]
        out[:, 9] = f.injection * SCALE[9]
        if factor:
            u = slice(self.unconf)
            dz = self.dz[u]
            bot = self.bot[u]
            ds = saturation(h[u], bot, dz)[0] - saturation(old[u], bot, dz)[0]
            drain = factor * self.sy[u] * dz * ds
            out[u, 7] = -SCALE[7] * drain * (1 - self.sy[u] / 0.6)
            out[:, 8] = -self.stor.numpy() * SCALE[8]
            out[u, 8] += drain * SCALE[8]
        return out, direct


def tangent(dom, t, states, D=None, extra=True):
    """D contains K patterns. Append the regional controls in their natural order."""
    linear = Solves(dom)
    nk = 0 if D is None else D.shape[1]
    x = np.zeros((dom.n, nk + len(SCALE) * int(extra)))
    J = np.zeros((t.number, x.shape[1]))
    pred = np.full(t.number, np.nan)
    clock = time.perf_counter()
    maxerr = 0.0
    for step, (p, s, _) in enumerate(dom.seq):
        old = states[max(0, step - 1)]
        h = states[step]
        d = dom.evaluate(h, old, step)
        maxerr = max(maxerr, np.max(abs(d.rhs / d.diag)))
        rhs = dom.storage_old(old, step)[:, None] * x
        if nk:
            rhs[:, :nk] += dom.k_matrix(d) @ D
        if extra:
            reg, dr = dom.regional(h, old, step, d)
            rhs[:, nk:] += reg
        x = linear.solve(d, rhs)
        if s == 4:
            ix, y, i, j, v = t.operator(p, h, (d.q, d.dq, d.cross))
            pred[ix] = y
            np.add.at(J, i, v[:, None] * x[j])
            if extra and p in t.river:
                for k in t.river[p]:
                    a, b = t.ranges[int(t.t.reach.iloc[k])]
                    J[k, nk:] += dr[a:b].sum(axis=0)
        progress(step, clock, linear)
    if not np.isfinite(pred).all() or maxerr > 1e-7:
        raise ArithmeticError(("trajectory", maxerr))
    return {"J": J, "pred": pred, "err": linear.error, "state_error": maxerr}


if __name__ == "__main__":
    import sys

    d = Joint()
    d.set_field(seed(d), np.zeros(len(SCALE)))
    t = Targets(d)
    states = np.load(sys.argv[1], mmap_mode="r")
    result = tangent(d, t, states)
    print("gradient", result["J"].T @ (t.w**2 * (result["pred"] - t.y)))
    np.savez(CACHE / "regional.npz", **result)
