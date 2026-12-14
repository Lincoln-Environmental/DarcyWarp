"""Differentiate each weekly scenario through the nonlinear DW trajectory."""

import sys

import numpy as np

from assess_run import run
from assess_tangent import TAG, WORK
from history import Solves
from joint_adjoint import CACHE
from joint_fit import Fit
from joint_physics import RID, SCALE

FORCING = [
    "recharge",
    "injection",
    "requested_pumping",
    "lake_stage",
    "main_river_stage",
]
SD = np.array([0.15, 0.1, 0.1, 0.10, 0.05])


class Response:
    """Column order is 31 K, 10 regional, irrigation, 128 tails, five forcing shifts."""

    def __init__(self, a):
        self.solver = Solves(a.dom)
        with np.load(WORK / "tangent.npz") as d:
            self.x = np.pad(d["end"], ((0, 0), (0, len(SD))))
        with np.load(WORK / "draws.npz") as d:
            self.D = np.ascontiguousarray(np.column_stack([a.D, d["extra"]]))
        self.H = []
        self.Q = []
        self.V = []

    def advance(self, m, h, old, step, d, irr, ids):
        p = m.seq[step][0]
        f = m.period(p)
        carry = m.storage_old(old, step)
        reg, dr = m.regional(h, old, step, d)
        rhs = carry[:, None] * self.x
        direct = m.k_matrix(d) @ self.D
        rhs[:, :31] += direct[:, :31]
        rhs[:, 42:170] += direct[:, 31:]
        rhs[:, 31:41] += reg
        extra = reg[: m.unconf, 6] * irr
        rhs[: m.unconf, 41] += extra
        rhs[:, -5] += f.recharge * SD[0]
        rhs[:, -4] += f.injection * SD[1]
        w = f.wells
        sat = np.clip((h[f.ids] - w[:, 3]) / (w[:, 2] - w[:, 3]), 0, 1)
        request = w[:, 1] * sat**2 * (3 - 2 * sat)
        rhs[:, -3] -= f.abstraction * SD[2]
        np.add.at(rhs[:, -3], f.ids, -SD[2] * request)
        rhs[:, -2] += f.ghb * SD[3]
        # Only the two high-flow chains are perturbed in the stage experiment.
        raw = f.conduct * (f.stage - np.maximum(f.bed, h[f.nodes]))
        np.testing.assert_allclose(d.q[:373], raw[:373], atol=1e-8)
        np.add.at(rhs[:, -1], f.nodes[:373], SD[4] * f.conduct[:373])
        x = self.solver.solve(d, rhs)
        self.H.append(x[ids])
        self.V.append((self.x[ids] + x[ids]) * 0.5)
        q = d.dq[:, None] * x[f.nodes]
        q[:, 31:41] += dr
        q[:373, -1] += f.conduct[:373] * SD[4]
        for j, k, v in d.cross:
            q[j] += v * x[f.nodes[k]]
        y = np.zeros((12, x.shape[1]))
        y[0, 37] = SCALE[6] * f.recharge.sum()
        y[0, 41] = extra.sum()
        y[0, -5] = SD[0] * f.recharge.sum()
        y[1, 40] = SCALE[9] * f.injection.sum()
        y[1, -4] = SD[1] * f.injection.sum()
        y[2] = (w[:, 1] * 6 * sat * (1 - sat) / (w[:, 2] - w[:, 3])) @ x[f.ids]
        y[2, -3] += SD[2] * (f.abstraction.sum() + request.sum())
        lake = f.ghb > 0
        y[3] = -f.ghb[lake] @ x[lake]
        y[3, -2] += f.ghb.sum() * SD[3]
        y[4] = m.dst.numpy() @ x - carry @ self.x
        y[4, 38:40] -= reg[:, 7:9].sum(axis=0)
        for j in range(6):
            y[5 + j] = q[RID == j].sum(axis=0)
        y[11] = y[0] + y[1] - y[2] + y[3] - y[4] + y[5:11].sum(axis=0)
        self.Q.append(y)
        self.x = x

    def export(self):
        return {
            "dhead": np.array(self.H),
            "dmean": np.array(self.V),
            "dflux": np.array(self.Q),
            "solve_error": self.solver.error,
        }


def simulate(kind, scale):
    a = Fit()
    z = a.start(TAG)[0]
    start = np.load(CACHE / f"{TAG}.npz")["end"]
    delta = Response(a)
    q = (
        run(a, z, start, kind, scale / 100.0, differentiator=delta, stop=scale == 0)
        if scale
        else run(a, z, start, kind, 1.0, differentiator=delta, stop=True)
    )
    print(
        "errors",
        q["solve_error"],
        abs(q["flux"][:, -1]).max(),
        abs(q["dflux"][:, -1]).max(),
        flush=True,
    )
    if not all(np.isfinite(x).all() for x in q.values()):
        raise ArithmeticError("not finite")
    np.savez_compressed(WORK / f"{kind}_{scale}_response.npz", **q)


if __name__ == "__main__":
    for scale in sys.argv[2:]:
        simulate(sys.argv[1], int(scale))
