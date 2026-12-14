"""Pilot-point bounded Gauss–Newton using projected observations from the cold adjoint."""

import numpy as np
from scipy.optimize import lsq_linear

from blank_run import INIT, START, Targets, metrics, trajectory
from blank_zones import maps
from full_fit import scale
from joint_physics import NAMES, SCALE


class Design:
    def __init__(self, m):
        self.m = m
        self.t = t = Targets(m)
        self.unit = scale(t)
        names, self.k, self.y, self.s, self.region, self.inlet = maps(m)
        self.a = a = self.k.shape[1]
        self.b = b = a + self.y.shape[1]
        self.c = c = b + 3
        self.n = n = c + 11
        self.names = (
            ["hk_" + i for i in names + ["lake", "mor_l0", "mor_l1"]]
            + ["sy_" + i for i in names + ["mor_l0"]]
            + ["ss_rest", "ss_mor_l0", "ss_mor_l1"]
            + NAMES[:7]
            + ["hill_main", "hill_mang", "hill_se", "race"]
        )
        assert len(self.names) == n
        # Original contact masks remain fixed when every starting value is the same.
        edge = (m.j - m.i < m.unconf) & (self.region[m.i] == self.region[m.j])
        self.edge = edge
        M = (self.k[m.i[edge]] - self.k[m.j[edge]]) / 3.0
        sd = np.repeat([2.3, 1.6, 1.5, 1.15, 0.25, 0.12], [a, b - a, 3, 6, 1, 4])
        R = np.diag(1 / sd**2)
        R[:a, :a] += M.T @ M
        self.L = np.linalg.cholesky(R).T * self.unit
        self.lower = np.log(
            np.r_[
                np.full(a, 0.001),
                np.full(b - a, 0.0001 / 0.5999 * 5),
                np.full(3, 0.01),
                np.full(4, 0.1),
                np.full(2, 0.5),
                0.5,
                np.full(4, 0.8),
            ]
        )
        self.lower[a - 3 : a] = np.log([1.0e-4, 1.0e-4, 1.0e-8])
        self.upper = np.log(
            np.r_[
                np.full(a, 100.0),
                np.full(b - a, 5.0),
                np.full(3, 10.0),
                np.full(4, 10.0),
                np.full(2, 50.0),
                1.2,
                np.full(4, 1.2),
            ]
        )
        self.upper[a - 1] = 0.0  # allow the requested initial 10 in the low-K zone
        self.radius = np.minimum(sd * 1.05, 2.3)
        print("controls", n, "homogeneity edges", edge.sum(), flush=True)

    def apply(self, z):
        """Map a control vector to physical values. All changes are relative to the flat start."""
        if z.shape != (self.n,) or not np.isfinite(z).all():
            raise ValueError("Invalid controls")
        m = self.m
        k = self.k @ z[: self.a]
        sy = np.full(m.n, 0.1)
        sy[: m.unconf] = 0.6 / (1.0 + 5.0 * np.exp(-self.y @ z[self.a : self.b]))
        ss = 1.0e-4 * np.exp(self.s @ z[self.b : self.c])
        m.original = sy, ss
        m.pieces = np.exp(z[-4:])
        x = INIT.copy()
        x[:7] += z[self.c : self.c + 7] / SCALE[:7]
        m.set_field(k, x)
        return 10.0 * np.exp(k), sy, ss

    def project(self, g):
        """Sum cell derivatives against zonal interpolation weights."""

        m = self.m
        gr = g["r"]
        np.testing.assert_allclose(g["ss"].sum(0), gr[8], atol=1.0e-8)
        gy = g["sy"] * (1.0 - m.sy[: m.unconf, None] / 0.6)
        np.testing.assert_allclose(gy.sum(0), gr[7], atol=1.0e-8)
        inlet = g["inlet"]
        return np.vstack(
            [self.k.T @ g["k"], self.y.T @ gy, self.s.T @ g["ss"], gr[:7], inlet]
        ).T

    def propose(self, z, pred, q, J, damping=1.0, radius=1.0):
        t = self.t
        r = (pred - t.y) * t.w
        A = np.vstack([J, self.L, damping * self.L])
        rhs = np.r_[-q.T @ r, -self.L @ z, np.zeros_like(z)]
        lo = np.maximum(self.lower - z, -self.radius * radius)
        hi = np.minimum(self.upper - z, self.radius * radius)
        sol = lsq_linear(A, rhs, bounds=(lo, hi), method="bvls", tol=1.0e-10)
        if not sol.success:
            raise ArithmeticError(sol.message)
        dz = sol.x
        v = r + q @ (J @ dz)
        print(
            "predicted",
            v @ v,
            "step",
            np.linalg.norm(dz),
            "regularisation",
            np.linalg.norm(self.L @ (z + dz)) ** 2,
            flush=True,
        )
        return dz

    def score(self, z, pred):
        s = metrics(self.t, pred)
        s["penalty"] = np.linalg.norm(self.L @ z) ** 2
        s["loss"] = s["phi"] + s["penalty"]
        return {k: float(v) for k, v in s.items()}

    def solve(self, z):
        k, _y, _s = self.apply(z)
        print(
            "field",
            np.round(np.quantile(k, [0, 0.1, 0.5, 0.9, 1]), 4),
            np.round(
                np.r_[START[:7] * np.exp(z[self.c : self.c + 7]), np.exp(z[-4:])], 4
            ),
            flush=True,
        )
        sim = trajectory(self.m, self.t)
        print("score", self.score(z, sim["pred"]), flush=True)
        return sim
