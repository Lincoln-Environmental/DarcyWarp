"""Latent Gaussian pilot fields and their full packed NPF pullback."""

import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..canterbury_hybrid.fields import Pilots, knots, local_map, split
from ..canterbury_hybrid.hydraulics import Budget, Native, case_data, peak_mib, study

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("DW_BAYES_OUT", ROOT / "results")).resolve()
CACHE = OUT.parent / "outputs" / OUT.name
STAGES = ("linked", "fixed", "regional", "spatial", "joint")
COUNTS = ("forward", "adjoint", "tangent")


def partition(xy, fold, buffer=5):
    """Balance 2 km tiles within 10 km sectors. The inputs are cell indices."""
    b, idx, sizes = np.unique(xy // 20, axis=0, return_inverse=True, return_counts=True)
    _, sector = np.unique(b // 5, axis=0, return_inverse=True)
    global_n = np.zeros(5)
    sector_n = np.zeros((sector.max() + 1, 5))
    assignment = np.empty(len(b), int)
    for k in np.argsort(-sizes, kind="stable"):
        group = np.argmin(sector_n[sector[k]] + 0.07 * global_n)
        assignment[k] = group
        sector_n[sector[k], group] += sizes[k]
        global_n[group] += sizes[k]
    test = assignment[idx] == fold
    dist = cKDTree(xy[test]).query(xy)[0]
    train = (~test) & (dist > buffer)
    return train, test, idx


def gaussian_root(positions, length):
    """Symmetric root retains geographic meaning for localised white controls."""
    cov = np.exp(-cdist(positions, positions) / length)
    val, vec = np.linalg.eigh(cov)
    if val.min() <= 0:
        raise ArithmeticError("Non-positive prior covariance")
    return (vec * np.sqrt(val)) @ vec.T


class Field:
    def __init__(self, matrix, positions, mean_sd, spatial_sd, length, limit):
        self.matrix = matrix
        self.positions = positions
        self.mean_sd = mean_sd
        self.limit = limit
        if spatial_sd:
            root = gaussian_root(positions, length)
            self.root = spatial_sd * (root - root.mean(axis=0))
            self.n = len(positions) + 1
        else:
            self.n = 1

    def linear(self, z):
        a = self.mean_sd * z[0]
        if self.n > 1:
            return a + self.root @ z[1:]
        return np.full(len(self.positions), a)

    def apply(self, z, base):
        log = self.linear(z)
        bound = np.tanh(log / self.limit)
        self.factor = 1.0 - bound**2
        self.logs = self.limit * bound
        self.value = base * 10.0 ** (self.matrix @ self.logs)
        return self.value

    def jvp(self, v):
        return (
            np.log(10.0) * self.value * (self.matrix @ (self.factor * self.linear(v)))
        )

    def vjp(self, g):
        grad = self.factor * (self.matrix.T @ (np.log(10.0) * self.value * g))
        out = np.empty(self.n)
        out[0] = self.mean_sd * grad.sum()
        if self.n > 1:
            out[1:] = self.root.T @ grad
        return out


class Joint:
    def __init__(self, case, stage="joint"):
        if stage not in STAGES:
            raise ValueError(stage)
        self.stage = stage
        self.pilots = p = Pilots(case, "fine")
        self.fields = {"t": Field(p.matrix, p.positions, 0.25, 0.30, 50.0, 1.0)}
        if stage in ("regional", "spatial", "joint"):
            grid = (10, 15)
            mask = study._compute_pilot_active_mask(
                active=case.active, nx_p=15, ny_p=10
            )
            positions = knots(case.active.shape, grid)[mask.ravel()]
            matrix = local_map(np.argwhere(case.active), grid, case.active.shape, mask)
            self.fields["r"] = Field(
                matrix,
                positions,
                0.10,
                0.08 if stage != "regional" else 0.0,
                120.0,
                np.log10(2.5),
            )
            if stage == "joint":
                self.fields["c"] = Field(matrix, positions, 0.45, 0.35, 70.0, 1.5)
        self.parts = {}
        self.n = 0
        for key, f in self.fields.items():
            self.parts[key] = slice(self.n, self.n + f.n)
            self.n += f.n
        a = case.active.astype(bool)
        free = case.bc_mask[a] == 0
        self.q0 = np.where(
            free, case.recharge_base[a].astype(float) * (0.5 * case.dx**2), 0.0
        )
        self.c0 = np.where(
            free, case.gh_width[a].astype(float) * (2.0 * case.dx / 300.0) * 1000.0, 0.0
        )
        self.river = self.c0 > 0

    def apply(self, z):
        if z.shape != (self.n,) or not np.isfinite(z).all():
            raise ValueError("Expected a finite latent vector")
        self.t = self.fields["t"].apply(z[self.parts["t"]], 1000.0)
        self.q = self.q0
        self.c = self.c0
        if "r" in self.fields:
            self.q = self.fields["r"].apply(z[self.parts["r"]], self.q0)
        if "c" in self.fields:
            self.c = self.fields["c"].apply(z[self.parts["c"]], self.c0)
        if self.stage == "linked":
            self.c = self.c0 * self.t / 1000.0
        return self.t, self.q, self.c

    def jvp(self, v):
        dt = self.fields["t"].jvp(v[self.parts["t"]])
        dq = np.zeros_like(dt)
        dc = np.zeros_like(dt)
        if "r" in self.fields:
            dq = self.fields["r"].jvp(v[self.parts["r"]])
        if "c" in self.fields:
            dc = self.fields["c"].jvp(v[self.parts["c"]])
        if self.stage == "linked":
            dc = dt * self.c0 / 1000.0
        return dt, dq, dc

    def vjp(self, gt, gq, gc):
        if self.stage == "linked":
            gt = gt + self.c0 * gc / 1000.0
        gradients = {"t": gt, "r": gq, "c": gc}
        return np.concatenate([f.vjp(gradients[k]) for k, f in self.fields.items()])

    def stats(self):
        p = self.pilots
        logs = self.fields["t"].logs
        t = np.percentile(self.t, [5, 50, 95])
        return {
            "t05": t[0],
            "t50": t[1],
            "t95": t[2],
            "t_geo": 10.0 ** np.mean(np.log10(self.t)),
            "recharge": self.q.sum(),
            "c_ratio": self.c.sum() / self.c0.sum(),
            "rough": np.sqrt(np.mean((logs[p.i] - logs[p.j]) ** 2)),
            "t_near": np.mean((self.t < 110.0) | (self.t > 9000.0)),
            "r_near": np.mean(
                abs(np.log10(self.q[self.q0 > 0] / self.q0[self.q0 > 0]))
                > 0.95 * np.log10(2.5)
            ),
            "c_near": np.mean(
                abs(np.log10(self.c[self.river] / self.c0[self.river])) > 1.425
            ),
        }


class Model:
    def __init__(self, stage="joint"):
        begin = perf_counter()
        case = case_data()
        self.cells, self.xy, _, self.weights, _ = split(case)
        del case.obs_df
        self.map = Joint(case, stage)
        self.flow = Native(case)
        self.budget = Budget(self.flow)
        self.build_s = perf_counter() - begin

    def grid(self, value):
        grid = np.zeros(self.flow.shape)
        grid[0, self.flow.active] = value
        return grid

    def predict(self, z):
        t, q, c = self.map.apply(z)
        h = self.flow.forward(t, source=self.grid(q), conductance=self.grid(c))
        self.stats = self.budget.check(t, h, source=q, conductance=c)
        self.stats.update(self.map.stats())
        self.head = h
        self.pred = h[self.cells]
        return self.pred

    def vjp(self, w):
        seed = np.bincount(self.cells, w, minlength=len(self.map.q0))
        return self.pullback(seed)

    def pullback(self, seed, direct_c=0.0):
        flow = self.flow
        rhs = self.grid(seed)
        start = perf_counter()
        g = flow.op.vjp(rhs, fields=("conductivity", "source", "ghb_conductance"))
        flow.seconds += perf_counter() - start
        flow.counts["adjoint"] += 1
        a = flow.active
        return self.map.vjp(
            g["conductivity"][0, a].sum(axis=-1) / 300.0,
            g["source"][0, a],
            g["ghb_conductance"][0, a] + direct_c,
        )

    def jvp(self, v):
        dt, dq, dc = self.map.jvp(v)
        d = {
            "conductivity": np.repeat(self.grid(dt / 300.0)[..., None], 3, axis=-1),
            "source": self.grid(dq),
            "ghb_conductance": self.grid(dc),
        }
        start = perf_counter()
        h = self.flow.op.jvp(d)
        self.flow.seconds += perf_counter() - start
        self.flow.counts["tangent"] += 1
        return h[0, self.flow.active][self.cells]

    def close(self):
        self.flow.close()


class Clock:
    def __init__(self, m):
        self.flow = m.flow
        self.start = perf_counter()
        self.numerical = m.flow.seconds
        self.initial = m.flow.counts.copy()

    def read(self):
        return dict(
            wall=perf_counter() - self.start,
            numerical=self.flow.seconds - self.numerical,
            peak_mib=peak_mib(),
            **{k: self.flow.counts[k] - self.initial[k] for k in COUNTS},
        )
