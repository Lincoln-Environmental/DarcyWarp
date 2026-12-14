"""Stress-test the local inversion without scoring later observations during fitting."""

import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear

from assess_tangent import TAG, WORK, masks, season
from joint_adjoint import CACHE
from joint_forecast import weekly
from joint_hybrid import Hybrid
from joint_physics import BASE, NAMES, SCALE, Joint
from joint_run import forward

CASES = [
    "continuation",
    "from_published",
    "perturbed",
    "low_floor",
    "zoned",
    "correlated",
    "tight",
    "window",
    "censored",
]


class Zoned(Joint):
    contrast = 0.0

    def period(self, p):
        fresh = p not in self.now
        f = super().period(p)
        if fresh and self.contrast:
            f.recharge[: self.unconf] *= np.exp(
                0.25 * self.contrast * self.maps[season(p)]
            )
            f.rhs = f.recharge + f.injection - f.abstraction
        return f


def initial_published():
    with np.load(CACHE / "space.npz") as q:
        V = q["V"]
        u = np.linalg.lstsq(V, -q["mean"], rcond=None)[0]
        np.testing.assert_allclose(q["mean"] + V @ u, 0, atol=1e-8)
    return np.r_[u, np.zeros(10)]


def structure(m, case):
    extra = np.zeros(m.n)
    with np.load("moraine.npz") as v:
        mask = v["mask"]
    k, i, j = np.argwhere(m.active).T
    region = mask[i, j] & (k == 1)
    assert region.sum() == 347
    if case == "tight":
        extra[region] = np.log(0.1)
    if case == "window":
        # Hypothetical 300 m wide more permeable band in the middle layer.
        chosen = region & (abs(j - 89) <= 1)
        if not chosen.any():
            raise ValueError("empty window")
        extra[chosen] = np.log(100.0)
    return extra


def correlation(t):
    groups = []
    regular = t.t[t.t.group.isin(["h_hf", "h_hf_riv"])]
    for _, a in regular.groupby("site"):
        dt = abs(np.subtract.outer(a.nper.to_numpy(), a.nper.to_numpy()))
        groups.append((a.index.to_numpy(), np.linalg.cholesky(0.7**dt)))
    for _, a in t.t[t.t.group == "h_piezo"].groupby("site"):
        cov = 0.1 * np.eye(len(a)) + 0.9 * np.ones((len(a), len(a)))
        groups.append((a.index.to_numpy(), np.linalg.cholesky(cov)))
    return groups


def whiten(groups, v):
    x = v.copy()
    for idx, L in groups:
        x[idx] = solve_triangular(L, x[idx], lower=True)
    return x


class Experiment:
    def __init__(self, case):
        self.case = case
        h = Hybrid(TAG)
        self.old = h
        a = self.fit = h.fit
        m = a.dom = Zoned()
        m.maps = masks(m)
        self.shift = structure(m, case)
        self.z, self.y, self.J = a.start(TAG)
        self.bounds = [x.copy() for x in a.bounds]
        self.corr = correlation(a.t) if case == "correlated" else []
        if case in ("zoned", "low_floor", "correlated"):
            self.bounds[0][37] = np.log(0.25 / 0.5) / 0.25
        if case in ("zoned", "correlated"):
            with np.load(WORK / "tangent.npz") as q:
                self.J = q["A"][:, :42]
            self.J[:, 37] -= self.J[:, 41]
            self.z = np.r_[self.z, self.z[37]]
            self.bounds = [np.r_[x, x[37]] for x in self.bounds]
        if case == "from_published":
            self.z = initial_published()
        if case == "perturbed":
            self.z = np.clip(
                self.z + np.random.default_rng(417).normal(0, 0.65, self.z.shape),
                *self.bounds,
            )
        if case == "censored":
            dry = self.y[: len(a.t.h)] == a.t.dry
            self.y = self.censor(self.y, dry)
        self.G = whiten(self.corr, a.w[:, None] * self.J)
        self.M = np.vstack([self.G, np.eye(len(self.z))])

    def censor(self, pred, dry):
        a = self.fit.t
        y = pred.copy()
        idx = np.flatnonzero(dry)
        y[idx] = np.minimum(a.bot[idx], a.y[idx])
        return y

    def propose(self, z, y):
        a = self.fit
        b = self.G @ z + whiten(self.corr, a.w * (a.t.y - y))
        r = lsq_linear(
            self.M,
            np.r_[b, np.zeros(len(z))],
            bounds=self.bounds,
            method="bvls",
            tol=1e-11,
        )
        if not r.success:
            raise ArithmeticError(r.message)
        return r.x

    def evaluate(self, z, step, fine=False, reuse=False):
        a = self.fit
        m = a.dom
        m.contrast = z[41] - z[37] if len(z) > 41 else 0
        m.set_field(*a.field(z[:41], self.shift))
        raw = None
        if reuse:
            pred = self.old.y
        else:
            if fine:
                from full_operator import sequence

                m.seq = sequence(m.model)
            else:
                weekly(m)
            raw = forward(m, tol=1e-8)
            pred = raw["pred"] if fine else self.old.anchored(raw["pred"])
        dry = pred[: len(a.t.h)] == a.t.dry
        alt = self.censor(pred, dry)
        y = alt if self.case == "censored" else pred
        norm = whiten(self.corr, a.w * (y - a.t.y))
        total = (norm @ norm + z @ z) * a.unit**2
        reg = a.t.t.group.isin(["h_hf", "h_hf_riv"]).to_numpy()
        row = {
            "case": self.case,
            "step": step,
            "resolution": "fine" if fine else "weekly_adjusted",
            "loss": total,
            "published_phi": a.score(z, pred)[0],
            "censored_phi": a.score(z, alt)[0],
            "regular_rmse": np.mean((pred[reg] - a.t.y[reg]) ** 2) ** 0.5,
            "river_phi": np.sum((a.t.w[-6:] * (pred[-6:] - a.t.y[-6:])) ** 2),
            "dry": dry.sum(),
            "penalty": (z @ z) * a.unit**2,
            "changed_moraine_cells": np.count_nonzero(self.shift),
        }
        row.update(zip(NAMES, BASE * np.exp(z[31:41] * SCALE)))
        row["irrigated"] = (
            0.5 * np.exp(z[41] * 0.25) if len(z) > 41 else row["recharge"]
        )
        print(
            self.case,
            step,
            fine,
            total,
            row["published_phi"],
            row["recharge"],
            row["irrigated"],
            flush=True,
        )
        return row, y, raw


def trial(case, steps=2):
    exp = Experiment(case)
    z = exp.z.copy()
    base = case not in ["tight", "window", "from_published", "perturbed"]
    row, y, raw = exp.evaluate(z, 0, base, base)
    row["accepted"] = True
    rows = [row]
    cost = row["loss"]
    for k in range(1, steps + 1):
        new = exp.propose(z, y)
        if np.linalg.norm(new - z) < 0.01:
            break
        for alpha in [1.0, 0.5]:
            alt = z + alpha * (new - z)
            row, value, test = exp.evaluate(alt, k)
            row["alpha"] = alpha
            row["accepted"] = row["loss"] < cost
            rows.append(row)
            if row["accepted"]:
                z, y, raw, cost = alt, value, test, row["loss"]
                break
        else:
            break
    fn = WORK / f"fit_{case}"
    pd.DataFrame(rows).to_csv(str(fn) + ".csv", index=False)
    end = raw["end"] if raw else np.load(CACHE / f"{TAG}.npz")["end"]
    np.savez(str(fn) + ".npz", z=z, y=y, end=end, shift=exp.shift)


def verify(case):
    exp = Experiment(case)
    with np.load(WORK / f"fit_{case}.npz") as q:
        z = q["z"]
    row, y, raw = exp.evaluate(z, -1, True)
    pd.DataFrame([row]).to_csv(WORK / f"verify_{case}.csv", index=False)
    np.savez(WORK / f"verify_{case}.npz", z=z, y=y, end=raw["end"], flux=raw["flux"])


if __name__ == "__main__":
    for case in sys.argv[1:]:
        if case.startswith("fine_"):
            verify(case[5:])
        else:
            trial(case)
