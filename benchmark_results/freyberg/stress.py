"""Synthetic stress cases and independent MODFLOW 6 forecasts for Freyberg."""

import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from freyberg.adjoint import REGIONAL, Inverse
from freyberg.budget import run
from freyberg.design import HDS, MONTHS, SIGMA, Design, heads


def network(d, p, seed, clustered):
    rng = np.random.default_rng(seed)
    cells = np.argwhere(d.active)
    n = round(p * d.n / 100)
    if not clustered:
        return np.sort(rng.permutation(d.n)[:n])
    anchors = [[4, 4], [4, 16], [16, 3], [17, 16], [28, 6], [33, 15], [36, 6]]
    distances = cdist(cells[:, 1:], anchors).min(axis=1)
    weight = (
        np.exp(-0.5 * (distances / 2.0) ** 2) * np.array([1, 0.22, 0.08])[cells[:, 0]]
    )
    return np.sort(rng.choice(d.n, n, replace=False, p=weight / weight.sum()))


def prior(ix):
    d = Design("model", 100)
    d.order = np.r_[ix, np.setdiff1d(d.order, ix)]
    d.prior = np.column_stack(
        (d.prior, np.random.default_rng(8123).normal(size=(100, 4)))
    )
    return d


class Native:
    """Keep the original parameter and recharge files immutable across all runs."""

    def __init__(self, folder):
        self.d = d = Design("model")
        self.center = d.center.copy()
        self.rates = [
            np.loadtxt(Path("model") / f"freyberg6.rch_recharge_{t + 1}.txt")
            for t in range(25)
        ]
        d.folder = Path(folder)
        shutil.copytree("model", d.folder, dirs_exist_ok=True)

    def solve(self, z):
        d = self.d
        offsets = REGIONAL * z[-4:] if z.size == d.n * 3 + 4 else np.zeros(4)
        d.center = self.center + offsets[:3, None]
        for i, r in enumerate(self.rates):
            np.savetxt(
                d.folder / f"freyberg6.rch_recharge_{i + 1}.txt",
                r * np.exp(offsets[-1]),
                fmt="%.14g",
            )
        sim = d.forward(z[: 3 * d.n])
        if not np.isfinite(sim).all() or abs(sim).max() >= 1e10:
            raise ArithmeticError("Invalid native forecast")
        return sim, d.properties(z[: 3 * d.n])


def create(p, seed, *, clustered=False, recharge=1.0, blunders=False):
    d = Design("model")
    if seed == 0:
        ix = d.select(p)
        reference = heads(Path("model") / HDS)[:, d.active]
        fields = d.truth
        y = reference[MONTHS][:, ix]
    else:
        ix = network(d, p, seed, clustered)
        rng = np.random.default_rng(seed + 1000)
        # Independent spatial departures from the original MF6 fields.
        true_z = np.r_[
            0.65 * rng.normal(size=3 * d.n),
            np.log([1 / 0.75, 1 / 1.4, 1 / 1.5, recharge]) / REGIONAL,
        ]
        reference, fields = Native("truth").solve(true_z)
        y = reference[MONTHS][:, ix] + SIGMA * rng.normal(size=(len(MONTHS), ix.size))
        if blunders:
            bad = rng.choice(y.size, round(0.05 * y.size), replace=False)
            y.flat[bad] += SIGMA * 10 * rng.choice([-1, 1], size=len(bad))
    print(
        "network",
        seed,
        p,
        np.bincount(np.argwhere(d.active)[ix, 0], minlength=3),
        flush=True,
    )
    np.savez("data.npz", ix=ix, y=y, p=p, seed=seed)
    np.savez("truth.npz", reference=reference, fields=fields, recharge=recharge)


def data():
    with np.load("data.npz") as a:
        return int(a["p"]), a["ix"], a["y"]


class RegionalDriver:
    credit = 0.0

    def __init__(self):
        self.inv = Inverse(regional=True, fast=True)

    def __call__(self, z, runs):
        return self.inv.solve(z)


def ies():
    p, ix, y = data()
    run(
        p,
        localized=True,
        members=100,
        limit=4,
        cap=870,
        driver=RegionalDriver(),
        design=prior(ix),
        observations=y,
    )


if __name__ == "__main__":
    if sys.argv[1] == "ies":
        ies()
    else:
        p, seed = map(int, sys.argv[1:3])
        create(
            p,
            seed,
            clustered=p == 3 and seed > 0,
            recharge=1 if seed == 0 else (1.20 if p == 2 else 0.80),
            blunders=p == 3 and seed > 0,
        )
