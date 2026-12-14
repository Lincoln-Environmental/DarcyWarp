"""Bounded joint Gauss–Newton using the five-year data ledger at each trial."""

import argparse

import numpy as np
from scipy.optimize import lsq_linear

from full_fit import scale
from joint_adjoint import CACHE
from joint_physics import BASE, HIGH, LOW, SCALE, Joint, Targets, tangent
from joint_run import forward


class Fit:
    def __init__(self):
        self.dom = Joint()
        self.t = Targets(self.dom)
        self.unit = scale(self.t)
        self.w = self.t.w / self.unit
        space = np.load(CACHE / "space.npz")
        self.D = space["D"]
        self.offset = space["offset"]
        self.n = self.D.shape[1]
        self.z0 = np.r_[space["initial"], np.zeros(len(SCALE))]
        self.bounds = (
            np.r_[np.full(self.n, -np.inf), LOW],
            np.r_[np.full(self.n, np.inf), HIGH],
        )

    def start(self, previous=None):
        if previous is not None:
            a = np.load(CACHE / f"{previous}.npz")
            b = np.load(CACHE / f"{previous}_J.npz")
            np.testing.assert_allclose(a["pred"], b["pred"], rtol=0, atol=1e-7)
            return a["z"], a["pred"], b["J"]
        k = np.load(CACHE / "kpass.npz")
        r = np.load(CACHE / "regional.npz")
        np.testing.assert_allclose(k["pred"], r["pred"], atol=1e-8, rtol=0)
        return self.z0, k["pred"], np.column_stack([k["J"], r["J"]])

    def solve(self, z, pred, J, prior=0.0, noise=0.0):
        G = self.w[:, None] * J
        b = self.w * (self.t.y - pred) + G @ z + noise
        M = np.vstack([G, np.eye(len(z))])
        y = np.r_[b, np.broadcast_to(prior, z.shape)]
        ans = lsq_linear(M, y, bounds=self.bounds, method="bvls", tol=1e-12)
        if not ans.success or ans.optimality > 1e-5:
            raise ArithmeticError(ans.message)
        return ans.x

    def field(self, z, extra=0.0):
        return self.offset + self.D @ z[: self.n] + extra, z[self.n :]

    def score(self, z, pred):
        v = self.t.w * (pred - self.t.y)
        return np.array([v @ v, self.unit**2 * (z @ z), v @ v + self.unit**2 * (z @ z)])

    def trial(self, tag, previous=None, alpha=1.0):
        z, y, J = self.start(previous)
        target = self.solve(z, y, J)
        nextz = z + alpha * (target - z)
        k, x = self.field(nextz)
        print(
            "current",
            self.score(z, y),
            "projected",
            self.score(nextz, y + J @ (nextz - z)),
            flush=True,
        )
        print(
            "field",
            np.quantile(k, [0, 0.5, 1]),
            "regional",
            BASE * np.exp(SCALE * x),
            flush=True,
        )
        np.save(CACHE / f"{tag}_z.npy", nextz)
        self.dom.set_field(k, x)
        result = forward(self.dom, tag)
        print("final", self.score(nextz, result["pred"]), flush=True)
        np.savez(CACHE / f"{tag}.npz", z=nextz, **result)

    def refresh(self, tag):
        z = np.load(CACHE / f"{tag}_z.npy")
        self.dom.set_field(*self.field(z))
        states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
        f = tangent(self.dom, self.t, states, self.D)
        np.savez(CACHE / f"{tag}_J.npz", **f)
        du = self.solve(z, f["pred"], f["J"]) - z
        print(
            "proposed",
            self.score(z + du, f["pred"] + f["J"] @ du),
            "now",
            self.score(z, f["pred"]),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("--previous")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    fit = Fit()
    if a.refresh:
        fit.refresh(a.tag)
    else:
        fit.trial(a.tag, a.previous, a.alpha)
