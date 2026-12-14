"""Fit the full ORC record in a reduced subspace selected by the DW adjoint."""

import argparse

import numpy as np

from full_run import candidate
from history import WORK, Domain, Targets, basis


def scale(targets):
    active = targets.w > 0
    conversion = (targets.w * targets.t.sigma.to_numpy())[active]
    center = float(np.median(conversion))
    np.testing.assert_allclose(conversion, center, rtol=2e-6)
    return center


class Fit:
    def __init__(self):
        self.domain = Domain()
        self.targets = Targets(self.domain)
        t = self.targets
        self.w = t.w
        self.y = t.y
        self.strength = scale(t) ** 2
        self.B = basis(self.domain.model)
        with np.load(WORK / "reverse.npz") as rev:
            self.z = rev["V"]
            self.base = rev["pred"]
        self.D = self.B @ self.z

    def initial(self):
        with np.load(WORK / "tangent.npz") as tang:
            return np.zeros(self.D.shape[1]), self.base, tang["J"]

    def resume(self, label):
        z = np.load(WORK / f"{label}_params.npy")
        with np.load(WORK / f"{label}_tangent.npz") as f:
            y, J = f["pred"], f["J"]
        with np.load(WORK / f"{label}.npz") as trial:
            np.testing.assert_allclose(trial["logk"], self.D @ z, rtol=0, atol=1.0e-12)
            np.testing.assert_allclose(trial["pred"], y, rtol=0, atol=1.0e-8)
        return z, y, J

    def phi(self, pred):
        return float(np.sum((self.w * (pred - self.y)) ** 2))

    def loss(self, z, pred):
        return self.phi(pred) + self.strength * (z @ z)

    def step(self, z, pred, J):
        G = self.w[:, None] * J
        H = G.T @ G + self.strength * np.eye(G.shape[1])
        grad = G.T @ (self.w * (pred - self.y)) + self.strength * z
        step = np.linalg.solve(H, -grad)
        if not np.isfinite(step).all() or grad @ step >= 0:
            raise ArithmeticError("No descent direction")
        return step

    def trial(self, z, pred, J, tag, alpha=1.0, store=False):
        step = self.step(z, pred, J)
        u = z + alpha * step
        predicted = pred + alpha * (J @ step)
        logk = self.D @ u
        print(
            "start",
            tag,
            "alpha",
            alpha,
            "max change",
            abs(logk).max(),
            "norm",
            np.linalg.norm(u),
            "linearized phi",
            self.phi(predicted),
            "total",
            self.loss(u, predicted),
            flush=True,
        )
        np.save(WORK / f"{tag}_params.npy", u)
        result = candidate(self.domain, logk, tag, store=store)
        objective = self.loss(u, result)
        print(
            "finish",
            tag,
            "phi",
            self.phi(result),
            "regularized",
            objective,
            "initial",
            self.loss(z, pred),
            flush=True,
        )
        return u, result


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("tag")
    args.add_argument("--alpha", type=float, default=1.0)
    args.add_argument("--store", action="store_true")
    args.add_argument("--previous", help="accepted trial with recomputed sensitivity")
    config = args.parse_args()
    fit = Fit()
    start = fit.initial() if config.previous is None else fit.resume(config.previous)
    fit.trial(*start, config.tag, config.alpha, config.store)
