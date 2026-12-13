"""Fold-local likelihood, train-only discrepancy estimation and conditional prediction."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .model import OUT, case_data, partition, peak_mib, split

FOLDS = (0, 1, 2)


def marginal(theta, dist, base, r, diagonal=False):
    """Gaussian marginal likelihood in log SD and log range coordinates."""
    nugget = np.exp(2.0 * theta[0])
    a = base.copy()
    a.flat[:: len(a) + 1] += nugget
    if not diagonal:
        d = dist / np.exp(theta[2])
        k = np.exp(2.0 * theta[1] - d)
        a += k
    chol = cho_factor(a, lower=True)
    u = cho_solve(chol, r)
    value = 0.5 * (r @ u) + np.log(np.diag(chol[0])).sum()
    pull = cho_solve(chol, np.eye(len(a))) - np.outer(u, u)
    grad = [nugget * np.trace(pull)]
    if not diagonal:
        grad.extend([np.sum(pull * k), 0.5 * np.sum(pull * k * d)])
    return value, np.array(grad)


def estimate(xy, y, sd, prior):
    """Only training coordinates, targets, SDs and training predictions enter."""
    dist = cdist(xy, xy) * 0.1
    r = y - prior.mean(axis=0)
    base = np.cov(prior, rowvar=False) + np.diag(sd**2)
    bounds = np.log([[0.01, 50.0], [0.01, 50.0], [0.2, 40.0]])
    full = minimize(
        marginal,
        np.log([1.0, 3.0, 3.0]),
        args=(dist, base, r),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    iid = minimize(
        marginal,
        np.log([3.0]),
        args=(dist, base, r, True),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds[:1],
    )
    if not full.success or not iid.success:
        raise ArithmeticError((full.message, iid.message))
    nugget, spatial, length = np.exp(full.x)
    return {
        "nugget": nugget,
        "spatial": spatial,
        "km": length,
        "iid": np.exp(iid.x[0]),
        "nll": full.fun,
        "nll_iid": iid.fun,
        "iterations": int(full.nit),
    }


class Errors:
    def __init__(self, fold, mode="spatial", params=None):
        _, xy, y, w, _ = split(case_data())
        self.train, self.test, self.blocks = partition(xy, fold)
        self.xy = xy[self.train]
        self.sd = 1.0 / w
        self.y = y[self.train]
        if params is None:
            params = json.loads((OUT / f"error{fold}.json").read_text())
        if mode == "spatial":
            self.spatial = params["spatial"]
            self.nugget = params["nugget"]
        elif mode == "iid":
            self.spatial = 0.0
            self.nugget = params["iid"]
        elif mode == "measurement":
            self.spatial = self.nugget = 0.0
        else:
            raise ValueError(mode)
        self.km = params["km"]
        self.cov = np.diag(self.sd[self.train] ** 2 + self.nugget**2)
        if self.spatial:
            self.cov += self.kernel(self.xy, self.xy)
            s, v = np.linalg.eigh(self.cov)
            self.white = (v / s**0.5) @ v.T
        else:
            self.white = np.diag(np.diag(self.cov) ** -0.5)
        self.centre = self.white @ self.y

    def kernel(self, a, b):
        return self.spatial**2 * np.exp(-0.1 * cdist(a, b) / self.km)

    def conditional(self, xy):
        cross = self.kernel(xy, self.xy)
        gain = (cross @ self.white.T) @ self.white
        var = self.spatial**2 + self.nugget**2 - np.sum(gain * cross, axis=1)
        if var.min() < -1.0e-8:
            raise ArithmeticError("Negative conditional discrepancy variance")
        return gain, np.sqrt(np.maximum(var, 0.0))

    def residual(self, pred):
        return self.white @ (pred[self.train] - self.y)

    def seed(self, w):
        seed = np.zeros(len(self.train))
        seed[self.train] = self.white.T @ w
        return seed


def prepare():
    _, xy, y, w, _ = split(case_data())
    table = pd.DataFrame({"row": xy[:, 0], "col": xy[:, 1]})
    prior = np.load(OUT / "prior.npz")["pred"][1:17]
    for fold in FOLDS:
        train, test, block = partition(xy, fold)
        table["tile"] = block
        table[f"fold{fold}"] = np.where(
            train, "train", np.where(test, "test", "buffer")
        )
        start = perf_counter()
        params = estimate(xy[train], y[train], 1.0 / w[train], prior[:, train])
        e = Errors(fold, params=params)
        params.update(
            train=int(train.sum()),
            test=int(test.sum()),
            buffer=int((~(train | test)).sum()),
            tiles=len(np.unique(block[test])),
            largest=int(np.bincount(block[test]).max()),
            wall=perf_counter() - start,
            peak_mib=peak_mib(),
            white_error=float(
                np.max(abs(e.white @ e.cov @ e.white.T - np.eye(train.sum())))
            ),
        )
        print(fold, params, flush=True)
        (OUT / f"error{fold}.json").write_text(json.dumps(params, indent=2) + "\n")
    table.to_csv(OUT / "split.csv", index=False)


if __name__ == "__main__":
    prepare()
