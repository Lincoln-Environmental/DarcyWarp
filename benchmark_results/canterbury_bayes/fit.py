"""MAP, paired RML, nonlinear Laplace draws and native Gauss-Newton products."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import observation_loss

from ..freyberg.sketch import contract, sketch
from .errors import Errors
from .model import CACHE, OUT, Clock, Model


def innovations(fold, n, size):
    return np.random.default_rng(4100 + fold).standard_normal((n, size))


class Problem:
    def __init__(self, m, err, cutoff=None):
        self.m = m
        self.e = err
        self.cutoff = cutoff
        self.prior = np.zeros(m.map.n)
        self.noise = np.zeros(len(err.y))

    def cost(self, z, grad=True):
        h = self.m.predict(z)
        raw = self.e.residual(h)
        value, score = observation_loss(raw - self.noise, cutoff=self.cutoff)
        d = z - self.prior
        penalty = 0.5 * (d @ d)
        self.row = {
            "data": value,
            "penalty": penalty,
            "loss": value + penalty,
            "wrms": np.sqrt(np.mean(raw**2)),
            "train_rmse": np.sqrt(np.mean((h[self.e.train] - self.e.y) ** 2)),
        }
        if not grad:
            return value + penalty
        self.m.flow.bind()
        return value + penalty, self.m.vjp(self.e.seed(score)) + d

    def jvp(self, v):
        return self.e.white @ self.m.jvp(v)[self.e.train]

    def vjp(self, w):
        return self.m.vjp(self.e.seed(w))


class Enough(Exception):
    pass


def optimise(problem, limit, centre=None, spectrum=None):
    model = problem.m
    rows, params, preds = [], [], []
    clock = Clock(model)

    def objective(u):
        if len(rows) >= limit:
            raise Enough
        z = u if spectrum is None else centre + contract(u, *spectrum)
        value, g = problem.cost(z)
        if spectrum is not None:
            g = contract(g, *spectrum)
        if not np.isfinite(value) or not np.isfinite(g).all():
            raise ArithmeticError("Non-finite posterior evaluation")
        params.append(z.copy())
        preds.append(model.pred.copy())
        rows.append(
            dict(
                **problem.row,
                **model.stats,
                grad_norm=np.linalg.norm(g),
                **clock.read(),
            )
        )
        if len(rows) % 10 == 0:
            print(
                "step",
                len(rows),
                round(value, 4),
                round(rows[-1]["wall"], 2),
                flush=True,
            )
        return value, g

    try:
        result = minimize(
            objective,
            problem.prior.copy(),
            method="L-BFGS-B",
            jac=True,
            options={"maxcor": 10, "ftol": 1.0e-10, "gtol": 1.0e-6},
        )
        if not result.success:
            raise ArithmeticError(result.message)
    except Enough:
        pass
    return pd.DataFrame(rows), np.array(params), np.array(preds)


def save(name, frame, z, pred, folder=OUT):
    frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.13g")
    np.savez_compressed(folder / f"{name}.npz", z=z, pred=pred)


def fit(fold, stage="joint", mode="spatial", robust=False, limit=24, width=20):
    name = f"map{fold}_{stage}_{mode}" + ("_robust" if robust else "")
    start = perf_counter()
    m = Model(stage)
    try:
        p = Problem(m, Errors(fold, mode), 2.0 if robust else None)
        prep = perf_counter() - start
        if not (OUT / f"{name}.npz").exists():
            frame, z, pred = optimise(p, limit)
            frame["prep"] = prep
            save(name, frame, z, pred)
        else:
            frame = pd.read_csv(OUT / f"{name}.csv")
            z = np.load(OUT / f"{name}.npz")["z"]
        best = frame.loss.idxmin()
        print(
            name,
            best,
            frame.loc[best, ["loss", "train_rmse", "river", "coast"]].to_dict(),
            frame.wall.iloc[-1],
            flush=True,
        )
        if (
            stage == "joint"
            and mode == "spatial"
            and not robust
            and not (OUT / f"lap{fold}.npz").exists()
        ):
            clock = Clock(m)
            centre = z[best]
            m.predict(centre)
            m.flow.bind()
            result = sketch(
                p.jvp, p.vjp, m.map.n, len(p.e.y), width=width, checks=3, sigma=1.0
            )
            basis = result["basis"]
            probes = result["probes"]
            capture = np.sum((probes @ basis.T) ** 2) / np.sum(probes**2)
            meta = dict(capture=capture, dot=result["dot"], **clock.read())
            print("sketch", fold, meta, flush=True)
            (OUT / f"lap{fold}.json").write_text(json.dumps(meta, indent=2) + "\n")
            np.savez_compressed(
                OUT / f"lap{fold}.npz",
                s=result["s"],
                basis=basis,
                centre=centre,
                probes=probes,
            )
    finally:
        m.close()


def rml(fold, lo, hi, limit=8):
    start = perf_counter()
    model = Model()
    try:
        p = Problem(model, Errors(fold))
        with np.load(OUT / f"lap{fold}.npz") as a:
            spectrum = (a["s"], a["basis"])
            centre = a["centre"]
        prior = np.load(OUT / "prior.npz")["z"][1:]
        noise = innovations(fold, len(prior), len(p.e.y))
        prep = perf_counter() - start
        for i in range(lo, hi):
            name = f"fit{fold}_{i}"
            if (CACHE / f"{name}.npz").exists():
                continue
            p.prior = prior[i]
            p.noise = noise[i]
            frame, z, pred = optimise(p, limit, centre, spectrum)
            frame["member"] = i
            frame["prep"] = prep
            save(name, frame, z, pred, CACHE)
            print(
                "RML",
                fold,
                i,
                round(frame.wall.iloc[-1], 2),
                frame.loss.iloc[[0, -1]].to_list(),
                flush=True,
            )
    finally:
        model.close()
