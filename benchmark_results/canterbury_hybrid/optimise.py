"""Budgeted L-BFGS-B experiments. Selection sees training data only."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .hydraulics import OUT, peak_mib
from .problem import Problem


@dataclass(frozen=True)
class Limits:
    pairs: int = 60
    seconds: float = 300.0
    patience: int = 2
    min_gain: float = 0.0005

    def __post_init__(self):
        if (
            self.pairs < 1
            or not np.isfinite(self.seconds)
            or self.seconds <= 0
            or self.patience < 1
            or self.min_gain < 0
        ):
            raise ValueError("Invalid solve, time or stagnation limit")


class EndStage(Exception):
    pass


def aggregate(positions, width, x, bounds):
    """A common increment per block, with bounds valid for every child."""
    _, groups = np.unique(positions // width, axis=0, return_inverse=True)
    n = groups.max() + 1
    low, high = np.full(n, -np.inf), np.full(n, np.inf)
    np.maximum.at(low, groups, bounds[0] - x)
    np.minimum.at(high, groups, bounds[1] - x)
    return groups, np.column_stack((low, high))


class Run:
    def __init__(self, problem, limits=Limits(), seed=516):
        self.p, self.limits = problem, limits
        self.rng = np.random.default_rng(seed)
        self.rows, self.predictions, self.params = [], [], []
        self.best = None
        self.events = []
        self.start = perf_counter()
        self.initial = problem.flow.counts.copy()
        self.shared_cov = False
        self.retained = []
        self.setup = problem.flow.seconds

    def reuse(self, stem, length):
        """Charge the exact shared calibrated prefix once in each comparison."""
        df = pd.read_csv(OUT / f"{stem}.csv").iloc[:length]
        if len(df) != length or self.rows or not (df.weight == 1.0).all():
            raise ValueError("Invalid common path")
        with np.load(OUT / f"{stem}.npz") as saved:
            self.predictions = list(saved["pred"][:length])
            self.params = list(saved["x"][:length])
        if len(self.params) != length or len(self.predictions) != length:
            raise ValueError("Missing pilot trajectory")
        self.rows = df.to_dict(orient="records")
        k = int(df.phi.argmin())
        self.best = self.rows[k]["phi"], self.params[k], k
        last = self.rows[-1]
        self.start -= last["wall"]
        self.setup -= last["numerical"]
        for key in self.initial:
            self.initial[key] -= last[key]
        self.events.append({"stage": "prefix", "source": stem, "steps": length})

    def clock(self):
        f = self.p.flow
        return dict(
            wall=perf_counter() - self.start,
            numerical=f.seconds - self.setup,
            peak_mib=peak_mib(),
            **{k: v - self.initial[k] for k, v in f.counts.items()},
        )

    def used(self):
        c = self.clock()
        return (c["forward"] + c["adjoint"] + c["tangent"]) / 2

    def stage(self, x, end, label, weight=1.0, width=None):
        p = self.p
        m = p.map
        if width is None:
            group = None
            initial = x
            bounds = np.broadcast_to(m.bounds, (len(x), 2))
        else:
            group, bounds = aggregate(m.positions, width, x, m.bounds)
            initial = np.zeros(len(bounds))
        best = None
        value = np.inf

        def objective(u):
            nonlocal best, value
            if (
                self.used() + 1 > min(end, self.limits.pairs)
                or self.clock()["wall"] >= self.limits.seconds
            ):
                raise EndStage
            z = u.copy() if group is None else x + u[group]
            val, g = p.evaluate(z, weight)
            if not (np.isfinite(val) and np.isfinite(g).all()):
                raise ArithmeticError("Nonfinite cost or gradient")
            row = dict(stage=label, weight=weight, **p.stats, **self.clock())
            self.rows.append(row)
            self.predictions.append(p.pred.copy())
            if m.n < 10000:
                self.params.append(z)
            if val < value:
                value = val
                best = z
            if self.best is None or row["phi"] < self.best[0]:
                self.best = row["phi"], z, len(self.rows) - 1
            if len(self.rows) % 10 == 0 or len(self.rows) == 1:
                print(
                    label,
                    len(self.rows),
                    round(self.best[0], 3),
                    round(row["wall"], 2),
                    flush=True,
                )
            if group is not None:
                g = np.bincount(group, g, len(bounds))
            return val, g

        try:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=bounds,
                jac=True,
                options={"ftol": 1.0e-12, "gtol": 1.0e-7, "maxcor": 8},
            )
            self.events.append({"stage": label, "message": str(result.message)})
        except EndStage:
            pass
        return x if best is None else best

    def optimise(self, x, method):
        n = self.limits.pairs
        if method == "multi":
            x = self.stage(x, n // 10, "regional", width=250)
            x = self.stage(x, n // 4, "district", width=120)
        elif method in ("fixed", "adaptive"):
            x = self.stage(x, n // 8, "prior", 0.002)
            if not self.rows:
                raise TimeoutError("No continuation evaluation completed")
            w = 0.05
            if method == "adaptive":
                reg = self.p.map.penalty(x - self.p.centre)[0]
                w = adaptive_weight(reg, self.rows[-1]["data"])
            x = self.stage(x, n // 4, "ramp", w)
        elif method != "baseline":
            from .explore import search

            return search(self, x, method)
        self.stage(x, n, "full")
        return self.best[1]

    def save(self, stem):
        if self.best is None:
            raise TimeoutError("No objective evaluation completed")
        df = pd.DataFrame(self.rows)
        df.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.12g")
        np.savez_compressed(
            OUT / f"{stem}.npz", pred=self.predictions, x=self.params, best=self.best[1]
        )
        import json

        (OUT / f"{stem}.json").write_text(
            json.dumps(self.events, indent=2, default=float) + "\n"
        )


def adaptive_weight(reg, data):
    # Increase the target data contribution to ~20 times the current roughness.
    return float(np.clip(20.0 * reg / max(data, 1.0), 0.01, 0.5))


def compare(kind, methods, starts=("flat", "tilt"), limits=Limits()):
    t0 = perf_counter()
    p = Problem(kind)
    print("build", perf_counter() - t0, "parameters", p.map.n, flush=True)
    try:
        for name in starts:
            for method in methods:
                stem = f"{kind}_{name}_{method}"
                if (OUT / f"{stem}.json").exists():
                    raise FileExistsError(stem)
                run = Run(p, limits)
                cov_file = OUT / f"{kind}_{name}_cov.csv"
                standard = limits == Limits()
                if (
                    method == "hybrid"
                    and kind == "original"
                    and standard
                    and cov_file.exists()
                ):
                    # 30 local calls, 3 signed probes, 10 first-hop refinements.
                    run.reuse(cov_file.stem, 43)
                    run.shared_cov = True
                elif (
                    method in ("hop", "cov", "hybrid")
                    and kind != "cells"
                    and standard
                    and (OUT / f"{kind}_{name}_baseline.csv").exists()
                ):
                    run.reuse(stem.rsplit("_", 1)[0] + "_baseline", limits.pairs // 2)
                run.optimise(p.map.start(name), method)
                print(stem, run.best[0], run.clock(), flush=True)
                run.save(stem)
    finally:
        p.flow.close()


def extend_cells(method, seconds=300.0):
    """Continue the flat-start cell experiment with an identical memory reset."""
    stem = f"cells_flat_{method}"
    df = pd.read_csv(OUT / f"{stem}.csv")
    last = df.iloc[-1]
    x = np.load(OUT / f"{stem}.npz")["best"]
    p = Problem("cells")
    try:
        run = Run(p, Limits(500, seconds))
        run.setup -= last.numerical
        run.start -= last.wall
        for key in run.initial:
            run.initial[key] -= int(last[key])
        run.stage(x, 500, "polish")
        print(stem, run.best[0], run.clock(), flush=True)
        run.save(stem + "_extended")
    finally:
        p.flow.close()
