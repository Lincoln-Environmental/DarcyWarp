"""Paired, local, bounded randomised maximum likelihood for the two Hāwea fits."""

import sys
import time

import numpy as np
from scipy.optimize import lsq_linear

from blank_fit import Design
from blank_run import domain, metrics, trajectory
from twin_sensitivity import CACHE, OUT, TOL, predict

N = 24
SEED = 1434622
SD = np.array([0.15, 0.10, 0.10, 0.10, 0.05])
RADII = (3.0, 1.5)


def innovations(d, i):
    # Separate deterministic streams leave the pairing invariant to worker order.
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i]))
    target = rng.normal(size=d.t.number)
    target[d.t.w == 0] = 0.0
    prior = rng.normal(size=d.n)
    forcing = rng.normal(size=len(SD)) * SD
    return prior, target, forcing


def anchored(t, y, weekly, fine):
    v = y + fine - weekly
    n = len(t.h)
    dry = (y[:n] == t.dry) | (weekly[:n] == t.dry) | (fine[:n] == t.dry)
    v[:n][dry] = y[:n][dry]
    return v


def bounded(d, G, r, R, prior_residual, z, radius):
    """Solve a box-constrained local problem in the preferred-homogeneity norm."""
    # The damping multiplier limits the change, never the loss used for acceptance.
    lo, hi = d.lower - z, d.upper - z

    def trial(mu):
        A = np.vstack((G, R, np.sqrt(mu) * R))
        b = np.r_[-r, -prior_residual, np.zeros(d.n)]
        ans = lsq_linear(A, b, bounds=(lo, hi), method="bvls", tol=1.0e-11)
        if not ans.success:
            raise ArithmeticError(ans.message)
        return ans.x, np.linalg.norm(R @ ans.x)

    v, size = trial(0.0)
    if size <= radius:
        return v
    low, high = 0.0, max(1.0, size / radius)
    v, size = trial(high)
    while size > radius:
        low = high
        high *= 4
        v, size = trial(high)
    for _ in range(10):
        mid = (low + high) * 0.5
        step, norm = trial(mid)
        if norm <= radius:
            v, high = step, mid
        else:
            low = mid
    return v


class Local:
    def __init__(self, draw):
        self.draw = draw
        d = self.d = Design(domain(False))
        self.w = d.t.w / d.unit
        self.R = d.L / d.unit
        with np.load(OUT / f"jac_{draw}.npz") as f:
            self.z = f["z"]
            self.fine = f["fine"]
            self.weekly = f["weekly"]
            self.G = self.w[:, None] * f["J"]
        self.future = None

    def loss(self, z, y):
        r = self.w * (y - self.d.t.y) - self.noise
        p = self.R @ z - self.prior
        return r @ r + p @ p

    def proposal(self, z, y, G, radius):
        r = self.w * (y - self.d.t.y) - self.noise
        return bounded(self.d, G, r, self.R, self.R @ z - self.prior, z, radius)

    def trial(self, z):
        self.d.apply(z)
        a = trajectory(self.d.m, self.d.t, unpack=False, tol=TOL)
        y = anchored(self.d.t, a["pred"], self.weekly, self.fine)
        return {
            "z": z,
            "pred": y,
            "raw": a["pred"],
            "end": a["end"],
            "closure": a["flux"][:, -1],
            "trace": a["trace"],
            "retries": len(a["retries"]),
            "loss": self.loss(z, y),
            "phi": metrics(self.d.t, y)["phi"],
        }

    def fit(self, i):
        self.prior, self.noise, shifts = innovations(self.d, i)
        start = time.perf_counter()
        base = self.loss(self.z, self.fine)
        step = self.proposal(self.z, self.fine, self.G, RADII[0])
        a = self.trial(self.z + step)
        print("initial", self.draw, i, base, a["loss"], a["phi"], flush=True)
        # Fit the secant through the first nonlinear evaluation in prior units.
        column = self.R @ step
        discrepancy = self.w * (a["pred"] - self.fine) - self.G @ step
        G = self.G + np.outer(
            discrepancy, (column @ self.R) / max(column @ column, 1e-24)
        )
        origin, y = (a["z"], a["pred"]) if a["loss"] < base else (self.z, self.fine)
        dz = self.proposal(origin, y, G, RADII[1])
        b = self.trial(origin + 0.8 * dz)
        print("corrected", self.draw, i, b["loss"], b["phi"], flush=True)
        best = min((a, b), key=lambda x: x["loss"])
        # Retry shorter steps only if neither trial improved the perturbed fit.
        stages = [a, b]
        for delta in (0.25 * (best["z"] - self.z), 0.0625 * step, 0.015625 * step):
            if best["loss"] < base:
                break
            c = self.trial(self.z + delta)
            stages.append(c)
            best = min((best, c), key=lambda x: x["loss"])
            print("shortened", self.draw, i, c["loss"], c["phi"], flush=True)
        if best["loss"] >= base:
            raise ArithmeticError(("no improvement", self.draw, i, base, best["loss"]))
        k = next(j for j, v in enumerate(stages) if v is best)
        data = {key: np.stack([s[key] for s in stages]) for key in a if key != "end"}
        data.update(
            draw=self.draw,
            member=i,
            prior=self.prior,
            noise=self.noise,
            shifts=shifts,
            centre_loss=base,
            choice=k,
            end=best["end"],
            seconds=time.perf_counter() - start,
        )
        print(
            "fit",
            self.draw,
            i,
            k,
            best["loss"],
            best["phi"],
            data["seconds"],
            flush=True,
        )
        return data

    def forecast(self, fit):
        # A separate domain keeps the original calibration stresses intact.
        if self.future is None:
            self.future = Design(domain(False))
        start = time.perf_counter()
        z = fit["z"][int(fit["choice"])]
        runs = [
            predict(self.future, z, fit["end"], mult, shifts)
            for shifts in (None, fit["shifts"])
            for mult in (1.0, 1.2)
        ]
        return {
            "levels": np.stack([r[0] for r in runs]),
            "flux": np.stack([r[1] for r in runs]),
            "trace": np.stack([r[2] for r in runs]),
            "retries": np.array([r[3] for r in runs]),
            "seconds": time.perf_counter() - start,
            "z": z,
        }

    def run(self, i):
        CACHE.mkdir(exist_ok=True, parents=True)
        path = CACHE / f"fit_{self.draw}_{i:03}.npz"
        dest = CACHE / f"future_{self.draw}_{i:03}.npz"
        if not path.exists():
            result = self.fit(i)
            np.savez_compressed(path, **result)
        else:
            with np.load(path) as f:
                result = dict(f)
            for key, v in zip(
                ["prior", "noise", "shifts"], innovations(self.d, i), strict=True
            ):
                np.testing.assert_allclose(result[key], v)
        if not dest.exists():
            future = self.forecast(result)
            np.savez_compressed(dest, **future)
            print("complete", self.draw, i, future["seconds"], flush=True)


if __name__ == "__main__":
    local = Local(int(sys.argv[1]))
    for i in map(int, sys.argv[2:]):
        local.run(i)
