"""Continue the same Hāwea randomised fits with adaptive radii and projected adjoints."""

import sys
import time

import numpy as np
import pandas as pd

from adaptive_centre import CACHE, OUT
from blank_adjoint import reverse
from blank_run import metrics, trajectory
from twin_collect import array
from twin_rml import Local, anchored, innovations
from twin_sensitivity import TOL

LIMIT = 5
INITIAL = 1.5
MODES = 12


def read(path):
    with np.load(path) as f:
        return dict(f)


def checkpoint(path, **items):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **items)
    tmp.replace(path)


def radius_update(radius, ratio, norm):
    if ratio <= 0:
        return max(0.04, 0.4 * min(radius, norm))
    if ratio < 0.25:
        return max(0.04, radius * 0.6)
    if ratio > 0.70 and norm >= 0.90 * radius:
        return min(4.0, radius * 1.55)
    return radius


def projection(G, inv, residual, new):
    """Strongest prior-scaled data directions, active residual and newly wet heads."""
    U = np.linalg.svd(G @ inv, full_matrices=False)[0][:, :MODES]
    candidates = [residual[:, None] / max(1.0e-15, np.linalg.norm(residual)), U]
    if len(new):
        extra = np.zeros((len(residual), len(new)))
        extra[new, np.arange(len(new))] = 1.0
        candidates.append(extra)
    u, s, _ = np.linalg.svd(np.hstack(candidates), full_matrices=False)
    return u[:, s > 1.0e-10]


class Adaptive(Local):
    def __init__(self, draw):
        super().__init__(draw)
        self.inv = np.linalg.inv(self.R)
        a = read(OUT / f"centre_{draw}.npz")
        self.G0 = self.w[:, None] * a["J"]
        self.dry0 = self.dry(a["pred"])
        self.starting = array("ensemble")
        self.trials = array("trials")
        self.members = pd.read_csv("results/twins/members.csv")

    def dry(self, y):
        return y[: len(self.d.t.h)] == self.d.t.dry

    def start(self, i):
        a = self.starting
        ix = np.flatnonzero((a["draw"] == self.draw) & (a["member"] == i)).item()
        prior, noise, shifts = innovations(self.d, i)
        for name, ref in zip(
            ["prior", "noise", "shifts"], [prior, noise, shifts], strict=True
        ):
            np.testing.assert_array_equal(a[name][ix], ref)
        self.prior, self.noise, self.shifts = prior, noise, shifts
        row = self.members.iloc[ix]
        idx = int(row["index"])
        y = self.trials["pred"][idx]
        z = a["z"][ix]
        np.testing.assert_array_equal(z, self.trials["z"][idx])
        loss = self.loss(z, y)
        np.testing.assert_allclose(loss, row.final_loss)
        return {
            "z": z,
            "raw": self.trials["raw"][idx],
            "pred": y,
            "loss": loss,
            "phi": row.phi,
        }

    def trial(self, z):
        d = self.d
        d.apply(z)
        a = trajectory(d.m, d.t, unpack=True, tol=TOL)
        y = anchored(d.t, a["pred"], self.weekly, self.fine)
        return {
            "z": z,
            "pred": y,
            "raw": a["pred"],
            "loss": self.loss(z, y),
            "phi": metrics(d.t, y)["phi"],
            "trace": a["trace"],
            "closure": a["flux"][:, -1],
            "retries": len(a["retries"]),
            "states": a["states"],
        }

    def update(self, G, current):
        d = self.d
        r = self.w * (current["pred"] - d.t.y) - self.noise
        dry = self.dry(current["raw"])
        G[np.flatnonzero(dry)] = 0.0
        r[np.flatnonzero(dry)] = 0.0
        Q = projection(G, self.inv, r, np.flatnonzero(self.dry0 & ~dry))
        d.apply(current["z"])
        g = reverse(d.m, d.t, current["states"], current["raw"], q=Q)
        # reverse() includes original PEST weights. G operates in sigma units.
        projected = d.project(g) / d.unit
        G += Q @ (projected - Q.T @ G)
        check = np.linalg.norm(G.T @ r - projected.T @ (Q.T @ r)) / max(
            1.0, np.linalg.norm(G.T @ r)
        )
        if check > 1.0e-7:
            raise ArithmeticError(("projected gradient", check))
        return Q, np.array([Q.shape[1], g["linear"], g["replay"], check])

    def fit(self, i, limit=LIMIT):
        start = time.perf_counter()
        current = self.start(i)
        origin = current["z"]
        G = self.G0.copy()
        G[np.flatnonzero(self.dry(current["raw"]))] = 0.0
        radius = INITIAL
        runs = []
        selected = -1
        adj = np.zeros(4)
        previous_small = False
        stopped = "budget"
        Q = None
        for step in range(limit):
            z, y = current["z"], current["pred"]
            r = self.w * (y - self.d.t.y) - self.noise
            p = self.R @ z - self.prior
            dz = self.proposal(z, y, G, radius)
            v = self.R @ dz
            size = np.linalg.norm(v)
            projected = G @ dz
            expected = (
                current["loss"] - np.sum((r + projected) ** 2) - np.sum((p + v) ** 2)
            )
            if expected < 0.00005 * current["loss"] and runs:
                stopped = "predicted"
                break
            if expected <= 0:
                raise ArithmeticError(("nonpositive predicted reduction", expected))
            print(
                "propose", self.draw, i, step + 1, round(radius, 4), round(expected, 3),
                flush=True,
            )
            trial = self.trial(z + dz)
            reduction = current["loss"] - trial["loss"]
            rho = reduction / expected
            accepted = reduction > 0.0
            status_change = self.dry(trial["raw"]) != self.dry(current["raw"])
            grad = G.T @ r + self.R.T @ p
            rec = {key: value for key, value in trial.items() if key != "states"}
            rec.update(
                accepted=accepted,
                old_loss=current["loss"],
                radius=radius,
                size=size,
                predicted=expected,
                ratio=rho,
                from_index=selected,
                wet_changes=status_change.sum(),
                projection=projected,
                adjoint=adj,
                half_gradient=grad,
                step=step + 1,
            )
            runs.append(rec)
            print(
                "decision", self.draw, i, step + 1, int(accepted), round(rho, 4),
                round(trial["loss"], 4), round(trial["phi"], 4),
                int(status_change.sum()), flush=True,
            )
            small = accepted and reduction < 0.0005 * current["loss"]
            if accepted:
                current = trial
                selected = step
            if previous_small and small:
                stopped = "small"
                break
            previous_small = small
            if step + 1 == limit:
                break
            radius = radius_update(radius, rho, size)
            # Do not use the dry-cell replacement jump as a continuous derivative.
            mismatch = self.w * (trial["pred"] - y) - projected
            mismatch[np.flatnonzero(status_change)] = 0.0
            if not accepted and Q is not None:
                mismatch -= Q @ (Q.T @ mismatch)
            G += np.outer(mismatch, (v @ self.R) / max(size**2, 1.0e-24))
            if accepted or Q is None:
                if "states" not in current:
                    # Recover the original trajectory if trial one was rejected.
                    again = self.trial(current["z"])
                    np.testing.assert_allclose(
                        again["raw"], current["raw"], rtol=0, atol=1.0e-6
                    )
                    current["states"] = again["states"]
                Q, adj = self.update(G, current)
        if "states" not in current:
            current = self.trial(current["z"])
        data = {key: np.stack([row[key] for row in runs]) for key in runs[0]}
        data.update(
            draw=self.draw,
            member=i,
            choice=selected,
            origin=origin,
            picked=current["z"],
            shifts=self.shifts,
            end=current["states"][-1],
            stopped=stopped,
            seconds=time.perf_counter() - start,
        )
        print(
            "fit", self.draw, i, selected, len(runs), round(current["loss"], 3),
            round(current["phi"], 4), stopped, round(data["seconds"], 2), flush=True,
        )
        return data

    def run(self, i):
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"fit_{self.draw}_{i:03}.npz"
        dest = CACHE / f"future_{self.draw}_{i:03}.npz"
        if not path.exists():
            fit = self.fit(i)
            checkpoint(path, **fit)
        else:
            fit = read(path)
            point = self.start(i)
            np.testing.assert_array_equal(point["z"], fit["origin"])
            np.testing.assert_array_equal(self.shifts, fit["shifts"])
        if not dest.exists():
            chosen = dict(fit, z=fit["picked"][None, :], choice=0)
            future = self.forecast(chosen)
            checkpoint(dest, **future)
        else:
            future = read(dest)
            np.testing.assert_array_equal(fit["picked"], future["z"])
        print("complete", self.draw, i, round(float(future["seconds"]), 3), flush=True)


if __name__ == "__main__":
    Adaptive(int(sys.argv[1])).run(int(sys.argv[2]))
