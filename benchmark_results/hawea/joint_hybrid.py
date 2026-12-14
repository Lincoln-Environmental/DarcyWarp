"""Conditional prior complements, bounded linear draws and nonlinear RML corrections."""

import argparse
import time

import numpy as np

from joint_adjoint import CACHE
from joint_fit import Fit
from joint_forecast import future, weekly
from joint_physics import tangent
from joint_run import forward


def complement(tag):
    fit = Fit()
    fit.dom.set_field(*fit.field(np.load(CACHE / f"{tag}_z.npy")))
    states = np.load(CACHE / f"{tag}_heads.npy", mmap_mode="r")
    delta = np.load(CACHE / "draws.npz")["delta"]
    np.savez(
        CACHE / f"{tag}_extra.npz", **tangent(fit.dom, fit.t, states, delta, False)
    )


class Hybrid:
    def __init__(self, tag):
        self.tag = tag
        self.fit = a = Fit()
        self.z, self.y, self.J = a.start(tag)
        with np.load(CACHE / f"{tag}_extra.npz") as e:
            np.testing.assert_allclose(e["pred"], self.y, rtol=0, atol=1e-7)
            self.extra = e["J"]
        with np.load(CACHE / "draws.npz") as q:
            self.noise = q["noise"]
            self.delta = q["delta"]
            self.prior = q["prior"]
        with np.load(CACHE / f"{tag}_weekly.npz") as w:
            self.base = w["pred"]
        self.folder = CACHE / f"{tag}_members"
        self.folder.mkdir(parents=True, exist_ok=True)
        weekly(a.dom)

    def loss(self, i, z, y):
        r = self.fit.w * (y - self.fit.t.y) - self.noise[i]
        dz = z - self.prior[i]
        return r @ r + dz @ dz

    def initial(self, i):
        return self.fit.solve(
            self.z, self.y + self.extra[:, i], self.J, self.prior[i], self.noise[i]
        )

    def anchored(self, y):
        # Match the fine centre while retaining the member's nonlinear departure.
        # A changed wet/dry classification invalidates this additive correction.
        pred = y + (self.y - self.base)
        n = len(self.fit.t.h)
        flag = self.fit.t.dry
        use_raw = (y[:n] == flag) | (self.base[:n] == flag) | (self.y[:n] == flag)
        pred[:n][use_raw] = y[:n][use_raw]
        return pred

    def trial(self, i, z, stage):
        a = self.fit
        path = self.folder / f"{i:03d}_{stage}.npz"
        if path.exists():
            with np.load(path) as q:
                result = dict(q)
            np.testing.assert_allclose(z, result["z"], atol=1.0e-9)
        else:
            a.dom.set_field(*a.field(z, self.delta[:, i]))
            result = forward(a.dom, tol=1.0e-8)
            result["raw"] = result["pred"]
            result["pred"] = self.anchored(result["raw"])
            result["z"] = z
            result["loss"] = self.loss(i, z, result["pred"])
            result["phi"] = a.score(z, result["pred"])[0]
            np.savez(path, **result)
        print("score", i, stage, result["loss"], result["phi"], flush=True)
        return result

    def member(self, i):
        a = self.fit
        start = time.perf_counter()
        z = self.initial(i)
        print("draw", i, "change", np.linalg.norm(z - self.z), flush=True)
        first = self.trial(i, z, "linear")
        # Re-use the centre tangent as a preconditioner for a single bounded
        # RML iteration. Keep the prior, residual perturbations and tail fixed.
        du = a.solve(z, first["pred"], self.J, self.prior[i], self.noise[i]) - z
        alpha = min(0.8, 3.0 / max(1.0e-15, np.linalg.norm(du)))
        new = self.trial(i, z + alpha * du, "corrected")
        accept = bool(new["loss"] < first["loss"])
        best = new if accept else first
        print("accepted", i, accept, flush=True)
        np.savez(
            self.folder / f"{i:03d}_choice.npz",
            accept=accept,
            alpha=alpha,
            increment=du,
        )
        for name, result, mult in [
            ("start", first, 1.0),
            ("hybrid", best, 1.0),
            ("pump", best, 1.2),
            ("analogue", best, 1.0),
        ]:
            path = self.folder / f"{i:03d}_{name}.npz"
            if path.exists():
                continue
            if name == "analogue" and i % 4 == 3:
                data = dict(np.load(self.folder / f"{i:03d}_hybrid.npz"))
            elif name == "hybrid" and not accept:
                data = dict(np.load(self.folder / f"{i:03d}_start.npz"))
            else:
                a.dom.set_field(*a.field(result["z"], self.delta[:, i]))
                data = future(
                    a.dom, result["end"], mult, year=i % 4 if name == "analogue" else 3
                )
            np.savez(path, **data)
        print("complete", i, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    h = Hybrid(args.tag)
    for i in args.indices:
        h.member(i)
