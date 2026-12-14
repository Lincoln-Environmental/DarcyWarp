"""Compare the original time schedule and the faster weekly propagation."""

import sys

import numpy as np

from joint_adjoint import CACHE
from joint_fit import Fit
from joint_forecast import future
from joint_run import forward


def detailed(tag, which):
    a = Fit()
    folder = CACHE / f"{tag}_members"
    if which in ("pump", "repeat"):
        z = np.load(CACHE / f"{tag}_z.npy")
        a.dom.set_field(*a.field(z))
        end = np.load(CACHE / f"{tag}.npz")["end"]
        q = future(a.dom, end, 1.2 if which == "pump" else 1.0, fine=True)
        np.savez(CACHE / f"{tag}_fine_{which}.npz", **q)
    else:
        i = int(which)
        choice = bool(np.load(folder / f"{i:03d}_choice.npz")["accept"])
        stage = "corrected" if choice else "linear"
        z = np.load(folder / f"{i:03d}_{stage}.npz")["z"]
        extra = np.load(CACHE / "draws.npz")["delta"][:, i]
        a.dom.set_field(*a.field(z, extra))
        run = forward(a.dom, tol=1e-8)
        np.savez(folder / f"{i:03d}_fine.npz", **run)
        for name, mult in [("repeat", 1.0), ("pump", 1.2)]:
            q = future(a.dom, run["end"], mult, fine=True)
            np.savez(folder / f"{i:03d}_fine_{name}.npz", **q)
    print("verified", tag, which, flush=True)


if __name__ == "__main__":
    detailed(*sys.argv[1:])
