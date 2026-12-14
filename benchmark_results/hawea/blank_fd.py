"""Test the projected adjoints at the initial state and after four accepted steps."""

import sys

import numpy as np
import pandas as pd

from blank_fit import Design
from blank_run import OUT, WORK, domain


def check(sign, iteration=1):
    if sign not in {-1, 1}:
        raise ValueError(sign)
    design = Design(domain(False))
    with np.load(WORK / f"standard/jac{iteration:02d}.npz") as f:
        z = f["z"]
    rng = np.random.default_rng(610348 + iteration)
    v = rng.normal(size=design.n)
    e = 1.0e-5
    # Keep both directions in the box. In particular, the buried moraine
    # starts at its ceiling and can be tested once it has moved inside.
    v[np.minimum(z - design.lower, design.upper - z) <= e * abs(v)] = 0.0
    trial = design.solve(z + sign * e * v)
    np.savez(WORK / f"fd{iteration}_{sign}.npz", v=v, e=e, pred=trial["pred"], z=z)


def compare(iteration=1):
    design = Design(domain(False))
    with (
        np.load(WORK / f"fd{iteration}_1.npz") as plus,
        np.load(WORK / f"fd{iteration}_-1.npz") as minus,
        np.load(WORK / f"standard/jac{iteration:02d}.npz") as g,
    ):
        np.testing.assert_array_equal(plus["v"], minus["v"])
        np.testing.assert_array_equal(plus["z"], g["z"])
        np.testing.assert_array_equal(minus["z"], g["z"])
        obs = (plus["pred"] - minus["pred"]) / (2 * plus["e"])
        finite = g["q"].T @ (design.t.w * obs)
        adj = g["J"] @ plus["v"]
        print(
            "check",
            np.linalg.norm(adj - finite) / np.linalg.norm(finite),
            np.max(abs(adj - finite)),
        )
        OUT.mkdir(exist_ok=True, parents=True)
        suffix = "" if iteration == 1 else f"_step{iteration - 1}"
        pd.DataFrame(
            {"adjoint": adj, "centred_difference": finite, "error": adj - finite}
        ).to_csv(OUT / f"derivatives{suffix}.csv", index=False)
        np.savez_compressed(
            OUT / f"difference{suffix}.npz",
            step=plus["e"],
            direction=plus["v"],
            positive=plus["pred"],
            negative=minus["pred"],
            q=g["q"],
            J=g["J"],
            z=g["z"],
        )


if __name__ == "__main__":
    it = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if len(sys.argv) == 1 or sys.argv[1] == "compare":
        compare(it)
    else:
        check(int(sys.argv[1]), it)
