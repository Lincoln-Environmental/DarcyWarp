"""Check a realised adaptive gradient, then replay member zero on the original schedule."""

import sys

import numpy as np

from adaptive_centre import CACHE, OUT
from adaptive_rml import Adaptive, read
from twin_fidelity import replay


def check(draw):
    member = Adaptive(draw)
    original = member.start(0)
    a = read(CACHE / f"fit_{draw}_000.npz")
    # First proposal uses the group tangent. Trial two uses a member-specific adjoint.
    j = 1
    k = int(a["from_index"][j])
    z = a["z"][k] if k >= 0 else original["z"]
    step = 1.0e-5
    d = member.d
    v = np.random.default_rng(23471 + draw).normal(size=d.n)
    v[np.minimum(z - d.lower, d.upper - z) <= 2 * step * abs(v)] = 0.0
    test = {}
    for key, factor in (("minus", -1), ("plus", 1)):
        trial = member.trial(z + factor * step * v)
        test[key] = trial["pred"]
        test[key + "_loss"] = trial["loss"]
    numerical = (test["plus_loss"] - test["minus_loss"]) / (2 * step)
    adjoint = 2 * (a["half_gradient"][j] @ v)
    rel = abs(numerical - adjoint) / max(1.0, abs(numerical))
    print("gradient", draw, numerical, adjoint, rel, flush=True)
    np.savez_compressed(
        OUT / f"gradient_{draw}.npz",
        z=z, step=step, v=v, trial=j + 1, numerical=numerical,
        adjoint=adjoint, relative=rel, **test,
    )
    if not rel < 0.001:
        raise ArithmeticError(("adaptive gradient error", draw, rel))


if __name__ == "__main__":
    draw = int(sys.argv[1])
    check(draw)
    replay(draw, cache=CACHE, folder=OUT)
