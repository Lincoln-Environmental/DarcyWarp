"""Independent nonlinear directional checks at each selected model."""

import sys

import numpy as np

from blank_fit import Design
from blank_run import domain
from twin_sensitivity import CACHE, OUT, calibration, load_fit


def generate(draw):
    d = Design(domain(False))
    z, _ = load_fit(draw)
    v = np.random.default_rng(34714).normal(size=d.n)
    step = 1.0e-5
    v[np.minimum(z - d.lower, d.upper - z) <= step * abs(v)] = 0
    a = calibration(d, z - step * v)["pred"]
    b = calibration(d, z + step * v)["pred"]
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE / f"test_{draw}.npz", v=v, step=step, minus=a, plus=b)


def check(draw):
    d = Design(domain(False))
    with (
        np.load(CACHE / f"test_{draw}.npz") as f,
        np.load(OUT / f"jac_{draw}.npz") as a,
    ):
        num = (f["plus"] - f["minus"]) / (2 * f["step"])
        exact = a["J"] @ f["v"]
        diff = d.t.w * (num - exact)
        rel = np.linalg.norm(diff) / np.linalg.norm(d.t.w * num)
        print("finite differences", draw, rel, flush=True)
        if not rel < 2.0e-4:
            raise ArithmeticError("finite difference mismatch")
        np.savez_compressed(OUT / f"test_{draw}.npz", relative=rel, **f)


if __name__ == "__main__":
    draw = int(sys.argv[1])
    if len(sys.argv) == 2:
        generate(draw)
    else:
        check(draw)
