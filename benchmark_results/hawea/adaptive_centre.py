"""Refresh the DW tangent at the mean transformed controls of each two-step group."""

import sys
from pathlib import Path

import numpy as np

from blank_fit import Design
from blank_run import domain
from twin_collect import array
from twin_sensitivity import calibration, projected_check, tangent

OUT = Path("results/adaptive")
CACHE = Path("cache/adaptive")
EPS = 1.0e-5


def centre(draw):
    data = array("ensemble")
    return data["z"][data["draw"] == draw].mean(0)


def prepare(draw, mode):
    OUT.mkdir(parents=True, exist_ok=True)
    d = Design(domain(False))
    z = centre(draw)
    if mode == "derivative":
        a = calibration(d, z)
        j, err = tangent(d, a)
        check = projected_check(d, a, j)
        np.savez_compressed(
            OUT / f"centre_{draw}.npz",
            z=z,
            J=j,
            pred=a["pred"],
            trace=a["trace"],
            closure=a["flux"][:, -1],
            linear_error=err,
            **check,
        )
    elif mode == "fd":
        v = np.random.default_rng(731402 + draw).normal(size=d.n)
        v[np.minimum(z - d.lower, d.upper - z) <= EPS * abs(v)] = 0.0
        low = calibration(d, z - EPS * v)["pred"]
        high = calibration(d, z + EPS * v)["pred"]
        np.savez_compressed(
            OUT / f"direction_{draw}.npz", z=z, v=v, step=EPS, minus=low, plus=high
        )
    else:
        raise ValueError(mode)
    print("complete", draw, mode, flush=True)


if __name__ == "__main__":
    prepare(int(sys.argv[1]), sys.argv[2])
