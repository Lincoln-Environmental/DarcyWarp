"""Run independent randomized MAP fits in parallel on CPUs."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from freyberg.adjoint import Inverse
from freyberg.design import DENSITIES, MEMBERS


def task(pair):
    p, i = pair
    if not Path(f"adj_{p}_{i}.npz").exists():
        Inverse().fit(p, i, 8)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        list(pool.map(task, [(p, i) for i in range(MEMBERS) for p in DENSITIES]))
