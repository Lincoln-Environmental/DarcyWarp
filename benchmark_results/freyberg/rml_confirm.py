"""Choose RML effort on pilot objectives, then refit independent ensemble members."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from freyberg.rml import fit
from freyberg.rml_score import DENSITIES, STEPS, batch

PILOT = range(12)
FRESH = range(12, 44)


def choose(paths):
    gain = paths[:, :, :1] - paths
    if not np.all(gain[:, :, -1] > 0):
        raise ValueError("Every pilot member must improve")
    ratios = np.median(gain / gain[:, :, [-1]], axis=1)
    k = next(k for k in STEPS if np.min(ratios[:, k]) >= 0.95)
    return k, ratios


def selection():
    paths = []
    for p in DENSITIES:
        runs = []
        for i in PILOT:
            with np.load(f"fit_{p}_{i}.npz") as f:
                runs.append(f["cost"])
        paths.append(runs)
    return choose(np.array(paths))


def confirm(args):
    from freyberg.adjoint import Inverse

    start, end, k = args
    inv = Inverse()
    for i in range(start, end):
        for p in DENSITIES:
            fit(inv, p, i, k)
        batch([i], (0, k), f"fresh{start}")
        print("validated", i, flush=True)


if __name__ == "__main__":
    k, ratios = selection()
    print(k, ratios, flush=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(confirm, [(i, i + 8, k) for i in range(12, 44, 8)]))
