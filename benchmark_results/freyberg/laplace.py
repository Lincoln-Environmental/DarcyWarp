"""Sparse-mask Laplace pilot using the full observation Jacobian."""

import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import HDS, MONTHS, SIGMA, Design, heads
from freyberg.validation import scores


def shrink(j, draws):
    _, s, v = np.linalg.svd(j / SIGMA, full_matrices=False)
    return draws + ((draws @ v.T) * (1 / np.hypot(1, s) - 1)) @ v, s


def worker(args):
    k, z = args
    d = Design("model")
    d.folder = Path(f"verify{k}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    return np.stack([d.forward(x) for x in z])


def run(j=None):
    from freyberg.adjoint import Inverse

    inv = Inverse()
    d = inv.d
    z = np.load(Path(__file__).parent / "dw_comparison" / "fits.npz")["adj_fixed_1"]
    ix = d.select(1)
    y = inv.ref[MONTHS][:, ix]
    if j is None:
        t = time.process_time()
        j = inv.solve(z, (ix, y), jacobian=True)
        print("Jacobian CPU", time.process_time() - t)
    delta, s = shrink(j, np.random.default_rng(4200).standard_normal((100, len(z))))
    samples = z + delta
    print(
        "max",
        abs(samples).max(),
        "effective dimension",
        np.sum(s**2 / (1 + s**2)),
        flush=True,
    )
    assert abs(samples).max() <= 6
    with ProcessPoolExecutor(4) as pool:
        sim = np.concatenate(
            list(pool.map(worker, enumerate(np.array_split(samples, 4))))
        )
    assert np.isfinite(sim).all() and abs(sim).max() < 1e10
    fields = np.stack([d.properties(x) for x in samples])
    row = scores(d, heads(Path("model") / HDS)[:, d.active], fields, sim, 1)
    print(row, flush=True)
    np.savez_compressed(
        "pilot.npz",
        jacobian=j,
        singular_values=s,
        z=samples,
        mean=sim.mean(axis=0),
        quantiles=np.quantile(sim, [0.1, 0.9], axis=0),
    )
    pd.DataFrame([row]).to_csv("pilot.csv", index=False)


if __name__ == "__main__":
    run()
