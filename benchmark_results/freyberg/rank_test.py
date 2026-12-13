"""Propagate paired low-rank Laplace draws through full nonlinear MF6."""

import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import HDS, Design, heads
from freyberg.laplace import worker
from freyberg.sketch import RANKS, ROOT
from freyberg.validation import scores


def cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + usage.ru_utime + usage.ru_stime


def contract(x, s, basis):
    return x + ((x @ basis.T) * (1 / np.hypot(1, s) - 1)) @ basis


def run(p, k):
    assert k in RANKS
    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    key = f"adj_fixed_{p}"
    with np.load(ROOT / "fits.npz") as fits:
        z = fits[key]
        center = fits[key + "_heads"]
    with np.load(f"verified{p}.npz") as a:
        v = a["basis"][:k]
        s = a["s"][:k]
        probes = a["probes"]
        meta = {key: float(a[key]) for key in ["cpu", "fd", "dot"]}
    np.testing.assert_allclose(v @ v.T, np.eye(k), atol=1e-10)
    draws = np.random.default_rng(4200).standard_normal((100, len(z)))
    samples = z + contract(draws, s, v)
    assert abs(samples).max() <= 6
    start = cpu()
    sim = worker((f"_{p}_{k}", samples))
    elapsed = cpu() - start
    assert np.isfinite(sim).all() and abs(sim).max() < 1e10
    fields = np.stack([d.properties(x) for x in samples])
    stats = scores(d, ref, fields, sim, p)
    future = slice(7, None)
    mean = sim.mean(axis=0)
    quantiles = np.quantile(sim, [0.1, 0.9], axis=0)
    stats.update(
        rank=k,
        sketch_cpu=meta["cpu"],
        forecast_cpu=elapsed,
        fd_error=meta["fd"],
        dot_error=meta["dot"],
        retained_dof=np.sum(s**2 / (1 + s**2)),
        last_s=s[-1],
        projected_energy_pct=100 * np.sum((probes @ v.T) ** 2) / np.sum(probes**2),
        center_mm=1000 * np.sqrt(np.mean((center[future] - ref[future]) ** 2)),
        shift_mm=1000 * np.sqrt(np.mean((mean[future] - center[future]) ** 2)),
    )
    print(p, k, stats, flush=True)
    name = f"rank{p}_{k}"
    np.savez_compressed(name + ".npz", mean=mean, quantiles=quantiles)
    pd.DataFrame([stats]).to_csv(name + ".csv", index=False)


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
