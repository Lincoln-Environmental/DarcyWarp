"""Replay RML checkpoints with independent full-horizon MODFLOW 6."""

import shutil
import sys
from pathlib import Path

import numpy as np

from freyberg.design import HDS, Design, heads
from freyberg.rank_test import cpu
from freyberg.sketch import ROOT
from freyberg.validation import scores

DENSITIES = (10, 25, 50)
STEPS = (0, 1, 2, 4, 8, 12)


def replay(d, p, i, steps):
    src = Path(f"fit_{p}_{i}.npz")
    with np.load(src) as f:
        for k in steps:
            out = Path(f"pred_{p}_{i}_{k}.npz")
            z = f["z"][k]
            if out.exists():
                with np.load(out) as a:
                    if np.array_equal(a["z"], z):
                        continue
            start = cpu()
            sim = d.forward(z)
            elapsed = cpu() - start
            assert np.isfinite(sim).all() and abs(sim).max() < 1e10
            np.savez_compressed(out, z=z, sim=sim, cpu=elapsed)


def score(d, p, ids, k):
    ref = heads(Path("model") / HDS)[:, d.active]
    with np.load(ROOT / "fits.npz") as f:
        center = f[f"adj_fixed_{p}_heads"]
    sims, params = [], []
    cost, evals, runtime, ratios = [], [], [], []
    for i in ids:
        with np.load(f"pred_{p}_{i}_{k}.npz") as a, np.load(f"fit_{p}_{i}.npz") as f:
            np.testing.assert_array_equal(a["z"], f["z"][k])
            params.append(a["z"])
            sims.append(a["sim"])
            runtime.append(float(a["cpu"]))
            cost.append(float(f["cpu"][k]) if k else 0.0)
            evals.append(int(f["evals"][k]) if k else 0)
            ratios.append(f["cost"][k] / f["cost"][0])
    sim = np.stack(sims)
    fields = np.stack([d.properties(z) for z in params])
    row = scores(d, ref, fields, sim, p)
    x = sim[:, 7:]
    shift = x.mean(axis=0) - center[7:]
    row.update(
        step=k,
        members=len(ids),
        shift_mm=1000 * np.sqrt(np.mean(shift**2)),
        fit_cpu=sum(cost),
        forecast_cpu=sum(runtime),
        evaluations=sum(evals),
        median_cost_ratio=np.median(ratios),
    )
    return row, np.stack(params), sim


def batch(ids, steps, folder):
    d = Design("model")
    d.folder = Path(folder)
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    for i in ids:
        for p in DENSITIES:
            replay(d, p, i, steps)


if __name__ == "__main__":
    start, end = map(int, sys.argv[1:3])
    batch(range(start, end), STEPS, f"eval_{start}")
