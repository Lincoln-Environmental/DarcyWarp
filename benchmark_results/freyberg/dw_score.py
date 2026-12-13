"""Independent full-length MF6 scoring for DarcyWarp calibrations."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import HDS, MONTHS, Design, heads
from freyberg.score import pest, predict, rmse
from freyberg.validation import scores


def evaluate(n, p):
    root = Path(f"dw{n}_{p}")
    info = json.loads((root / "budget.json").read_text())
    step = info["iteration"]
    assert step >= 1
    d = Design("model", n)
    ref = heads(Path("model") / HDS)[:, d.active]
    z, count, _ = pest(d, p, root, step)
    assert count == info["used"]
    d.folder = Path(f"eval{n}_{p}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    fields, sim = predict(d, z)
    ix = d.select(p)
    cols = [f"h{i}" for i in range(len(ix) * len(MONTHS))]
    expected = pd.read_csv(root / f"case.{step}.obs.csv", index_col=0).loc[
        list(range(n)), cols
    ]
    diff = sim[:, MONTHS][:, :, ix].reshape(n, -1) - expected.to_numpy()
    row = {
        "method": "ies",
        "members": n,
        "cpu": info["cpu"],
        "iterations": step,
        "evaluations": count,
        "replay_rmse_mm": rmse(diff) * 1000,
        "max_difference_mm": np.max(abs(diff)) * 1000,
        **scores(d, ref, fields, sim, p),
    }
    print(row, flush=True)
    np.savez_compressed(root / "validated.npz", z=z, mean=sim.mean(axis=0))
    pd.DataFrame([row]).to_csv(root / "score.csv", index=False)


def point(d, ref, p, z):
    h = d.forward(z)
    assert np.isfinite(h).all() and np.max(abs(h)) < 1e10
    bias = h - ref
    ix = d.select(p)
    rest = np.setdiff1d(np.arange(d.n), ix)
    row = {
        "percent": p,
        "sites": len(ix),
        "observations": len(ix) * len(MONTHS),
        "train_mm": 1000 * rmse(bias[MONTHS][:, ix]),
        "spatial_mm": 1000 * rmse(bias[MONTHS][:, rest]) if rest.size else np.nan,
        "future_mm": 1000 * rmse(bias[max(MONTHS) + 1 :]),
    }
    for name, delta in zip(
        ("hk", "ratio", "storage"), d.properties(z) - d.truth, strict=True
    ):
        row[f"{name}_median_abs_pct"] = 100 * np.median(abs(np.expm1(delta)))
    return h, row


def checkpoint(times, cap):
    eligible = np.flatnonzero(times <= cap)
    if not len(eligible):
        raise ValueError("No accepted adjoint step within budget")
    return eligible[-1]


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), int(sys.argv[2]))
