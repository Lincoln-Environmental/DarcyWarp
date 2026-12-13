"""Validate saved adjoint and new IES fields on the same independent MF6 model."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import HDS, MONTHS, heads
from freyberg.local_report import verify
from freyberg.rank_test import contract, cpu
from freyberg.rml import inputs
from freyberg.rml_options import calibration, interval
from freyberg.score import pest, predict, rmse
from freyberg.sketch import ROOT
from freyberg.validation import scores
from freyberg.workflow import costs, design


def check_prior(d, p):
    center, s, basis = inputs(p)
    with np.load(ROOT / "rml" / "paired.npz") as f:
        np.testing.assert_allclose(
            center + contract(d.prior, s, basis), f[f"Laplace_{p}"], atol=1e-12
        )


def evaluate(n, p, *, ies_cap=None):
    is_rml = n == 0
    d = design(n or 32)
    ref = heads(Path("model") / HDS)[:, d.active]
    ix = d.select(p)
    root = Path(f"rml_{p}" if is_rml else f"dw{n}_{p}")
    checks = {}
    if n != 100 and ies_cap is None:
        check_prior(d, p)
    if is_rml:
        root.mkdir(exist_ok=True)
        with np.load(ROOT / "rml" / "paired.npz") as a:
            z = a[f"RML_{p}"]
    else:
        info = json.loads((root / "budget.json").read_text())
        it = info["iteration"]
        cap = sum(costs(p).values()) if ies_cap is None else ies_cap
        assert it > 0 and info["cpu"] <= cap
        checks.update(verify(d, p, root))
        z, count, _ = pest(d, p, root, it)
        assert count == info["used"]
    d.folder = Path(f"eval_{n}_{p}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    start = cpu()
    fields, sim = predict(d, z)
    elapsed = cpu() - start
    if is_rml:
        with np.load(ROOT / "rml" / "paired.npz") as a:
            diff = sim.mean(axis=0) - a[f"RML_{p}_mean"]
            np.testing.assert_allclose(
                np.quantile(sim, [0.1, 0.9], axis=0),
                a[f"RML_{p}_bounds"],
                rtol=0,
                atol=1e-7,
            )
    else:
        cols = [f"h{i}" for i in range(len(ix) * len(MONTHS))]
        expected = pd.read_csv(root / f"case.{it}.obs.csv", index_col=0).loc[
            list(range(n)), cols
        ]
        diff = sim[:, MONTHS][:, :, ix].reshape(n, -1) - expected.to_numpy()
    checks.update(
        replay_rmse_mm=1000 * rmse(diff), max_difference_mm=1000 * abs(diff).max()
    )
    assert checks["replay_rmse_mm"] < 0.1 and checks["max_difference_mm"] < 0.5
    save_scores(
        root, d, p, ref, fields, sim, z, elapsed, "RML" if is_rml else f"IES{n}", checks
    )


def save_scores(root, d, p, ref, fields, sim, z, elapsed, method, checks):
    np.savez_compressed(root / "replay.npz", z=z, sim=sim)
    row = scores(d, ref, fields, sim, p)
    row.update(interval(sim[:, 7:], ref[7:]))
    row.update(
        method=method,
        members=len(z),
        forecast_cpu=elapsed,
        **checks,
    )
    pd.DataFrame([row]).to_csv(root / "score.csv", index=False)
    print(
        p,
        method,
        row["future_mm"],
        row["coverage80_pct"],
        row["future_crps_mm"],
        flush=True,
    )


def spread(sim, ref, ix):
    # Same optional extra data for each method. The primary result is unscaled.
    factor = np.sqrt(calibration(sim, ref, ix))
    mean = sim.mean(axis=0)
    return mean + factor * (sim - mean), factor


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), int(sys.argv[2]))
