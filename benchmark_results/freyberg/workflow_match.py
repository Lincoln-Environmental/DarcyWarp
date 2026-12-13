"""Sensitivity to unused IES budget using earlier common RML steps."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.design import HDS, heads
from freyberg.rank_test import cpu
from freyberg.rml_confirm import FRESH
from freyberg.rml_options import interval
from freyberg.score import predict
from freyberg.sketch import ROOT
from freyberg.validation import scores
from freyberg.workflow import costs, design


def trajectory(p):
    curve = pd.read_csv(ROOT / "rml" / "fits.csv").query(
        "percent==@p and phase=='confirmation'"
    )
    expense = curve.pivot(index="member", columns="step", values="cpu")
    assert list(expense.index) == list(FRESH) and not expense.isna().any().any()
    totals = expense.sum(axis=0)
    totals.loc[0] = 0
    parts = costs(p)
    np.testing.assert_allclose(totals.iloc[-1], parts["rml_cpu"])
    return totals + parts["map_cpu"] + parts["sketch_cpu"]


def match(p, n, source, curve=None):
    target = json.loads(Path(f"dw{n}_{p}/budget.json").read_text())["cpu"]
    if curve is None:
        curve = trajectory(p)
    affordable = curve[curve <= target + 1e-6]
    if affordable.empty:
        print("IES terminated before the shared RML setup cost", flush=True)
        return
    step = int(affordable.index[-1])
    out = Path(f"match{n}_{p}")
    out.mkdir(exist_ok=True)
    if source is not None:
        z = []
        for i in FRESH:
            with np.load(source / f"fit_{p}_{i}.npz") as a:
                z.append(a["z"][step])
        z = np.stack(z)
    elif step == 0:
        z = np.load(ROOT / "rml" / "paired.npz")[f"Laplace_{p}"]
    elif step == 8:
        z = np.load(ROOT / "rml" / "paired.npz")[f"RML_{p}"]
    elif step in (3, 4):
        z = np.load(ROOT / "rml" / "early.npz")[f"step{step}_{p}"]
    else:
        saved = ROOT / "workflow"
        rows = pd.read_csv(saved / "matched.csv")
        same = rows.query("percent == @p and step == @step")
        if same.empty:
            raise ValueError(
                "Supply the RML trajectory directory to score an unarchived step"
            )
        key = f"IES{int(same.iloc[0].ies_members)}_{p}_z"
        with np.load(saved / "matched.npz") as archive:
            z = archive[key]
    d = design(32)
    ref = heads(Path("model") / HDS)[:, d.active]
    d.folder = out / "eval"
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    start = cpu()
    fields, sim = predict(d, z)
    elapsed = cpu() - start
    row = scores(d, ref, fields, sim, p)
    row.update(interval(sim[:, 7:], ref[7:]))
    row.update(
        ies_members=n,
        ies_cpu=target,
        step=step,
        workflow_cpu=curve.loc[step],
        forecast_cpu=elapsed,
    )
    pd.DataFrame([row]).to_csv(out / "score.csv", index=False)
    np.savez_compressed(
        out / "fit.npz",
        z=z,
        mean=sim.mean(axis=0),
        bounds=np.quantile(sim, [0.1, 0.9], axis=0),
    )
    print(p, n, step, row["future_mm"], flush=True)


if __name__ == "__main__":
    match(
        int(sys.argv[1]),
        int(sys.argv[2]),
        Path(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None,
    )
