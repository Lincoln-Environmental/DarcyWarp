"""Audit the minimum training-objective IES checkpoint without using holdouts for selection."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from freyberg.design import HDS, heads
from freyberg.rml_options import interval
from freyberg.score import pest, predict
from freyberg.validation import scores
from freyberg.workflow import design


def audit(n, p, *, step=None):
    root = Path(f"dw{n}_{p}")
    info = json.loads((root / "budget.json").read_text())
    phi = pd.read_csv(root / "case.phi.meas.csv")
    phi = phi[phi.iteration <= info["iteration"]]
    filename = "common.csv" if step is not None else "best.csv"
    if step is None:
        step = int(phi.loc[phi["mean"].idxmin(), "iteration"])
    assert 0 <= step <= info["iteration"]
    if step == info["iteration"]:
        row = pd.read_csv(root / "score.csv").iloc[0].to_dict()
    else:
        d = design(n)
        ref = heads(Path("model") / HDS)[:, d.active]
        z, _count, _ = pest(d, p, root, step)
        d.folder = root / "best_eval"
        shutil.copytree("model", d.folder, dirs_exist_ok=True)
        fields, sim = predict(d, z)
        row = scores(d, ref, fields, sim, p)
        row.update(interval(sim[:, 7:], ref[7:]))
    result = {
        key: row[key]
        for key in [
            "percent",
            "train_mm",
            "future_mm",
            "future_crps_mm",
            "coverage80_pct",
            "width80_mm",
            "interval_score_mm",
        ]
    }
    result.update(
        ies_members=n,
        selected=step,
        final=info["iteration"],
        mean_phi=phi.loc[phi.iteration == step, "mean"].item(),
        final_phi=phi["mean"].iloc[-1],
    )
    pd.DataFrame([result]).to_csv(root / filename, index=False)
    print(result, flush=True)


if __name__ == "__main__":
    audit(int(sys.argv[1]), int(sys.argv[2]))
