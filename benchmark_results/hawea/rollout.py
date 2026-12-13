"""Continuous 52-week forecast from DW period 130 or 182."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from linearize import evaluate
from windows import Trial


def rollout(half=False, year=1):
    if year not in (1, 2):
        raise ValueError("Expected year 1 or 2")
    start = 131 + 52 * (year - 1)
    end = start + 51
    trial = Trial("temporal")
    model = trial.model
    a = model.model.active
    path = Path("results/temporal")
    init = model.model.initial.copy()
    init[a] = np.load(f"dw_output/p{start - 1:03}.npy")
    obs = pd.read_csv("heads.csv")
    t = (
        obs[(obs.group.isin(["h_hf", "h_hf_riv"])) & obs.nper.between(start, end)]
        .sort_values(["nper", "site"])
        .copy()
    )
    z = np.load(path / "controls.npy")
    # Retrospective sensitivity to damping in log conductivity.
    label = "half" if half else "fitted"
    stem = "rollout_half" if half else "rollout"
    if year == 2:
        stem += "_year2"
    if half:
        z *= 0.5
    y, wet, d = evaluate(model, trial.B @ z, t, start, end, initial=init)
    if not wet.all():
        raise ValueError("Dry forecast")
    assert len(d) == 52 * 7
    ids = np.full(a.shape, -1)
    ids[a] = np.arange(a.sum())
    outputs = np.array(
        [np.load(f"dw_output/p{p:03}.npy") for p in range(start, end + 1)]
    )
    t["prior"] = outputs[t.nper - start, ids[tuple(t[["k", "i", "j"]].values.T)]]
    t[label] = y
    t["weeks"] = t.nper - (start - 1)
    t["subset"] = np.where(
        t.site.isin(trial.t[trial.t.split == "fit"].site), "seen_wells", "new_wells"
    )
    t.to_csv(path / f"{stem}.csv", index=False, float_format="%.10g")
    pd.DataFrame(d).to_csv(
        path / f"{stem}_balance.csv", index=False, float_format="%.10g"
    )
    scores = []
    for name, s in [("all", t)] + list(t.groupby("subset")) + list(t.groupby("site")):
        row = {"subset": name, "n": len(s)}
        for v in ("prior", label):
            r = s[v] - s.measured
            row[v + "_rmse_m"] = np.sqrt(np.mean(r * r))
            row[v + "_bias_m"] = np.mean(r)
        scores.append(row)
    scores = pd.DataFrame(scores)
    print(scores)
    scores.to_csv(path / f"{stem}_scores.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--half", action="store_true", help="apply half of the log K change"
    )
    parser.add_argument("--year", type=int, choices=[1, 2], default=1)
    rollout(**vars(parser.parse_args()))
