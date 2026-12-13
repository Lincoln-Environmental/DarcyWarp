"""Independent 52-week rollout from the original DW period-130 state."""

from pathlib import Path

import numpy as np
import pandas as pd

from linearize import evaluate
from windows import Trial


def rollout():
    trial = Trial("temporal")
    model = trial.model
    a = model.model.active
    path = Path("results/temporal")
    init = model.model.initial.copy()
    init[a] = np.load("dw_output/p130.npy")
    obs = pd.read_csv("heads.csv")
    t = (
        obs[(obs.group.isin(["h_hf", "h_hf_riv"])) & obs.nper.between(131, 182)]
        .sort_values(["nper", "site"])
        .copy()
    )
    z = np.load(path / "controls.npy")
    y, wet, d = evaluate(model, trial.B @ z, t, 131, 182, initial=init)
    if not wet.all():
        raise ValueError("Dry forecast")
    assert len(d) == 52 * 7
    ids = np.full(a.shape, -1)
    ids[a] = np.arange(a.sum())
    outputs = np.array([np.load(f"dw_output/p{p:03}.npy") for p in range(131, 183)])
    t["prior"] = outputs[t.nper - 131, ids[tuple(t[["k", "i", "j"]].values.T)]]
    t["fitted"] = y
    t["weeks"] = t.nper - 130
    t["subset"] = np.where(
        t.site.isin(trial.t[trial.t.split == "fit"].site), "seen_wells", "new_wells"
    )
    t.to_csv(path / "rollout.csv", index=False, float_format="%.10g")
    pd.DataFrame(d).to_csv(
        path / "rollout_balance.csv", index=False, float_format="%.10g"
    )
    scores = []
    for name, s in [("all", t)] + list(t.groupby("subset")) + list(t.groupby("site")):
        row = {"subset": name, "n": len(s)}
        for v in ("prior", "fitted"):
            r = s[v] - s.measured
            row[v + "_rmse_m"] = np.sqrt(np.mean(r * r))
            row[v + "_bias_m"] = np.mean(r)
        scores.append(row)
    scores = pd.DataFrame(scores)
    print(scores)
    scores.to_csv(path / "rollout_scores.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    rollout()
