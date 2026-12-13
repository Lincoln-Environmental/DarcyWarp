"""Replay frozen cell fields and inferred stresses in native MF6."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from freyberg.adjoint import REGIONAL, Inverse
from freyberg.design import MONTHS
from freyberg.dw_score import checkpoint
from freyberg.local_report import verify
from freyberg.rank_test import cpu
from freyberg.rml_options import interval
from freyberg.score import metrics, pest, rmse
from freyberg.single import run
from freyberg.sketch import ROOT
from freyberg.stress import Native, data, prior
from freyberg.validation import scores


def load(name, d, p, y):
    checks = {}
    if name == "fixed":
        ix = d.select(p)
        if np.load("data.npz")["seed"] == 0:
            with np.load(ROOT / "sparse" / "posterior.npz") as a:
                np.testing.assert_array_equal(ix, a[f"ix{p}"])
                z = a[f"center{p}"]
            steps = pd.read_csv(ROOT / "sparse" / "steps.csv")
            checks.update(cpu=steps[steps.percent == p].map_cpu.iloc[0])
        else:
            run(p, limit=200, targets=(ix, y))
            with np.load(f"single{p}.npz") as a:
                i = checkpoint(a["cpu"], 200.0)
                z = a["z"][i]
                checks.update(steps=i + 1, cpu=float(a["cpu"][i]))
        return z[None], Inverse().solve(z)[MONTHS][:, ix][None], checks
    if name == "ies":
        folder = Path(f"dw100_{p}")
        checks.update(verify(d, p, folder))
        info = json.loads((folder / "budget.json").read_text())
        step = info["iteration"]
        z, count, _ = pest(d, p, folder, step, observations=y)
        if count != info["used"] or step < 1:
            raise ValueError("Incomplete IES ensemble")
        obs = pd.read_csv(folder / f"case.{step}.obs.csv", index_col=0)
        pred = obs.loc[list(range(100)), [f"h{i}" for i in range(y.size)]].to_numpy()
        checks.update(cpu=info["cpu"], steps=step)
        return z, pred.reshape(100, *y.shape), checks
    if name in ("rml", "capped"):
        with np.load("linear.npz") as a:
            cost = float(a["cpu"])
        rows = []
        z = []
        pred = []
        for i in range(32):
            with np.load(f"rml{i}.npz") as a:
                rows.append(
                    {
                        key: a[key].item()
                        for key in [
                            "cpu",
                            "cost",
                            "initial",
                            "rejected",
                            "nfev",
                            "nit",
                            "status",
                            "gradient",
                        ]
                    }
                )
                z.append(a["z"])
                pred.append(a["sim"])
        table = pd.DataFrame(rows)
        if (table.cost > table.initial).any():
            raise ValueError("Optimization increased the objective")
        if name == "capped":
            # Keep the longest affordable prefix in seed order, with no
            # dependence on validation heads or calibration objectives.
            budget = pd.read_csv("ies_score.csv")["cpu"].item()
            count = int(np.sum(cost + table.cpu.cumsum() <= budget))
            if count < 2:
                raise ValueError("Insufficient IES budget to form an ensemble")
            table = table.iloc[:count]
            z, pred = z[:count], pred[:count]
        else:
            table.to_csv("members.csv", index_label="member")
        checks.update(
            cpu=cost + table.cpu.sum(),
            setup_cpu=cost,
            steps=8,
            rejected=table.rejected.sum(),
        )
        return np.stack(z), np.stack(pred), checks
    with np.load(f"{name}.npz") as a:
        checks.update(
            cpu=float(a["cpu"]),
            steps=int(a["nit"]),
            rejected=int(a["rejected"]),
            status=str(a["status"]),
        )
        return a["z"][None], a["sim"][None], checks


def replay(name):
    p, ix, y = data()
    d = prior(ix)
    z, pred, checks = load(name, d, p, y)
    if not np.isfinite(z).all() or abs(z).max() > 6:
        raise ArithmeticError("Parameter bounds")
    native = Native(f"eval_{name}")
    t = cpu()
    sim, fields = map(np.stack, zip(*(native.solve(x) for x in z), strict=True))
    elapsed = cpu() - t
    residual = 1000 * (sim[:, MONTHS][:, :, ix] - pred)
    if not np.isfinite(residual).all() or abs(residual).max() > 0.5:
        raise ArithmeticError(f"MF6 replay discrepancy {abs(residual).max()} mm")
    with np.load("truth.npz") as a:
        ref = a["reference"]
        d.truth = a["fields"]
        recharge = float(a["recharge"])
    if len(z) > 1:
        row = scores(d, ref, fields, sim, p)
        row.update(interval(sim[:, 7:], ref[7:]))
    else:
        row = metrics(d, ref, fields, sim, p)
        row = {
            k: v
            for k, v in row.items()
            if "coverage" not in k and "crps" not in k and "sd_mm" not in k
        }
    assumed = (
        np.exp(REGIONAL[3] * z[:, -1]) if z.shape[1] == 3 * d.n + 4 else np.ones(len(z))
    )
    row.update(
        method=name,
        members=len(z),
        recharge=recharge,
        estimate=assumed.mean(),
        replay_max_mm=abs(residual).max(),
        replay_rmse_mm=rmse(residual),
        observed_mm=1000 * rmse(sim.mean(axis=0)[MONTHS][:, ix] - y),
        forecast_cpu=elapsed,
        **checks,
    )
    np.savez_compressed(
        f"{name}_forecast.npz",
        z=z,
        mean=sim.mean(axis=0),
        bounds=np.quantile(sim, [0.1, 0.9], axis=0),
    )
    pd.DataFrame([row]).to_csv(f"{name}_score.csv", index=False)
    print(
        name,
        p,
        row["future_mm"],
        row.get("coverage80_pct"),
        row["estimate"],
        row["cpu"],
        flush=True,
    )


if __name__ == "__main__":
    for method in sys.argv[1:]:
        replay(method)
