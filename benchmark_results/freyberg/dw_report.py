"""Score one adjoint trajectory at fixed, predeclared CPU checkpoints."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.design import DENSITIES, HDS, Design, heads
from freyberg.dw_score import checkpoint, point


def compare(p):
    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    d.folder = Path(f"scoring{p}")
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    rows, archive, history = [], {}, []
    targets = {"fixed": 200.0}
    for n in (32, 100):
        root = Path(f"dw{n}_{p}")
        if not (root / "score.csv").exists():
            continue
        info = json.loads((root / "budget.json").read_text())
        key = f"ies{n}"
        targets[key] = info["cpu"]
        row = pd.read_csv(root / "score.csv").iloc[0].to_dict()
        assert row["percent"] == p and row["members"] == n and row["iterations"] >= 1
        row.update(
            comparison=key,
            spent=info["spent"],
            attempted_runs=info["runs"],
            stop=info["reason"],
        )
        rows.append(row)
        with np.load(root / "validated.npz") as a:
            archive[f"{key}_{p}"] = a["z"]
            archive[f"{key}_{p}_heads"] = a["mean"]
        phi = pd.read_csv(root / "case.phi.actual.csv")
        for r in phi.itertuples(index=False):
            if r.iteration <= info["iteration"]:
                history.append(
                    {
                        "percent": p,
                        "members": n,
                        "update": r.iteration,
                        "runs": r.total_runs,
                        "cpu": info["times"][r.total_runs // n - 1],
                        "mean_phi": r.mean,
                    }
                )
    with np.load(f"single{p}.npz") as a:
        trace = pd.DataFrame(
            {
                "percent": p,
                "step": np.arange(1, len(a["cpu"]) + 1),
                "cpu": a["cpu"],
                "evaluations": a["evals"],
                "objective": a["cost"],
            }
        )
        for key, cap in targets.items():
            i = checkpoint(a["cpu"], cap)
            z = a["z"][i]
            h, metrics = point(d, ref, p, z)
            archive[f"adj_{key}_{p}"] = z
            archive[f"adj_{key}_{p}_heads"] = h
            rows.append(
                {
                    "method": "adjoint",
                    "comparison": key,
                    "members": 1,
                    "cpu": a["cpu"][i],
                    "iterations": i + 1,
                    "evaluations": a["evals"][i],
                    "objective": a["cost"][i],
                    "stop": str(a["status"])
                    if i == len(a["cpu"]) - 1
                    else "checkpoint",
                    **metrics,
                }
            )
    return rows, archive, trace, history


def chart(frame, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.07, right=0.98, wspace=0.18)
    for ax, n in zip(axes, (32, 100), strict=True):
        f = frame[frame.comparison == f"ies{n}"]
        x = np.arange(len(DENSITIES))
        for method, label, color, marker in [
            ("adjoint", "Single adjoint", "#00716d", "s"),
            ("ies", "Localized IES", "#ba501c", "o"),
        ]:
            ax.plot(
                x,
                f.loc[f.method == method, "future_mm"],
                label=label,
                color=color,
                lw=2.3,
                marker=marker,
                ms=5,
            )
        ax.set_xticks(x, [f"{p}%" for p in DENSITIES])
        ax.set_xlabel("Active cells sampled", labelpad=8)
        ax.set_title(f"{n} IES members", loc="left", fontsize=12, pad=9)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    ymax = 1.08 * frame.future_mm.max()
    for ax in axes:
        ax.set_ylim(0, ymax)
    fig.text(
        0.07,
        0.91,
        "Freyberg   /   Forecast RMSE in millimetres",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.07,
        0.825,
        "Both methods calibrated in DarcyWarp. Each adjoint checkpoint uses the corresponding IES CPU budget.",
        fontsize=10.5,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.savefig(out / "forecast.png", dpi=165)
    plt.close(fig)


def run():
    out = Path("dw_results")
    out.mkdir(exist_ok=True)
    rows, archive, traces, history = [], {}, [], []
    for p in DENSITIES:
        data, z, trace, updates = compare(p)
        assert len(data) == 5
        rows.extend(data)
        archive.update(z)
        traces.append(trace)
        history.extend(updates)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "scores.csv", index=False, float_format="%.9g")
    pd.concat(traces).to_csv(out / "trajectory.csv", index=False, float_format="%.9g")
    pd.DataFrame(history).to_csv(
        out / "ies_history.csv", index=False, float_format="%.9g"
    )
    np.savez_compressed(out / "fits.npz", **archive)
    chart(frame, out)


if __name__ == "__main__":
    run()
