"""Summarize matched calibration costs and independent native MF6 validation."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.budget import N
from freyberg.design import DENSITIES, HDS, MEMBERS, MONTHS, Design, heads
from freyberg.validation import scores


def chart(frame, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.subplots_adjust(top=0.72, bottom=0.23, left=0.065, right=0.98, wspace=0.27)
    x = np.arange(len(DENSITIES))
    for ax, key, title in zip(
        axes,
        ["future_mm", "future_crps_mm", "coverage80_pct"],
        [
            "Forecast RMSE (mm)",
            "Forecast CRPS (mm)",
            "Central 80% interval coverage (%)",
        ],
        strict=True,
    ):
        for name, method, color in [
            ("DarcyWarp · 8 fits", "adjoint", "#00716d"),
            ("PEST++ IES · 100 members", "ies", "#ba501c"),
        ]:
            ax.plot(
                x,
                frame.loc[frame.method == method, key],
                label=name,
                color=color,
                lw=2.3,
                marker="o",
                ms=5,
            )
        if key == "coverage80_pct":
            ax.axhline(80, color="#727886", ls="--", lw=1.5)
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(x, [f"{p}%" for p in DENSITIES])
        ax.set_xlabel("Active cells sampled", labelpad=8)
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.91,
        "Freyberg   /   Forecasts under matched calibration budgets",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.83,
        "Native MODFLOW 6 heads in months 7–24. The dashed line in the right panel marks nominal coverage.",
        fontsize=11,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.savefig(out / "forecast.png", dpi=165)
    plt.close(fig)


def check_replay(d, p, root, info, z, sim):
    checks = {}
    # PEST's CSV parameter and head outputs have limited precision.
    ix = d.select(p)
    cols = [f"h{i}" for i in range(len(ix) * len(MONTHS))]
    expected = pd.read_csv(root / f"case.{info['iteration']}.obs.csv", index_col=0).loc[
        list(range(N)), cols
    ]
    diff = sim[:, MONTHS][:, :, ix].reshape(N, -1) - expected.to_numpy()
    checks["max_replay_difference_mm"] = 1000 * np.max(abs(diff))
    checks["replay_rmse_mm"] = 1000 * np.sqrt(np.mean(diff**2))
    checks["over_0.2_mm"] = np.count_nonzero(abs(diff) >= 0.0002)
    # Repeat the worst member using the same exported parameters and
    # the calibration time grid, isolating the effect of truncation.
    worst = np.argmax(abs(diff).max(axis=1))
    short = Design("model")
    short.folder = Path(f"replay{p}")
    shutil.copytree("model", short.folder, dirs_exist_ok=True)
    shutil.copyfile(root / "freyberg6.tdis", short.folder / "freyberg6.tdis")
    np.testing.assert_array_equal(short.forward(z[worst], periods=7), sim[worst, :7])
    checks["replayed_member"] = worst
    if checks["replay_rmse_mm"] > 0.1 or np.max(abs(diff)) > 0.0005:
        raise ValueError(f"Check PEST CSV replay for {p}%")
    return checks


def run():
    out = Path("matched_results")
    out.mkdir(exist_ok=True)
    d = Design("model", N)
    ref = heads(Path("model") / HDS)[:, d.active]
    rows, history, fits, budgets = [], [], [], []
    archive = {}
    for p in DENSITIES:
        root = Path(f"big{p}")
        info = json.loads((root / "budget.json").read_text())
        budgets.append({k: v for k, v in info.items() if k != "times"})
        phi = pd.read_csv(root / "case.phi.actual.csv")
        for row in phi.itertuples(index=False):
            if row.iteration > info["iteration"]:
                break
            history.append(
                {
                    "percent": p,
                    "iteration": row.iteration,
                    "runs": row.total_runs,
                    "cpu": info["times"][row.total_runs // N - 1],
                    "mean_actual_phi": row.mean,
                }
            )
        for i in range(MEMBERS):
            with np.load(f"adj_{p}_{i}.npz") as a:
                fits.append(
                    {
                        "percent": p,
                        "member": i,
                        "iterations": int(a["nit"]),
                        "evaluations": int(a["nfev"]),
                        "cpu": float(a["cpu"]),
                        "initial_data_cost": a["trace"][0],
                        "final_data_cost": a["trace"][-1],
                        "status": str(a["status"]),
                    }
                )
        group = fits[-MEMBERS:]
        for method, size in [
            ("prior100", N),
            ("prior8", MEMBERS),
            ("ies", N),
            ("adjoint", MEMBERS),
        ]:
            prior = method.startswith("prior")
            key = "prior0" if prior else f"{method}{p}"
            with np.load(f"{key}.npz") as a:
                z, fields, sim = a["z"][:size], a["fields"][:size], a["sim"][:size]
            if prior:
                np.testing.assert_array_equal(z, d.prior[:size])
            else:
                archive[key] = z
            if method == "ies":
                budgets[-1].update(check_replay(d, p, root, info, z, sim))
            metrics = scores(d, ref, fields, sim, p)
            if method == "adjoint":
                cost = sum(r["cpu"] for r in group)
                evaluations = sum(r["evaluations"] for r in group)
            else:
                cost = 0 if prior else info["cpu"]
                evaluations = 0 if prior else info["used"]
            rows.append(
                dict(
                    method=method,
                    members=size,
                    cpu=cost,
                    evaluations=evaluations,
                    **metrics,
                )
            )
    frame = pd.DataFrame(rows)
    for name, data in [
        ("scores", frame),
        ("ies_history", history),
        ("adjoint_fits", fits),
        ("budgets", budgets),
    ]:
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False, float_format="%.9g")
    np.savez_compressed(out / "ensembles.npz", **archive)
    chart(frame, out)


if __name__ == "__main__":
    run()
