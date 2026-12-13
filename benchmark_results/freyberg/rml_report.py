"""Summaries of pilot optimization and paired out-of-sample RML forecasts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.design import HDS, Design, heads
from freyberg.rml_confirm import FRESH, PILOT, selection
from freyberg.rml_score import DENSITIES, STEPS, score

OUT = Path("rml_results")


def chart(frame):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.8))
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.065, right=0.98, wspace=0.28)
    for ax, key, title in zip(
        axes,
        ["future_mm", "coverage80_pct", "future_crps_mm"],
        ["Forecast RMSE (mm)", "Central 80% coverage (%)", "Forecast CRPS (mm)"],
        strict=True,
    ):
        for method, color, label in [
            ("Laplace", "#bb5521", "Rank-160 Laplace"),
            ("RML", "#00716d", "Adjoint RML"),
        ]:
            rows = frame[frame.method == method]
            ax.plot(range(3), rows[key], label=label, marker="o", color=color, lw=2.4)
        if key == "coverage80_pct":
            ax.axhline(80, color="#495368", ls="--", lw=1.4)
            ax.set_ylim(0, 100)
        if key == "future_mm":
            ax.plot(
                range(3),
                rows.center_mm,
                color="#495368",
                label="Single fitted model",
                ls=":",
                marker="s",
            )
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(3), ["10%", "25%", "50%"])
        ax.set_xlabel("Active cells sampled")
        ax.set_title(title, loc="left", pad=11, fontsize=11)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.91,
        "Freyberg   /   Nonlinear recalibration of Laplace draws",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.82,
        "32 paired draws per density, evaluated in MODFLOW 6 over months 7–24. Dashed line marks nominal coverage.",
        fontsize=10,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(OUT / "forecast.png", dpi=165)
    plt.close(fig)


def run():
    from freyberg.sketch import ROOT

    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    k, gain = selection()
    OUT.mkdir(exist_ok=True)
    rows, pilot, monthly, history, split = [], [], [], [], []
    archive = {}
    for j, p in enumerate(DENSITIES):
        with np.load(ROOT / "fits.npz") as a:
            center = a[f"adj_fixed_{p}_heads"]
        for i in (*PILOT, *FRESH):
            with np.load(f"fit_{p}_{i}.npz") as a:
                for step, (cost, cpu, evals) in enumerate(
                    zip(a["cost"], a["cpu"], a["evals"], strict=True)
                ):
                    history.append(
                        {
                            "percent": p,
                            "member": i,
                            "phase": "pilot" if i in PILOT else "confirmation",
                            "step": step,
                            "cost": cost,
                            "cpu": cpu,
                            "evaluations": evals,
                        }
                    )
        for step in STEPS:
            row, _, _ = score(d, p, PILOT, step)
            row["median_fraction"] = gain[j, step]
            pilot.append(row)
        for step, method in [(0, "Laplace"), (k, "RML")]:
            row, z, sim = score(d, p, FRESH, step)
            mean = sim.mean(axis=0)
            lo, hi = np.quantile(sim, [0.1, 0.9], axis=0)
            row.update(
                method=method,
                center_mm=1000 * np.sqrt(np.mean((center[7:] - ref[7:]) ** 2)),
            )
            rows.append(row)
            key = f"{method}_{p}"
            archive[key] = z
            archive[key + "_mean"] = mean
            archive[key + "_bounds"] = np.stack([lo, hi])
            for month in range(7, 25):
                monthly.append(
                    {
                        "percent": p,
                        "method": method,
                        "month": month,
                        "rmse_mm": 1000
                        * np.sqrt(np.mean((mean[month] - ref[month]) ** 2)),
                        "coverage80_pct": 100
                        * np.mean(
                            (lo[month] <= ref[month]) & (ref[month] <= hi[month])
                        ),
                        "width80_mm": 1000 * np.mean(hi[month] - lo[month]),
                    }
                )
            for part, ids in enumerate((FRESH[:16], FRESH[16:])):
                sample = sim[part * 16 : (part + 1) * 16, 7:]
                lower, upper = np.quantile(sample, [0.1, 0.9], axis=0)
                split.append(
                    {
                        "percent": p,
                        "method": method,
                        "first_member": ids[0],
                        "rmse_mm": 1000
                        * np.sqrt(np.mean((sample.mean(axis=0) - ref[7:]) ** 2)),
                        "coverage80_pct": 100
                        * np.mean((lower <= ref[7:]) & (ref[7:] <= upper)),
                    }
                )
    for name, table in [
        ("scores", rows),
        ("pilot", pilot),
        ("monthly", monthly),
        ("fits", history),
        ("split", split),
    ]:
        pd.DataFrame(table).to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.10g"
        )
    np.savez_compressed(OUT / "paired.npz", **archive)
    chart(pd.DataFrame(rows))


if __name__ == "__main__":
    run()
