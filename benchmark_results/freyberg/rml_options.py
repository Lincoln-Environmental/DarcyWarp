"""Exploratory early stopping and hindcast interval rescaling."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.design import HDS, Design, heads
from freyberg.rml_confirm import FRESH, PILOT, selection
from freyberg.rml_report import OUT
from freyberg.rml_score import DENSITIES, score


def width_factor(sample, truth):
    """Use only supplied hindcast heads, with a common multiplier per density."""
    mean = sample.mean(axis=0)
    lower, upper = np.quantile(sample, [0.1, 0.9], axis=0)
    side = np.where(truth < mean, mean - lower, upper - mean)
    if np.any(side <= 0):
        raise ValueError("Ensemble mean outside central interval")
    return np.quantile(np.abs(truth - mean) / side, 0.8)


def calibration(sample, truth, ix):
    return width_factor(sample[:, [2, 4, 5]][:, :, ix], truth[[2, 4, 5]][:, ix])


def interval(sample, truth):
    lo, hi = np.quantile(sample, [0.1, 0.9], axis=0)
    penalty = 10 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
    return {
        "width80_mm": 1000 * np.mean(hi - lo),
        "coverage80_pct": 100 * np.mean((lo <= truth) & (truth <= hi)),
        "interval_score_mm": 1000 * np.mean(hi - lo + penalty),
    }


def monthly(rows, p, method, x, truth):
    for month in range(7, 25):
        y = x[:, month - 7]
        obs = truth[month]
        rows.append(
            {
                "percent": p,
                "month": month,
                "method": method,
                "rmse_mm": 1000 * np.sqrt(np.mean((y.mean(axis=0) - obs) ** 2)),
                **interval(y, obs),
            }
        )


def plot_months(table):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.8))
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.065, right=0.98, wspace=0.23)
    for ax, p in zip(axes, DENSITIES, strict=True):
        ax.axhline(80, color="#495368", ls="--", lw=1.2)
        for method, color in [
            ("3 steps", "#ba501c"),
            ("8 steps", "#00716d"),
            ("8 steps + partial scaling", "#5450a2"),
        ]:
            sub = table[(table.percent == p) & (table.method == method)]
            ax.plot(
                sub.month,
                sub.coverage80_pct,
                marker="o",
                lw=1.9,
                ms=3,
                color=color,
                label=method,
            )
        ax.set_ylim(0, 102)
        ax.set_title(f"{p}% of active cells sampled", loc="left", pad=10, fontsize=11)
        ax.set_xticks([7, 10, 13, 16, 19, 22, 24])
        ax.set_xlabel("Model month")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.91,
        "Freyberg   /   Heads inside the central 80% interval (%)",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.82,
        "Dashed line marks nominal coverage. Partial scaling uses extra simulated heads in months 2, 4 and 5.",
        fontsize=10,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(OUT / "coverage.png", dpi=165)
    plt.close(fig)


def run():
    d = Design("model")
    ref = heads("model/" + HDS)[:, d.active]
    k, _ = selection()
    archive = {}
    rows = []
    periods = []
    OUT.mkdir(exist_ok=True)
    for phase, ids in [("pilot", PILOT), ("confirmation", FRESH)]:
        for p in DENSITIES:
            for step in (3, 4, k):
                row, z, sim = score(d, p, ids, step)
                row.update(
                    phase=phase,
                    adjustment="none",
                    scale=1.0,
                    **interval(sim[:, 7:], ref[7:]),
                )
                rows.append(row)
                if phase == "confirmation":
                    monthly(periods, p, f"{step} steps", sim[:, 7:], ref)
                if phase == "confirmation" and step in (3, 4):
                    key = f"step{step}_{p}"
                    archive[key] = z
                    archive[key + "_mean"] = sim.mean(axis=0)
                    archive[key + "_bounds"] = np.quantile(sim, [0.1, 0.9], axis=0)
                if step != k:
                    continue
                scale = calibration(sim, ref, d.select(p))
                x = sim[:, 7:]
                mean = x.mean(axis=0)
                for name, factor in [("full", scale), ("partial", np.sqrt(scale))]:
                    adjusted = mean + factor * (x - mean)
                    if phase == "confirmation":
                        monthly(
                            periods, p, f"{step} steps + {name} scaling", adjusted, ref
                        )
                    n = len(x)
                    ranks = 2 * np.arange(n) + 1 - n
                    pair = ranks @ np.sort(adjusted, axis=0).mean(axis=(1, 2)) / n**2
                    crps = 1000 * (np.mean(abs(adjusted - ref[7:])) - pair)
                    rows.append(
                        {
                            "phase": phase,
                            "percent": p,
                            "step": k,
                            "adjustment": name,
                            "scale": factor,
                            "members": n,
                            "future_mm": row["future_mm"],
                            "future_crps_mm": crps,
                            **interval(adjusted, ref[7:]),
                        }
                    )
    pd.DataFrame(rows).to_csv(OUT / "options.csv", index=False, float_format="%.10g")
    np.savez_compressed(OUT / "early.npz", **archive)
    periods = pd.DataFrame(periods)
    periods.to_csv(OUT / "options_monthly.csv", index=False, float_format="%.10g")
    plot_months(periods)


if __name__ == "__main__":
    run()
