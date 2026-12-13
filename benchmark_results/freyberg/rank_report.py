"""Assemble the randomized Laplace scores, SVD factors and nonlinear head summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.sketch import RANKS, ROOT


def run():
    out = Path("randomized")
    out.mkdir(exist_ok=True)
    truth = np.load(ROOT.parent / "results" / "ensembles.npz")["reference_heads"][7:]
    fits = np.load(ROOT / "fits.npz")
    rows = []
    archive = {}
    for p in (10, 25, 50):
        with np.load(f"verified{p}.npz") as a:
            for key in ("basis", "s", "probes"):
                archive[f"{key}{p}"] = a[key]
        for k in RANKS:
            key = f"{p}_{k}"
            rows.append(pd.read_csv(f"rank{key}.csv"))
            with np.load(f"rank{key}.npz") as a:
                archive[f"mean{key}"] = a["mean"]
                archive[f"q{key}"] = a["quantiles"]
                # Diagnostic only. Keep interval widths but remove the ensemble mean shift.
                center = fits[f"adj_fixed_{p}_heads"][7:]
                lo, hi = a["quantiles"][:, 7:] - a["mean"][7:] + center
                rows[-1]["recentered_diagnostic_pct"] = 100 * np.mean(
                    (lo <= truth) & (truth <= hi)
                )
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(out / "scores.csv", index=False, float_format="%.10g")
    np.savez_compressed(out / "posterior.npz", **archive)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.065, right=0.98, wspace=0.28)
    for ax, key, title in zip(
        axes,
        ["future_mm", "coverage80_pct", "width80_mm"],
        ["Forecast RMSE (mm)", "Central 80% coverage (%)", "Mean interval width (mm)"],
        strict=True,
    ):
        for k, color in zip(RANKS, ["#bb5521", "#006c6b"], strict=True):
            data = frame[frame["rank"] == k]
            ax.plot(range(3), data[key], marker="o", lw=2.3, c=color, label=f"Rank {k}")
        if key == "future_mm":
            ax.plot(
                range(3),
                data.center_mm,
                ls=":",
                marker="s",
                color="#495368",
                label="Single fitted model",
            )
        if key == "coverage80_pct":
            ax.axhline(80, color="#495368", ls="--", lw=1.4)
            ax.set_ylim(0, 105)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(3), ["10%", "25%", "50%"])
        ax.set_xlabel("Active cells sampled")
        ax.set_title(title, loc="left", pad=11, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065,
        0.91,
        "Freyberg   /   Randomized Laplace uncertainty",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.065,
        0.82,
        "100 draws per case, scored on native MODFLOW 6 heads for months 7–24. Dashed line marks nominal coverage.",
        fontsize=10,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.savefig(out / "forecast.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    run()
