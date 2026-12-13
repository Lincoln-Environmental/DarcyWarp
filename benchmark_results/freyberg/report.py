"""Publish deterministic summaries and a compact archive of fitted latent fields."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freyberg.design import DENSITIES, HDS, MEMBERS, Design, heads


def chart(scores, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    fig.subplots_adjust(top=0.72, bottom=0.23, left=0.065, right=0.98, wspace=0.28)
    palette = {"adjoint": "#006e73", "ies": "#b1541c", "prior": "#6d7683"}
    labels = {"adjoint": "DarcyWarp adjoint", "ies": "PEST++ IES", "prior": "Prior"}
    for ax, (key, title) in zip(
        axes,
        [
            ("future_mm", "Forecast RMSE (mm)"),
            ("future_crps_mm", "Forecast CRPS (mm)"),
            ("future_range_coverage_pct", "Truth inside ensemble range (%)"),
        ],
        strict=True,
    ):
        for method, color in palette.items():
            rows = scores[scores.method == method].sort_values("percent")
            prior = method == "prior"
            ax.plot(
                np.arange(6),
                rows[key],
                label=labels[method],
                c=color,
                lw=1.7 if prior else 2.3,
                ls="--" if prior else "-",
                marker=None if prior else "o",
                ms=5,
            )
        ax.set_xticks(np.arange(6), [f"{p}%" for p in DENSITIES])
        ax.set_xlabel("Active cells sampled", labelpad=8)
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.065, 0.91, "Freyberg   /   Predicting months 7–24", fontsize=17, weight="bold"
    )
    fig.text(
        0.065,
        0.835,
        "Calibrated at months 1, 3 and 6 with the same eight starting fields.",
        fontsize=11,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.975),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.065,
        0.045,
        "Lower errors and CRPS are better. Range coverage uses the eight-member minimum and maximum, with no nominal confidence level.",
        fontsize=10,
    )
    fig.savefig(out / "forecast.png", dpi=160)
    plt.close(fig)


def run():
    out = Path("scoring")
    scores = pd.read_csv(out / "scores.csv")
    if len(scores) != 3 * len(DENSITIES):
        raise ValueError("Finish all fits and rerun score")
    d = Design("model")
    ref = heads(Path("model") / HDS)[:, d.active]
    archive = {
        "prior": d.prior,
        "cell_indices": np.argwhere(d.active),
        "cell_permutation": d.order,
        "truth_log": d.truth,
        "reference_heads": ref,
    }
    hist = []
    diagnostics = []
    for row in scores.itertuples():
        p = row.percent
        if row.method == "prior" and p != 1:
            continue
        key = "prior" if row.method == "prior" else f"{row.method}{p}"
        with np.load(out / f"{key}.npz") as f:
            archive[key] = f["z"]
            sim = f["sim"]
        for t in range(len(ref)):
            delta = sim[:, t] - ref[t]
            hist.append(
                [
                    key,
                    t,
                    1000 * np.sqrt(np.mean(delta.mean(axis=0) ** 2)),
                    1000 * delta.std(axis=0, ddof=1).mean(),
                    100 * np.mean((delta.min(axis=0) <= 0) & (delta.max(axis=0) >= 0)),
                ]
            )
        if row.method == "adjoint":
            for i in range(MEMBERS):
                with np.load(f"adj_{p}_{i}.npz") as f:
                    diagnostics.append(
                        [
                            p,
                            i,
                            int(f["nit"]),
                            int(f["nfev"]),
                            str(f["status"]),
                            float(f["seconds"]),
                            *f["trace"][[0, -1]],
                        ]
                    )
    np.savez_compressed(out / "ensembles.npz", **archive)
    pd.DataFrame(
        hist, columns=["case", "month", "rmse_mm", "mean_sd_mm", "range_coverage_pct"]
    ).to_csv(out / "monthly.csv", index=False, float_format="%.8g")
    pd.DataFrame(
        diagnostics,
        columns=[
            "percent",
            "member",
            "iterations",
            "evaluations",
            "status",
            "seconds",
            "first_data_cost",
            "last_data_cost",
        ],
    ).to_csv(out / "fits.csv", index=False)
    chart(scores, out)


if __name__ == "__main__":
    run()
