"""Hāwea figures from published tables alone."""

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from blank_compare import SELECTED, STYLE
from blank_run import OUT
from figures import BLUE, DARK, SLATE, TEAL, name, plt
from joint_run import SITES

MODELS = [
    ("standard", "50% recharge floor", TEAL),
    ("relaxed", "25% recharge floor", BLUE),
]
GRID = "#dae4eb"


def finish(fig, key):
    fig.savefig(
        OUT / (key + ".png"),
        dpi=155,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(length=0, pad=5, labelsize=9)


def title(fig, heading, sub):
    fig.text(0.065, 0.97, heading, fontsize=17, weight="bold", va="top")
    fig.text(0.065, 0.893, sub, fontsize=10, color=SLATE, va="top")


def convergence():
    t = pd.read_csv(OUT / "trials.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 5.1))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.23, top=0.68, wspace=0.32)
    title(
        fig,
        "How much of the starting error did the adjoint remove?",
        "Hāwea, five-year fit   ·   Each point shows an accepted weekly model   ·   All parameters start at their uncalibrated values",
    )
    for ax, key, label in zip(
        axes,
        ["phi", "regular_rmse", "recharge"],
        ["Weighted data error, φ", "Monitoring RMSE (m)", "Recharge (% of source)"],
        strict=True,
    ):
        axes_style(ax)
        for use, legend, col in MODELS:
            a = t[(t.case == use) & t.accepted]
            ax.plot(
                a.step,
                a[key] * (100 if key == "recharge" else 1),
                "-o",
                lw=2,
                ms=4.6,
                color=col,
                label=legend,
            )
        if key != "recharge":
            ax.set_yscale("log")
            x = (
                [10, 30, 100, 300, 1000, 3000]
                if key == "phi"
                else [0.2, 0.3, 0.5, 1, 2, 4, 7]
            )
            ax.set_yticks(x, [str(v) for v in x])
            ax.tick_params(which="minor", length=0)
        else:
            ax.set_ylim(18, 108)
            ax.set_yticks([25, 50, 75, 100])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_xlabel("Accepted updates", labelpad=7)
        ax.set_title(label, fontsize=11, pad=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.835),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.065,
        0.04,
        "The first two vertical axes use logarithmic scales. The report gives the separate 1,807-step verification scores.",
        fontsize=9,
        color=SLATE,
    )
    finish(fig, "convergence")


def maps(multistart=False):
    frame = pd.read_csv(OUT / "cells.csv.gz")
    original = pd.read_csv("results/joint/cells.csv.gz")
    np.testing.assert_array_equal(
        frame[["layer", "row", "column"]], original[["k", "i", "j"]]
    )
    frame["ref"] = original.K_original
    items = [("ref", "ORC reference")]
    if multistart:
        if "hk_rank3" not in frame:
            return
        comparison = pd.read_csv(OUT / "comparison.csv").set_index("model")
        items.append(("hk_standard", "Uniform start"))
        items.extend(
            (f"hk_{tag}", f"Draw {int(comparison.loc[tag, 'draw']):02d}")
            for tag in ("rank1", "rank2", "rank3")
        )
        heading = "How closely do the calibrated conductivity fields agree?"
        note = "The original ORC field and four independent calibrations   ·   Identical pilot locations and zone masks   ·   Recharge floor of 50%"
    else:
        items.extend(
            [
                ("hk_start", "Starting model"),
                ("hk_standard", "50% recharge floor"),
                ("hk_relaxed", "25% recharge floor"),
            ]
        )
        heading = "Conductivity from a uniform start"
        note = "An identical 10 m/day starting value in every active cell   ·   Same pilot locations, terrace boundary and moraine masks"
    fig, axes = plt.subplots(2, len(items), figsize=(2.8 * len(items), 8.3))
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.825, bottom=0.138, wspace=0.015, hspace=0.04
    )
    fig.text(
        0.061,
        0.973,
        heading,
        fontsize=17,
        va="top",
        weight="bold",
    )
    fig.text(
        0.061,
        0.916,
        note,
        fontsize=10,
        color=SLATE,
    )
    for layer in range(2):
        f = frame[frame.layer == layer]
        for ax, (key, label) in zip(
            axes[layer],
            items,
            strict=True,
        ):
            field = np.full((235, 170), np.nan)
            field[f.row, f.column] = f[key]
            ax.grid(False)
            im = ax.imshow(
                field,
                cmap="viridis",
                interpolation="none",
                norm=LogNorm(vmin=0.01, vmax=1000),
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if layer == 0:
                ax.set_title(label, fontsize=11, pad=10, loc="center")
            if ax == axes[layer, 0]:
                ax.set_ylabel(
                    ["Upper layer", "Middle layer"][layer], labelpad=10, weight="bold"
                )
    cbar = fig.colorbar(
        im,
        cax=fig.add_axes([0.22, 0.079, 0.6, 0.019]),
        orientation="horizontal",
        extend="both",
    )
    cbar.set_ticks(
        [0.01, 0.1, 1, 10, 100, 1000], labels=["0.01", "0.1", "1", "10", "100", "1,000"]
    )
    cbar.set_label("Isotropic hydraulic conductivity (m/day)", labelpad=6)
    finish(fig, "selected_fields" if multistart else "fields")


def later(multistart=False):
    t = pd.read_csv(OUT / "later_predictions.csv", parse_dates=["week_ending"])
    if multistart:
        if "rank3" not in set(t.model):
            return
        comparison = pd.read_csv(OUT / "comparison.csv").set_index("model")
        labels = ["Uniform start"] + [
            f"Draw {int(comparison.loc[tag, 'draw']):02d}" for tag in SELECTED[1:]
        ]
        curves = list(zip(SELECTED, labels, STYLE, strict=True))
        heading = "Which starting values predict the following year best?"
    else:
        curves = [("baseline", "Original parameters in DW", SLATE), *MODELS]
        heading = "Groundwater levels in the first year after calibration"
    fig, axes = plt.subplots(5, 1, figsize=(11.2, 9.5), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.974, top=0.838, bottom=0.115, hspace=0.55)
    fig.text(
        0.061,
        0.979,
        heading,
        fontsize=17,
        va="top",
        weight="bold",
    )
    fig.text(
        0.061,
        0.932,
        "Weekly mean head elevation in metres   ·   187 later readings at five bores   ·   Same reconstructed inputs for each model",
        fontsize=10,
        color=SLATE,
    )
    for ax, site in zip(axes, SITES, strict=True):
        axes_style(ax)
        a = t[t.site == site]
        for key, label, col in curves:
            f = a[a.model == key].sort_values("week_ending")
            ax.plot(
                f.week_ending,
                f.predicted,
                color=col,
                lw=1.7,
                ls="--" if key == curves[0][0] else "-",
                label=label,
            )
        ok = f.measured.notna()
        ax.scatter(
            f.week_ending[ok],
            f.measured[ok],
            s=11,
            color=DARK,
            label="Measured",
            zorder=5,
        )
        ax.set_xlim(f.week_ending.min(), f.week_ending.max())
        ax.set_title(name(site), loc="left", fontsize=10, pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=len(curves) + 1,
        loc="upper left",
        bbox_to_anchor=(0.049, 0.895),
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.061,
        0.038,
        "Only weeks with all seven daily measurements are shown as observations. The first two sites have fewer readings.",
        fontsize=9,
        color=SLATE,
    )
    finish(fig, "selected_later" if multistart else "later")


if __name__ == "__main__":
    convergence()
    maps()
    maps(multistart=True)
    later()
    later(multistart=True)
