"""Figures from the archived assessment results only."""

from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures import BLUE, DARK, ORANGE, SLATE, TEAL, name, plt

OUT = Path("results/assessment")
PALE = "#d5e8f6"
MINT = "#73c5bb"
GRID = "#d9e3ea"


def read(key):
    return pd.read_csv(OUT / f"{key}.csv")


def finish(fig, key):
    fig.savefig(
        OUT / f"{key}.png",
        dpi=165,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.20,
    )
    plt.close(fig)


def decorate(ax):
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.7, color=GRID)
    ax.tick_params(axis="both", length=0, pad=6, labelsize=9)


def headline(fig, title, subtitle):
    fig.text(
        0.08, 0.968, title, fontsize=17, weight="bold", ha="left", va="top", color=DARK
    )
    fig.text(0.08, 0.905, subtitle, fontsize=10, ha="left", va="top", color=SLATE)


def hydrographs():
    table = read("predictions")
    table = table[table.scenario == "hybrid_forcing"]
    residual = read("residual_predictions")
    residual = residual[residual.scenario == "combined"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.975, top=0.79, bottom=0.13, hspace=0.47)
    headline(
        fig,
        "Hāwea groundwater levels after calibration",
        "The three bores with complete readings in the first year  ·  Weekly mean elevation in metres",
    )
    for ax, site in zip(axes, ["h_g40_0367", "h_g40_0415", "h_g40_0416"], strict=True):
        a = table[table.site == site]
        r = residual[residual.site == site]
        t = pd.to_datetime(a.week_ending)
        decorate(ax)
        ax.axvspan(t.iloc[51], t.iloc[77], color="#f6f4ee", zorder=-2)
        ax.axvspan(t.iloc[77], t.iloc[-1], color="#eee7d9", zorder=-2)
        ax.fill_between(t, r.model_low80, r.model_high80, color=PALE)
        ax.fill_between(t, a.model_low80, a.model_high80, color=MINT)
        ax.plot(t, a["mean"], color=TEAL, lw=1.6)
        ax.scatter(
            t, a.measured, s=11, color=DARK, zorder=3, edgecolor="white", lw=0.25
        )
        ax.axvline(t.iloc[51], color=SLATE, ls="--", lw=1)
        ax.axvline(t.iloc[77], color=SLATE, ls=":", lw=1)
        ax.set_title(name(site), fontsize=11, pad=6)
        ax.set_xlim(t.iloc[0], t.iloc[-1])
        ax.yaxis.get_major_locator().set_params(nbins=4)
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    handles = [
        Line2D([], [], marker="o", ms=5, color=DARK, ls="", label="Observed"),
        Line2D([], [], color=TEAL, lw=2, label="Hybrid mean"),
        Patch(fc=MINT, label="Parameters and inputs, central 80%"),
        Patch(fc=PALE, label="With resampled errors, central 80%"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.074, 0.887),
        frameon=False,
        ncol=4,
        columnspacing=1.9,
        fontsize=9,
    )
    fig.text(
        0.08,
        0.025,
        "Dashed line  ·  Partial input substitutions begin after 26 June 2021.     Dotted line  ·  All inputs repeat after 25 December.",
        fontsize=9,
        color=SLATE,
    )
    finish(fig, "later_levels")


def coverage():
    t = read("scores")
    t = t[(t.period == "complete") & (t.site == "all")]
    m = read("marginal_scores")
    m = m[m.site == "all"].set_index("method")

    def item(k, interval="model"):
        return t[(t.scenario == k) & (t.interval == interval)].iloc[0]

    records = [
        item("laplace"),
        item("hybrid"),
        item("hybrid_forcing"),
        item("hybrid_forcing", "observation"),
        m.loc["hybrid128"],
        m.loc["hybrid24"],
        m.loc["ies16"],
        m.loc["global16"],
    ]
    labels = [
        "Bounded Laplace",
        "Hybrid parameters",
        "Hybrid + input shifts",
        "Add calibration σ",
        "Hybrid, 128",
        "Hybrid, 24",
        "Local ES-MDA, 16",
        "Global ES-MDA, 16",
    ]
    positions = [0, 1, 2, 3, 5, 6, 7, 8]
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 6.3), gridspec_kw={"width_ratios": [1.2, 1.0, 0.85]}
    )
    fig.subplots_adjust(top=0.78, bottom=0.14, left=0.26, right=0.975, wspace=0.32)
    fig.text(
        0.065,
        0.97,
        "How well do the intervals predict later groundwater levels?",
        fontsize=16,
        weight="bold",
        va="top",
    )
    fig.text(
        0.065,
        0.89,
        "187 later readings across five bores  ·  52 weeks of reconstructed inputs  ·  Central 80% intervals",
        fontsize=10,
        color=SLATE,
        va="top",
    )
    for ax, key, title in zip(
        axes,
        ["coverage80", "width_m", "crps_m"],
        ["Coverage", "Mean width (m)", "CRPS (m)"],
        strict=True,
    ):
        vals = np.array([s[key] for s in records])
        ax.grid(False)
        scale = 1.07 if key == "coverage80" else max(vals) * 1.29
        for j, (i, x) in enumerate(zip(positions, vals, strict=True)):
            col = [SLATE, BLUE, BLUE, BLUE, TEAL, TEAL, TEAL, TEAL][j]
            ax.barh(i, x, height=0.42, color=col, alpha=0.88)
            inside = key == "coverage80" and 0.50 < x < 0.80
            ax.text(
                x + scale * (-0.02 if inside else 0.02),
                i,
                f"{x:.0%}" if key == "coverage80" else f"{x:.3f}",
                va="center",
                ha="right" if inside else "left",
                fontsize=9,
                color="white" if inside else DARK,
            )
        if key == "coverage80":
            ax.axvline(0.8, color=ORANGE, lw=1.3, ls="--")
        ax.set_title(title, fontsize=11)
        ax.set_yticks(positions, labels if key == "coverage80" else [""] * len(labels))
        ax.set_xticks([])
        ax.set_xlim(0, scale * 1.08)
        ax.set_ylim(8.55, -0.55)
        if key == "coverage80":
            ax.text(
                -0.03,
                4,
                "With past errors",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=10,
                color=TEAL,
                weight="bold",
            )
        ax.axhline(4, color=GRID, lw=1)
        ax.tick_params(length=0, labelsize=10, pad=10)
    fig.text(
        0.065,
        0.078,
        "The orange line marks 80% coverage. Lower CRPS indicates better probabilistic predictions.",
        color=SLATE,
        fontsize=9,
    )
    fig.text(
        0.065,
        0.03,
        "Top rows use 128 draws. Bottom rows add historical errors to parameter and input uncertainty in each ensemble.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "reliability")


def impacts():
    with np.load(OUT / "paired.npz") as f:
        stream = f["net_stream"]
        draw = f["drawdown"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.7), sharex=True)
    fig.subplots_adjust(top=0.735, left=0.09, right=0.97, bottom=0.136, hspace=0.45)
    headline(
        fig,
        "A year of 20% higher pumping requests",
        "128 paired hybrid simulations  ·  Reconstructed inputs followed by partial and full historical substitutions",
    )
    x = np.arange(1, 87)
    for ax, v, head in zip(
        axes,
        [stream, draw[:, :, 2] * 1000],
        ["Reduction in net discharge to streams (L/s)", "Drawdown at G40/0367 (mm)"],
        strict=True,
    ):
        decorate(ax)
        lo, md, hi = np.quantile(v, [0.1, 0.5, 0.9], axis=0)
        ax.axvspan(52.5, 86, color="#f4f1ea", zorder=-2)
        ax.fill_between(x, lo, hi, color=PALE)
        ax.plot(x, md, lw=2, color=BLUE)
        ax.axvline(52.5, color=ORANGE, ls="--", lw=1.2)
        ax.axhline(0, color=SLATE, lw=0.7)
        ax.set_xlim(1, 86)
        ax.set_xticks([1, 13, 26, 39, 52, 65, 78, 86])
        ax.set_title(head, pad=9, fontsize=11)
    axes[-1].set_xlabel("Week from 28 June 2020", labelpad=9)
    handles = [
        Line2D([], [], color=BLUE, lw=2, label="Median"),
        Patch(fc=PALE, label="Central 80% with input uncertainty"),
        Line2D(
            [], [], color=ORANGE, lw=1.2, ls="--", label="Pumping returns to baseline"
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        bbox_to_anchor=(0.078, 0.872),
        fontsize=9,
        loc="upper left",
        frameon=False,
    )
    fig.text(
        0.09,
        0.018,
        "Each member uses its own baseline. The shaded recovery period spans the last 34 weeks.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "response")


def convergence():
    t = read("convergence")
    t = t[t.output == "levels"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8))
    fig.subplots_adjust(top=0.71, bottom=0.23, left=0.08, right=0.97, wspace=0.34)
    headline(
        fig,
        "What changes as the ensemble grows?",
        "Non-overlapping batches of each size  ·  Parameters and inputs  ·  All sizes use the same 128 draws",
    )
    for ax, key, title in zip(
        axes,
        ["coverage80", "stream_q90", "subspace3_alignment"],
        [
            "Coverage of readings (%)",
            "Stream loss, 90th percentile (L/s)",
            "Agreement of first three head modes",
        ],
        strict=True,
    ):
        decorate(ax)
        for j, (n, b) in enumerate(t.groupby("members")):
            y = b[key].values * (100 if key == "coverage80" else 1)
            delta = np.linspace(-0.16, 0.16, len(b)) if len(b) > 1 else np.zeros(1)
            ax.scatter(j + delta, y, color=BLUE, s=24, zorder=3)
            ax.plot(
                [j - 0.2, j + 0.2], [np.median(y)] * 2, color=ORANGE, lw=1.8, zorder=4
            )
        ax.set_xticks(range(4), ["16", "32", "64", "128"])
        ax.set_title(title, fontsize=10, pad=10)
        ax.set_xlim(-0.4, 3.4)
        if key == "subspace3_alignment":
            ax.set_ylim(0, 1.05)
        ax.set_xlabel("Members per batch", labelpad=7)
    fig.text(
        0.08,
        0.075,
        "Points show non-overlapping batches at each size. Orange marks the median. Agreement is the mean squared cosine",
        fontsize=9,
        color=SLATE,
    )
    fig.text(
        0.08,
        0.03,
        "of the angles to the full 128-member subspace. Stream loss uses the first-year mean under 20% higher requests.",
        fontsize=9,
        color=SLATE,
    )
    finish(fig, "stability")


if __name__ == "__main__":
    hydrographs()
    coverage()
    impacts()
    convergence()
