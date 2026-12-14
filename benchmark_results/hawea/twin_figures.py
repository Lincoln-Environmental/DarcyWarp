"""Hāwea uncertainty and forecast comparison from the released tables."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from figures import BLUE, DARK, ORANGE, SLATE, TEAL, name, plt
from joint_run import SITES
from twin_sensitivity import OUT

PALE = "#c9e4ed"
MID = "#72b9c8"
GRID = "#dbe6eb"
COLOURS = {"14": BLUE, "34": ORANGE, "both": TEAL}
LABELS = {"14": "Draw 14", "34": "Draw 34", "both": "Equal mix"}


def finish(fig, tag):
    fig.savefig(
        OUT / (tag + ".png"),
        dpi=165,
        bbox_inches="tight",
        pad_inches=0.2,
        facecolor="white",
    )
    plt.close(fig)


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, pad=5)


def dates(ax, labels):
    ax.set_xlim(0, 51)
    ax.set_xticks(
        [0, 13, 26, 39, 51],
        ["Jul 2020", "Oct", "Jan 2021", "Apr", "Jun"] if labels else [""] * 5,
    )


def title(fig, heading, subtitle, height):
    fig.text(0.045, 0.97, heading, fontsize=17, weight="bold", va="top")
    fig.text(0.045, height, subtitle, fontsize=10, color=SLATE, va="top")


def heads():
    table = pd.read_csv(OUT / "weekly_heads.csv")
    scores = pd.read_csv(OUT / "scores.csv")
    fig, axes = plt.subplots(
        5, 2, figsize=(11.8, 9.4), gridspec_kw={"width_ratios": [2.1, 1]}
    )
    fig.subplots_adjust(
        left=0.085, right=0.96, top=0.788, bottom=0.092, hspace=0.57, wspace=0.26
    )
    title(
        fig,
        "Hāwea   /   How often did the prediction ranges capture later levels?",
        "Five monitoring bores   ·   52 weeks after calibration   ·   Equal weights for the two starting fields",
        0.925,
    )
    legend = [
        Line2D([], [], marker="o", ls="", color=DARK, label="Observed", markersize=4),
        Line2D([], [], color=TEAL, label="Mean"),
        Patch(color=MID, label="Parameters + inputs"),
        Patch(color=PALE, label="Also including historical residuals"),
    ]
    fig.legend(
        handles=legend,
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.037, 0.907),
        fontsize=9.5,
    )
    fig.text(0.085, 0.813, "Weekly water level (m)", weight="bold", fontsize=11)
    fig.text(0.69, 0.813, "Inside central 80% range", weight="bold", fontsize=11)
    x = np.arange(52)
    for i, site in enumerate(SITES):
        ax, b = axes[i]
        sub = table[(table.group == "both") & (table.site == site)]
        rows = scores[(scores.group == "both") & (scores.site == site)].set_index(
            "source"
        )
        style(ax)
        style(b, "x")
        for key, color in [("residuals", PALE), ("inputs", MID)]:
            a = sub[sub.source == key].sort_values("week_ending")
            ax.fill_between(x, a.low80.to_numpy(), a.high80.to_numpy(), fc=color, lw=0)
        ax.plot(x, a["mean"], color=TEAL, lw=1.7)
        ax.scatter(x, a.measured, s=12, c=DARK, zorder=5, lw=0)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.set_title(
            f"{name(site)}    ·    {a.measured.count()} readings", fontsize=9.5, pad=3
        )
        dates(ax, i == 4)
        order = ["parameters", "inputs", "residuals"]
        for pos, key, colour in zip([2, 1, 0], order, [SLATE, MID, PALE], strict=True):
            val = rows.loc[key, "coverage80"] * 100
            b.barh(pos, val, color=colour, height=0.56)
            b.text(val + 1.5, pos, f"{val:.0f}%", va="center", fontsize=9, color=DARK)
        b.set_yticks([2, 1, 0], ["Parameters", "+ Inputs", "+ Residuals"])
        b.axvline(80, ls=(0, (2, 2)), lw=1.2, color=ORANGE)
        b.set_xticks([0, 40, 80], ["0%", "40%", "80%"] if i == 4 else [""] * 3)
        b.set_xlim(0, 119)
    fig.text(
        0.045,
        0.024,
        "The dotted line marks 80% coverage. Errors from 138 complete calibration weeks widen individual level ranges only.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "heads")


def impacts():
    table = pd.read_csv(OUT / "impacts.csv")
    samples = pd.read_csv(OUT / "member_impacts.csv")
    series = pd.read_csv(OUT / "weekly_impacts.csv")
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6.7), gridspec_kw={"height_ratios": [0.88, 1]}
    )
    fig.subplots_adjust(
        left=0.085, right=0.978, top=0.735, bottom=0.14, hspace=0.52, wspace=0.27
    )
    title(
        fig,
        "Hāwea   /   Increasing requested pumping by 20%",
        "Matched runs use the same starting heads and the same uncertain inputs. Each dot represents one simulated year.",
        0.91,
    )
    fig.legend(
        handles=[
            Line2D([], [], lw=3, color=c, label=LABELS[k]) for k, c in COLOURS.items()
        ]
        + [Patch(color=PALE, label="Equal mix, 10th–90th percentiles by week")],
        loc="upper left",
        bbox_to_anchor=(0.038, 0.873),
        frameon=False,
        ncol=4,
        fontsize=9.5,
    )
    targets = [
        (
            "mean_depletion_lps",
            "depletion_lps",
            "Stream depletion",
            "Annual mean (L/s)",
        ),
        (
            "peak_h_g40_0367_mm",
            "h_g40_0367_mm",
            "Drawdown at G40/0367",
            "Peak week (mm)",
        ),
        (
            "peak_h_g40_0415_mm",
            "h_g40_0415_mm",
            "Drawdown at G40/0415",
            "Peak week (mm)",
        ),
    ]
    for col, (metric, weekly, label, unit) in enumerate(targets):
        ax, b = axes[:, col]
        style(ax, "x")
        style(b)
        ax.set_title(label, fontsize=11, pad=10)
        ax.set_xlabel(unit, fontsize=9, labelpad=6)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for row, (key, c) in enumerate(COLOURS.items()):
            r = table[
                (table.source == "inputs")
                & (table.group == key)
                & (table.metric == metric)
            ].iloc[0]
            y = 2 - row
            if key != "both":
                v = samples.loc[
                    (samples.source == "inputs") & (samples.draw == int(key)), metric
                ].to_numpy()
                ax.scatter(
                    v,
                    y + 0.17 + 0.21 * np.mod(np.arange(len(v)) * 0.61803, 1),
                    zorder=4,
                    color=c,
                    alpha=0.64,
                    s=12,
                    lw=0,
                )
            ax.plot([r.q10, r.q90], [y] * 2, lw=4, solid_capstyle="round", color=c)
            ax.scatter(
                r["median"],
                y,
                marker="D",
                s=44,
                edgecolor="white",
                lw=0.9,
                zorder=5,
                color=c,
            )
            s = series[
                (series.source == "inputs")
                & (series.group == key)
                & (series.metric == weekly)
            ].sort_values("week_ending")
            if key == "both":
                b.fill_between(
                    np.arange(52),
                    s.q10.to_numpy(),
                    s.q90.to_numpy(),
                    color=PALE,
                    lw=0,
                    zorder=1,
                )
            b.plot(
                np.arange(52),
                s["median"],
                color=c,
                lw=1.8 if key == "both" else 1.3,
                zorder=3,
            )
        ax.set_ylim(-0.32, 2.55)
        ax.set_yticks([2, 1, 0], list(LABELS.values()) if col == 0 else [""] * 3)
        b.set_title(
            "Weekly medians (" + ("L/s" if col == 0 else "mm") + ")", fontsize=10
        )
        b.yaxis.set_major_locator(MaxNLocator(5))
        dates(b, True)
    fig.text(
        0.045,
        0.028,
        "Above, diamonds show medians and bars span the middle 80% of annual results. The peak week can differ between members.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "pumping")


def calibration():
    m = pd.read_csv(OUT / "members.csv")
    s = pd.read_csv(OUT / "spectrum.csv")
    v = pd.read_csv(OUT / "variance.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 4.85), gridspec_kw={"width_ratios": [0.96, 1, 1.1]}
    )
    fig.subplots_adjust(left=0.071, right=0.975, top=0.725, bottom=0.218, wspace=0.39)
    title(
        fig,
        "Hāwea   /   What drives the spread in the ensemble?",
        "The starting field, the random perturbations and the common input scenarios all affect year-ahead predictions.",
        0.884,
    )
    a, b, c = axes
    style(a)
    for j, (key, tone) in enumerate(list(COLOURS.items())[:2]):
        x = m[m.draw == int(key)]
        for row in x.itertuples():
            a.plot(
                [j * 2, j * 2 + 1],
                [row.initial_phi, row.phi],
                color=tone,
                alpha=0.36,
                lw=0.9,
            )
        a.plot(
            [j * 2, j * 2 + 1],
            [x.initial_phi.median(), x.phi.median()],
            color=tone,
            marker="o",
            lw=2.6,
            markersize=5,
        )
        a.text(
            (0.25, 0.75)[j],
            0.99,
            LABELS[key],
            color=tone,
            weight="bold",
            ha="center",
            va="top",
            transform=a.transAxes,
            fontsize=10,
        )
    a.set_ylim(top=a.get_ylim()[1] + 0.22 * np.ptp(a.get_ylim()))
    a.set_xticks([0, 1, 2, 3], ["First", "Kept", "First", "Kept"])
    a.set_xlim(-0.48, 3.48)
    a.set_title("Calibration objective, φ", fontsize=10.5)
    a.set_xlabel("Nonlinear trial", fontsize=9)
    style(b, "x")
    b.set_title("Share from starting field", fontsize=10.5)
    labels = ["all", *SITES]
    for j, (key, tone, label) in enumerate(
        [("parameters", SLATE, "Fixed inputs"), ("inputs", TEAL, "Varied inputs")]
    ):
        values = (
            v.loc[v.source == key].set_index("site").loc[labels, "between_fraction"]
        )
        b.barh(
            np.arange(6)[::-1] + (0.17 if j == 0 else -0.17),
            100 * values,
            color=tone,
            height=0.29,
            label=label,
        )
    b.set_yticks(np.arange(6)[::-1], ["All"] + [i[-4:] for i in SITES])
    b.set_xlim(0, 100)
    b.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    b.legend(
        frameon=False,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.08),
        fontsize=8,
        handlelength=1,
    )
    style(c)
    c.set_title("Variance captured by EOFs", fontsize=10.5)
    for key, tone, label in [
        ("heads", DARK, "Levels"),
        ("drawdown", ORANGE, "Drawdown"),
        ("depletion", TEAL, "Stream depletion"),
    ]:
        x = s[(s.output == key) & (s["mode"] <= 10)]
        c.plot(
            x["mode"],
            100 * x.cumulative,
            color=tone,
            marker="o",
            ms=3.8,
            lw=1.7,
            label=label,
        )
    c.set_ylim(0, 104)
    c.set_xticks([1, 2, 4, 6, 8, 10])
    c.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    c.set_xlabel("Number of modes", fontsize=9)
    c.legend(loc="lower right", frameon=False, fontsize=8)
    fig.text(
        0.045,
        0.022,
        "Bold lines at left show medians. The centre panel uses level variance at the 187 observed site-weeks. EOFs use all 52 weeks with varied inputs.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "diagnostics")


def conductivity():
    from matplotlib.colors import LogNorm, Normalize

    grid = pd.read_csv(OUT / "conductivity.csv.gz")
    grid = grid[grid.layer == 0]
    wells = pd.read_csv("heads.csv").drop_duplicates("site").set_index("site")
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 6.95))
    fig.subplots_adjust(left=0.028, right=0.99, top=0.78, bottom=0.205, wspace=0.03)
    title(
        fig,
        "Hāwea   /   How much do the inferred aquifer properties differ?",
        "Upper layer   ·   The two monitoring bores highlighted here have different responses to increased pumping.",
        0.913,
    )
    panel = [
        ("hk_14", "Draw 14   ·   Median HK"),
        ("hk_34", "Draw 34   ·   Median HK"),
        ("between_fraction", "Share of log HK variance\nfrom the starting field"),
    ]
    for j, (ax, (key, label)) in enumerate(zip(axes, panel, strict=True)):
        field = np.full((grid.row.max() + 1, grid.column.max() + 1), np.nan)
        field[grid.row, grid.column] = grid[key]
        im = ax.imshow(
            field,
            cmap="viridis" if j < 2 else "cividis",
            norm=LogNorm(0.1, 1000) if j < 2 else Normalize(0, 1),
            interpolation="none",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, loc="center", fontsize=11, pad=9)
        for site in [SITES[3], SITES[2]]:
            x, y = wells.loc[site, ["j", "i"]]
            value = field[y, x]
            text = f"{value:.0f} m/day" if j < 2 else f"{value:.0%}"
            ax.scatter(
                [x],
                [y],
                s=39,
                marker="o",
                facecolor=ORANGE,
                edgecolor="white",
                lw=1.5,
                zorder=4,
            )
            ax.annotate(
                name(site) + "\n" + text,
                (x, y),
                xytext=(x - 24, y + 4),
                ha="right",
                va="center",
                fontsize=8,
                color=DARK,
                bbox={
                    "boxstyle": "round,pad=.35",
                    "facecolor": "white",
                    "alpha": 0.97,
                    "edgecolor": "none",
                },
                arrowprops={"arrowstyle": "-", "color": "white", "lw": 1.1},
                zorder=3,
            )
        if j == 0:
            ax.plot([8, 28], [161, 161], lw=2.5, color=DARK)
            ax.text(18, 158, "2 km", ha="center", color=DARK, fontsize=8)
        if j == 1:
            c = fig.colorbar(
                im,
                cax=fig.add_axes([0.13, 0.161, 0.41, 0.018]),
                orientation="horizontal",
                extend="max",
            )
            c.set_ticks(
                [0.1, 1, 10, 100, 1000], labels=["0.1", "1", "10", "100", "1,000"]
            )
            c.set_label("Hydraulic conductivity (m/day)", fontsize=9)
        if j == 2:
            c = fig.colorbar(
                im,
                cax=fig.add_axes([0.72, 0.161, 0.229, 0.018]),
                orientation="horizontal",
            )
            c.set_ticks(
                [0, 0.25, 0.5, 0.75, 1], labels=["0%", "25%", "50%", "75%", "100%"]
            )
            c.set_label("Between-field share", fontsize=9)
    fig.text(
        0.045,
        0.025,
        "Each cell spans 100 m. White areas are outside the active grid. Conductivity at one cell alone cannot explain a bore’s response.",
        fontsize=9,
        color=SLATE,
    )
    finish(fig, "conductivity")


if __name__ == "__main__":
    heads()
    impacts()
    calibration()
    conductivity()
