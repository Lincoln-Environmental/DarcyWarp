"""Draw all Hāwea joint diagnostics directly from the shared result tables."""

import numpy as np
import pandas as pd

from figures import BLUE, DARK, ORANGE, SLATE, TEAL, name, plt
from joint_adjoint import RESULT
from joint_run import SITES

GRID = "#e1eaf0"
LIGHT = "#c0e4dd"
FAINT = "#e5eef6"


def read(key):
    return pd.read_csv(RESULT / (key + ".csv"))


def finish(fig, key):
    fig.savefig(RESULT / (key + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def headline(fig, title, sub):
    fig.text(0.035, 0.925, title, fontsize=18, fontweight=650)
    fig.text(0.035, 0.867, sub, color=SLATE, fontsize=10.3)


def calibration():
    s = read("scores").set_index("subset").loc[SITES]
    p = read("parameters").iloc[:6]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 6))
    fig.subplots_adjust(top=0.712, bottom=0.175, left=0.127, right=0.96, wspace=0.52)
    headline(
        fig,
        "Hāwea   /   The joint five-year fit",
        "All 1,020 regular readings are in the fit. River colours show the direction of change from the published model.",
    )
    a.set_title("Head RMSE by well", pad=19)
    y = np.arange(len(s))
    for j, (col, label, color) in enumerate(
        [
            ("archived", "NWT", SLATE),
            ("k_only", "K only", BLUE),
            ("joint", "Joint", TEAL),
        ]
    ):
        a.barh(
            y + (j - 1) * 0.215,
            s[col + "_rmse"],
            height=0.188,
            label=label,
            color=color,
        )
    for i, v in enumerate(s.joint_rmse):
        a.text(v + 0.012, i + 0.215, f"{v:.3f}", va="center", color=DARK, fontsize=9)
    a.set_xlim(0, 0.55)
    a.set_yticks(y, [name(x) for x in s.index])
    a.invert_yaxis()
    a.set_xlabel("RMSE (m)", labelpad=7)
    a.legend(
        loc="upper left",
        bbox_to_anchor=(-0.25, -0.18),
        ncol=3,
        frameon=False,
        fontsize=9.5,
    )
    b.set_title("Riverbed conductance", pad=19)
    change = 100 * (p.change_factor.values - 1.0)
    for j, c in enumerate(change):
        b.barh(j, c, height=0.48, color=TEAL if c >= 0 else ORANGE)
        if abs(c) < 1e-6:
            b.plot(0, j, "o", color=SLATE, ms=5)
            b.text(2, j, "At lower bound", va="center", fontsize=9.5, color=SLATE)
        else:
            b.text(
                c + 1.4 if c > 0 else c - 1.4,
                j,
                f"{c:+.1f}%",
                ha="left" if c > 0 else "right",
                va="center",
                fontsize=10,
            )
    b.axvline(0, c=DARK, lw=0.85)
    b.set_yticks(
        np.arange(6), ["Hāwea 1", "Hāwea 2", "Hāwea 3", "Clutha", "Grandview", "John"]
    )
    b.set_xlim(-24, 45)
    b.invert_yaxis()
    b.set_xlabel("Change from published conductance (%)", labelpad=7)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.tick_params(length=0, pad=5)
    finish(fig, "joint_fit")


def controls():
    s = read("recharge_profile")
    c = pd.read_csv(RESULT / "cells.csv.gz")
    p = read("parameters")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.8))
    fig.subplots_adjust(top=0.703, bottom=0.19, left=0.09, right=0.955, wspace=0.38)
    headline(
        fig,
        "How strongly does the fit constrain recharge?",
        "The recharge multiplier reaches its lower limit of 0.50. Allowing other parameters to move offsets much of the cost of a rise.",
    )
    a.set_title("Local increase in regularised loss", pad=16)
    for key, label, color in [
        ("fixed", "Hold others fixed", ORANGE),
        ("profiled", "Refit others", TEAL),
    ]:
        t = s[s.case == key]
        a.plot(t.recharge, t.change, "o-", label=label, c=color, lw=2.2, ms=5.5)
    a.legend(loc="upper left", frameon=False)
    a.set_xlabel("Recharge multiplier", labelpad=8)
    a.set_xlim(0.499, 0.552)
    a.set_ylim(-0.05, 1.25)
    a.set_ylabel("Change in objective")
    b.set_title("Local reduction in log standard deviation", pad=16)
    v = (1 - p.local_unbounded_sd_log / p.prior_sd_log) * 100
    v = np.r_[
        np.median((1 - c.local_sd_lnK / c.prior_sd_lnK) * 100),
        v.iloc[[0, 1, 2, 3, 6, 7, 8]],
    ]
    b.barh(np.arange(len(v)), v, height=0.57, color=[SLATE] + [BLUE] * 4 + [TEAL] * 3)
    b.set_yticks(
        np.arange(len(v)),
        [
            "K median",
            "Hāwea 1",
            "Hāwea 2",
            "Hāwea 3",
            "Clutha",
            "Recharge",
            "Yield odds",
            "Storage",
        ],
    )
    b.invert_yaxis()
    b.set_xlim(0, 91)
    for i, x in enumerate(v):
        b.text(x + 1.4, i, f"{x:.1f}%", va="center", fontsize=9.3)
    b.set_xlabel("Reduction (%)", labelpad=8)
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.grid(axis=axis, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
    fig.text(
        0.035,
        0.03,
        "Local linear analysis. The variance calculation omits parameter bounds. Yield odds refer to specific yield relative to its 0.60 ceiling.",
        color=SLATE,
        fontsize=9,
    )
    finish(fig, "recharge")


def maps():
    from matplotlib.colors import LogNorm, Normalize

    t = pd.read_csv(RESULT / "cells.csv.gz")
    u = t[t.k == 0]
    o = read("observations")
    sites = o[o.positive & o.i.notna()].drop_duplicates(["i", "j"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 6.5))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.74, bottom=0.10, wspace=0.055)
    headline(
        fig,
        "Where do the observations constrain conductivity?",
        "Upper layer, 100 m grid, north up. Circles mark positive-weight head locations in any layer. The local calculation omits bounds.",
    )
    change = np.log(u.K_fitted / u.K_original)
    maxval = abs(change).max()
    for ax, (v, label, cmap, norm) in zip(
        axes,
        [
            (
                u.K_fitted,
                "Fitted K (m/day)",
                "cividis",
                LogNorm(u.K_fitted.min(), u.K_fitted.max()),
            ),
            (
                change,
                "Change from published log K",
                "RdBu_r",
                Normalize(-maxval, maxval),
            ),
            (
                100 * (1 - u.local_sd_lnK / u.prior_sd_lnK),
                "Reduction in log K SD (%)",
                "viridis",
                Normalize(0, 50),
            ),
        ],
    ):
        grid = np.full((235, 170), np.nan)
        grid[u.i, u.j] = v
        img = ax.imshow(grid, cmap=cmap, norm=norm, interpolation="nearest")
        ax.scatter(
            sites.j, sites.i, s=12, edgecolor=DARK, facecolors="none", linewidth=0.75
        )
        ax.set_xlim(u.j.min() - 6, u.j.max() + 6)
        ax.set_ylim(u.i.max() + 6, u.i.min() - 6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label, fontsize=11.3, loc="center", pad=10)
        cb = fig.colorbar(
            img,
            ax=ax,
            orientation="horizontal",
            shrink=0.76,
            pad=0.045,
            fraction=0.052,
            aspect=24,
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8.5, length=0)
    finish(fig, "joint_maps")


def forecast():
    import matplotlib.dates as mdates

    r = read("later_predictions")
    s = read("later_scores")
    fig = plt.figure(figsize=(11.6, 8.4))
    g = fig.add_gridspec(
        2,
        2,
        top=0.762,
        bottom=0.154,
        left=0.095,
        right=0.96,
        hspace=0.60,
        wspace=0.28,
        height_ratios=[1.25, 1.0],
    )
    headline(
        fig,
        "Later heads depend on the assumed forcing",
        "G40/0415 has 86 complete weeks. Shading includes the original head error scale. Dots show weekly means after calibration.",
    )
    a = fig.add_subplot(g[0, 0])
    b = fig.add_subplot(g[0, 1], sharey=a)
    scenarios = [
        ("hybrid", "Repeat the final year", BLUE, FAINT),
        ("analogue", "Vary the forcing year", TEAL, LIGHT),
    ]
    for j, (key, title, color, pale) in enumerate(scenarios):
        ax = (a, b)[j]
        t = r[(r.scenario == key) & (r.site == "h_g40_0415")]
        x = pd.to_datetime(t.week_ending)
        ax.fill_between(
            x, t.observation_low80, t.observation_high80, color=pale, alpha=0.94
        )
        ax.plot(x, t["mean"], c=color, lw=2)
        ax.scatter(x, t.measured, color=ORANGE, s=9, zorder=3)
        ax.set_title(title, pad=12)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.set_xlim(x.min(), x.max())
        ax.set_axisbelow(True)
        ax.grid(axis="y", c=GRID)
        ax.tick_params(length=0, pad=7)
    a.set_ylabel("Head (m)", labelpad=8)
    ax = fig.add_subplot(g[1, :])
    q = s[s.interval == "observation"].set_index(["scenario", "site"])
    keys = ["all", *SITES]
    coords = np.arange(6)
    for j, (key, title, color, _) in enumerate(scenarios):
        v = q.loc[key].loc[keys].coverage80.to_numpy() * 100
        offset = coords + (j - 0.5) * 0.31
        ax.bar(offset, v, width=0.28, color=color, label=title, zorder=2)
        for i, value in enumerate(v):
            ax.text(
                offset[i],
                value - 5,
                f"{value:.0f}%",
                fontsize=9,
                va="top",
                ha="center",
                color="white",
                weight=600,
            )
    counts = q.loc["hybrid"].loc[keys].n
    ax.set_xticks(
        coords,
        [
            f"{label}\n{n} readings"
            for label, n in zip(["All sites", *[name(k) for k in SITES]], counts)
        ],
    )
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 40, 80, 100])
    ax.axhline(80, color=DARK, ls="--", lw=1.2, zorder=1)
    ax.set_title("Later readings inside the nominal 80% observation interval", pad=16)
    ax.set_ylabel("Coverage (%)", labelpad=8)
    ax.tick_params(length=0, pad=6)
    fig.text(
        0.046,
        0.032,
        "The model uses historical stresses for the later period. The four-year sensitivity was added after inspecting the repeat-year forecast.",
        color=SLATE,
        fontsize=9.5,
    )
    finish(fig, "forecast")


def impacts():
    v = read("impacts")
    s = read("spectrum")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.9))
    fig.subplots_adjust(left=0.12, top=0.715, bottom=0.23, right=0.96, wspace=0.35)
    headline(
        fig,
        "What changes with 20% more requested pumping?",
        "Each model uses the same forcing with and without extra pumping for 86 weeks. Dots show medians and lines span the 10th to 90th percentiles.",
    )
    t = v[v.scenario == "drawdown"].set_index("quantity").loc[SITES]
    y = np.arange(len(t))
    a.hlines(y, t.q10 * 1000, t.q90 * 1000, color=TEAL, lw=3.0)
    a.scatter(
        t["median"] * 1000, y, s=53, color=TEAL, edgecolor="white", lw=0.9, zorder=3
    )
    for j, (_, row) in enumerate(t.iterrows()):
        a.text(
            row.q90 * 1000 + 1.9,
            j,
            f"{row['median'] * 1000:.1f}",
            va="center",
            fontsize=9.5,
        )
    a.set_yticks(y, [name(k) for k in SITES])
    a.set_xlabel("Mean drawdown (mm)", labelpad=9)
    a.set_xlim(0, t.q90.max() * 1250)
    a.set_ylim(len(y) - 0.55, -0.45)
    a.set_title("Drawdown at monitoring wells", pad=16)
    a.grid(axis="x", color=GRID)
    b.set_title("Cumulative variance by EOF", pad=16)
    for key, label, c in [
        ("drawdown", "Drawdown", TEAL),
        ("heads", "Heads", BLUE),
        ("stream", "Exchange", ORANGE),
    ]:
        x = s[s.output == key]
        b.plot(x["mode"], x.cumulative * 100, "o-", c=c, label=label, ms=4, lw=1.8)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_ylim(0, 105)
    b.set_xticks(np.unique(np.linspace(1, s["mode"].max(), 5).astype(int)))
    b.grid(axis="y", color=GRID)
    b.set_xlabel("Number of modes", labelpad=9)
    b.set_ylabel("Variance explained (%)", labelpad=7)
    b.legend(frameon=False, loc="lower right", fontsize=9)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    fig.text(
        0.035,
        0.043,
        "EOFs summarise standardised variation across model runs. Heads and river exchange use the reference pumping schedule.",
        color=SLATE,
        fontsize=9.4,
    )
    finish(fig, "effects")


if __name__ == "__main__":
    calibration()
    controls()
    maps()
    forecast()
    impacts()
