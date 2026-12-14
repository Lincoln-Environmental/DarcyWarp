"""Generate the Hāwea diagnostic figures from the published result tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

from annual import forecasts

ROOT = Path("results")
DARK = "#18354a"
BLUE = "#1968a7"
TEAL = "#008278"
ORANGE = "#c55023"
SLATE = "#5e7081"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": DARK,
        "axes.edgecolor": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": DARK,
        "axes.titlecolor": DARK,
        "axes.titleweight": 600,
        "axes.titlelocation": "left",
    }
)


def name(site):
    return "G40/" + site.rsplit("_", 1)[1]


def water_levels(year=None, *, continuous=False):
    rollout = year is not None
    if continuous:
        data = pd.read_csv(ROOT / "continuous/observations.csv")
        data = data[data.group.isin(["h_hf", "h_hf_riv"])]
        filename = "continuous/hydrographs.png"
        heading = "Hāwea   /   Five years of calibration data"
        lines = [
            ("archived", "NWT", SLATE),
            ("baseline", "DW baseline", ORANGE),
            ("fitted", "DW fitted", TEAL),
        ]
    elif rollout:
        data = forecasts(year)
        filename = "rollout.png" if year == 1 else "rollout_year2.png"
        heading = f"Year {year}  /  Weekly heads without state resets"
        lines = [
            ("prior", "Published K", BLUE),
            ("fitted", "Full update", ORANGE),
            ("half", "Half update", TEAL),
        ]
    else:
        data = pd.read_csv(ROOT / "head_targets.csv")
        data = data[data.group.isin(["h_hf", "h_hf_riv"])]
        filename = "monitoring.png"
        heading = "Hāwea monitoring records and modelled heads"
        lines = [("nwt", "Archived NWT", BLUE), ("dw", "DarcyWarp", ORANGE)]
    data = data.sort_values("model_date")
    start = pd.to_datetime(data.model_date.min())
    end = pd.to_datetime(data.model_date.max())
    fig, ax = plt.subplots(5, 1, sharex=True, figsize=(10.4, 8.2))
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.17, right=0.96, hspace=0.30)
    for a, (site, s) in zip(ax, data.groupby("site")):
        s = s.set_index(pd.to_datetime(s.model_date)).sort_index().asfreq("7D")
        for col, label, c in lines:
            a.plot(
                s.index,
                s[col],
                lw=1.75,
                label=label,
                c=c,
                ls="--" if col == "half" else "-",
            )
        a.scatter(
            s.index,
            s.measured,
            s=10 if rollout else 5,
            marker="o",
            c=DARK,
            label="Observed",
            zorder=4,
        )
        a.text(
            -0.165,
            0.5,
            name(site),
            ha="left",
            va="center",
            fontsize=10,
            fontweight=600,
            transform=a.transAxes,
        )
        a.set_axisbelow(True)
        a.yaxis.grid(True, color="#dce5ea")
        a.yaxis.set_major_locator(MaxNLocator(3))
        a.tick_params(length=0)
        a.set_xlim(start - pd.Timedelta(days=4), end + pd.Timedelta(days=4))
    fig.text(0.04, 0.94, heading, fontsize=18, fontweight=650)
    fig.text(0.04, 0.896, "Head elevation (m)", fontsize=10, color=SLATE)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        frameon=False,
        ncol=len(lines) + 1,
        bbox_to_anchor=(0.97, 0.93),
        loc="upper right",
    )
    fig.savefig(ROOT / filename, dpi=160, facecolor="white")
    plt.close(fig)


def maps():
    fig, axes = plt.subplots(2, 3, figsize=(10.7, 9.3))
    fig.subplots_adjust(
        top=0.85, left=0.11, right=0.97, bottom=0.09, hspace=0.18, wspace=0.14
    )
    fig.text(
        0.03,
        0.94,
        "Where the observations constrain conductivity",
        fontsize=18,
        fontweight=650,
    )
    fig.text(
        0.03,
        0.898,
        "Upper layer   /   100 m cells   /   north up   /   circles show fitted sites in all layers",
        fontsize=10,
        color=SLATE,
    )
    labels = ["Change in log K", "Reduction in log K SD (%)", "Published K (m/day)"]
    cmaps = ["RdBu_r", "viridis", "cividis"]
    from matplotlib.colors import LogNorm, Normalize

    tables = [pd.read_csv(ROOT / x / "cell_k.csv.gz") for x in ["temporal", "spatial"]]
    maxchange = max(abs(t.delta_log_k).max() for t in tables)
    maxred = max((100 * (1 - t.post_sd_log_k / t.prior_sd_log_k)).max() for t in tables)
    norms = [
        TwoSlopeNorm(0, -maxchange, maxchange),
        Normalize(0, maxred),
        LogNorm(0.004, 1600),
    ]
    for row, (tag, table) in enumerate(zip(["temporal", "spatial"], tables)):
        u = table[table.k == 0]
        t = pd.read_csv(ROOT / tag / "predictions.csv")
        sites = t[t.split == "fit"].drop_duplicates(["i", "j"])
        for j, values in enumerate(
            (
                u.delta_log_k,
                100 * (1 - u.post_sd_log_k / u.prior_sd_log_k),
                u.initial_k_m_day,
            )
        ):
            values = np.asarray(values)
            im = np.full((235, 170), np.nan)
            im[u.i, u.j] = values
            ax = axes[row, j]
            image = ax.imshow(im, norm=norms[j], cmap=cmaps[j], interpolation="nearest")
            ax.scatter(
                sites.j, sites.i, s=14, facecolors="none", edgecolors=DARK, lw=0.8
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if not j:
                ax.set_ylabel(
                    ("Time split", "Site split")[row],
                    fontsize=12,
                    fontweight=600,
                    labelpad=15,
                )
            if row == 0:
                ax.set_title(labels[j], fontsize=11, loc="center", pad=8)
            if row == 1:
                cb = fig.colorbar(
                    image,
                    ax=ax,
                    orientation="horizontal",
                    shrink=0.78,
                    pad=0.04,
                    fraction=0.055,
                    aspect=25,
                )
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=8, length=0)
    fig.savefig(ROOT / "maps.png", dpi=160, facecolor="white")
    plt.close(fig)


def intervals():
    data = pd.read_csv(ROOT / "temporal/predictions.csv")
    t = data[data.split == "later"].copy()
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.13, top=0.75)
    fig.text(
        0.035,
        0.9,
        "Prediction errors at the ten later dates",
        fontsize=18,
        fontweight=650,
    )
    fig.text(
        0.035,
        0.84,
        "Observed minus fitted head in metres. Bars include measurement error and conditional log K uncertainty.",
        fontsize=10,
        color=SLATE,
    )
    for i, (site, g) in enumerate(t.groupby("site")):
        g = g.sort_values("nper")
        x = 12 * i + np.arange(len(g))
        w = (g.fitted_high80 - g.fitted_low80) / 2
        ax.vlines(
            x, -w, w, lw=5, color="#b1d9dc", label="80% interval" if i == 0 else None
        )
        y = g.measured - g.fitted
        inside = abs(y) <= w
        ax.scatter(
            x[inside],
            y[inside],
            s=20,
            c=DARK,
            zorder=3,
            label="Inside" if i == 0 else None,
        )
        ax.scatter(
            x[~inside],
            y[~inside],
            s=25,
            c=ORANGE,
            zorder=3,
            label="Outside" if i == 0 else None,
        )
    ax.set_xticks(np.arange(5) * 12 + 4.5, [name(s) for s in sorted(t.site.unique())])
    ax.tick_params(length=0)
    ax.axhline(0, color=SLATE, linewidth=0.85)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e5ebef")
    ax.set_ylabel("Head error (m)")
    ax.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 0.98))
    fig.savefig(ROOT / "intervals.png", dpi=160, facecolor="white")
    plt.close(fig)


def shared_uncertainty():
    """Joint hydraulic uncertainty across the ten later dates at each gauge."""
    d = ROOT / "temporal"
    t = (
        pd.read_csv(d / "predictions.csv")
        .query("split=='later'")
        .sort_values(["site", "nper"])
    )
    a = pd.read_csv(d / "fitted_modes.csv", index_col=0).loc[t.name].to_numpy()
    cov = a @ a.T
    sd = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(sd, t.fitted_head_sd, rtol=2e-8)
    corr = cov / np.outer(sd, sd)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.07, 1]}
    )
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.19, top=0.76, wspace=0.31)
    fig.text(
        0.03,
        0.91,
        "Shared uncertainty across 50 later head predictions",
        fontsize=18,
        fontweight=650,
    )
    fig.text(
        0.03,
        0.84,
        "Ten dates per well, in time order. These modes describe the effect of conductivity uncertainty alone.",
        fontsize=10,
        color=SLATE,
    )
    left.set_title("Correlation after calibration", fontsize=11, pad=11)
    im = left.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
    labels = [name(s) for s in sorted(t.site.unique())]
    left.set_xticks(
        np.arange(5) * 10 + 4.5, [s.split("/")[-1] for s in labels], fontsize=9
    )
    left.set_yticks(np.arange(5) * 10 + 4.5, labels, fontsize=9)
    for k in (9.5, 19.5, 29.5, 39.5):
        left.axhline(k, color="white", lw=0.8)
        left.axvline(k, color="white", lw=0.8)
    cb = fig.colorbar(im, ax=left, shrink=0.8, pad=0.05, aspect=21)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    right.set_title("Cumulative standardized variance (%)", fontsize=11, pad=11)
    for label, c, s in [("prior", SLATE, "--"), ("fitted", TEAL, "-")]:
        f = pd.read_csv(d / (label + "_spectrum.csv")).head(12)
        right.plot(
            f["mode"],
            100 * f.cumulative,
            color=c,
            ls=s,
            lw=2,
            marker="o",
            ms=4,
            label="Prior" if label == "prior" else "Posterior",
        )
    right.axhline(90, color=ORANGE, lw=1, ls=":", label="90%")
    right.set_ylim(0, 104)
    right.set_xticks([1, 3, 5, 7, 9, 11])
    right.set_xlabel("Number of EOFs")
    right.yaxis.grid(True, color="#e5ebef")
    right.set_axisbelow(True)
    right.legend(frameon=False, loc="lower right")
    for axis in (left, right):
        axis.tick_params(length=0)
    fig.savefig(ROOT / "eofs.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    water_levels()
    water_levels(1)
    water_levels(2)
    maps()
    intervals()
    shared_uncertainty()
