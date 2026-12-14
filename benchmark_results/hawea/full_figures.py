"""Contributions to the ORC objective, conditional uncertainty and head records."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from figures import DARK, ORANGE, ROOT, SLATE, TEAL, name, water_levels

HERE = ROOT / "continuous"


def contributions():
    t = pd.read_csv(HERE / "observations.csv")
    regular = t.group.isin(["h_hf", "h_hf_riv"])
    fixed = t.dry_baseline
    parts = [
        ("Regular heads", regular),
        ("Survey heads", (t.group == "h_piezo") & ~fixed),
        ("Other heads", t.group.isin(["h_single_1", "h_single_3"]) & ~fixed),
        ("Dry head records", fixed),
        ("River exchanges", t.group == "riv"),
    ]
    np.testing.assert_array_equal(
        np.stack([s for _, s in parts]).sum(axis=0), (t.weight > 0).astype(int)
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.25))
    fig.subplots_adjust(top=0.75, left=0.24, right=0.94, bottom=0.13)
    y = np.arange(len(parts)) * 1.32
    fig.text(0.04, 0.91, "Which observations drive the fit?", fontsize=18, weight=650)
    fig.text(
        0.04,
        0.847,
        "Each bar is a contribution to the PEST objective. Lower values indicate a closer fit.",
        fontsize=10,
        color=SLATE,
    )
    for q, (feature, label, c) in enumerate(
        [
            ("archived", "Archived NWT", SLATE),
            ("baseline", "DW baseline", ORANGE),
            ("fitted", "DW fitted", TEAL),
        ]
    ):
        phi = ((t[feature] - t.measured) * t.weight) ** 2
        values = [phi[ix].sum() for _, ix in parts]
        bars = ax.barh(
            y + (q - 1) * 0.29,
            values,
            0.238,
            color=c,
            label=label + "  " + f"{phi.sum():.2f}",
        )
        ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
    ax.set_yticks(y, [f"{key}   ({sum(s):,})" for key, s in parts])
    ax.set_xlim(0, max(ax.get_xlim()[1], 10.7))
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e2ebef")
    ax.tick_params(length=0)
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.15))
    ax.set_xlabel("Sum of squared weighted residuals", labelpad=9)
    fig.savefig(HERE / "contributions.png", dpi=160)
    plt.close(fig)


def maps():
    frame = pd.read_csv(HERE / "cell_k.csv.gz")
    table = pd.read_csv(HERE / "observations.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10, 8))
    fig.subplots_adjust(
        left=0.08, right=0.9, bottom=0.06, top=0.84, wspace=0.03, hspace=0.1
    )
    fig.text(
        0.035,
        0.935,
        "Conductivity update and remaining uncertainty",
        fontsize=17,
        weight=650,
    )
    fig.text(
        0.035,
        0.89,
        "Circles show locations of positive-weight head records in each layer. North is up.",
        fontsize=10,
        color=SLATE,
    )
    amount = abs(frame.delta_log_k).max()
    cut = 100 * (1.0 - frame.post_sd_log_k / frame.prior_sd_log_k)
    for j in range(3):
        d = frame[frame.k == j]
        sites = table[(table.k == j) & (table.weight > 0)].drop_duplicates(["i", "j"])
        for i, val in enumerate([d.delta_log_k, cut.loc[d.index]]):
            a = axes[i, j]
            panel = np.full((235, 170), np.nan)
            panel[d.i, d.j] = val
            if i == 0:
                m = a.imshow(
                    panel,
                    cmap="RdBu_r",
                    norm=TwoSlopeNorm(0, -amount, amount),
                    interpolation="nearest",
                )
                a.set_title("Layer " + str(j + 1), loc="center", fontsize=11)
            else:
                m = a.imshow(
                    panel,
                    cmap="viridis",
                    vmin=0,
                    vmax=cut.max(),
                    interpolation="nearest",
                )
            a.scatter(
                sites.j,
                sites.i,
                s=10,
                edgecolors=DARK if i == 0 else "white",
                facecolors="none",
                lw=0.65,
            )
            a.set_xticks([])
            a.set_yticks([])
            if not j:
                a.set_ylabel(
                    ["Change in ln K", "Reduction in ln K SD (%)"][i],
                    labelpad=15,
                    weight=600,
                )
            if j == 2:
                cb = fig.colorbar(
                    m, cax=fig.add_axes([0.913, 0.515 - i * 0.405, 0.012, 0.26])
                )
                cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=8)
    fig.savefig(HERE / "conductivity.png", dpi=160)
    plt.close(fig)


def site_modes():
    """Average share of each site's standardized head variance by EOF."""
    shares = pd.read_csv(HERE / "regular_site_shares.csv", index_col="site")
    spectrum = pd.read_csv(HERE / "regular_spectrum.csv")
    count = int(spectrum.loc[spectrum.cumulative >= 0.90, "mode"].iloc[0])
    data = shares.iloc[:, :count].copy()
    data["Other"] = shares.iloc[:, count:].sum(axis=1)
    values = data.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(10.5, 4.65))
    fig.subplots_adjust(top=0.72, left=0.15, right=0.97, bottom=0.19)
    fig.text(
        0.033,
        0.901,
        "Which wells do the leading EOFs describe?",
        fontsize=18,
        weight=650,
    )
    fig.text(
        0.033,
        0.823,
        "Mean share of each well’s modelled head variance in the fitted subspace. Each row sums to 100% before rounding.",
        fontsize=10,
        color=SLATE,
    )
    ax.imshow(values, cmap="BuGn", vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        label = f"{v:.0f}%" if v >= 0.5 else "·"
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            color="white" if v > 60 else DARK,
            weight=650 if v > 40 else 400,
        )
    ax.set_xticks(range(count + 1), [f"EOF {j + 1}" for j in range(count)] + ["Other"])
    ax.set_yticks(range(len(shares)), [name(site) for site in shares.index], weight=600)
    ax.set_xticks(np.arange(count + 2) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(shares) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, pad=7)
    fig.text(
        0.033,
        0.034,
        f"A dot indicates less than 0.5%. Other combines modes {count + 1}–{len(spectrum)}. Measurement error is excluded.",
        fontsize=9.5,
        color=SLATE,
    )
    fig.savefig(HERE / "site_modes.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    contributions()
    maps()
    site_modes()
    water_levels(continuous=True)
