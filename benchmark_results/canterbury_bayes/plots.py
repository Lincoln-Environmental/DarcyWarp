"""Render the frozen head, cost and flux comparisons, in SI units."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import ScalarFormatter

from .model import OUT

INK = "#172f49"
COLOURS = {
    "centre": "#8b959b",
    "centre+GP": "#9f5920",
    "MAP-joint": "#387853",
    "RML": "#006ea8",
    "IES": "#aa426b",
    "IES-reg": "#693f9d",
}
NAMES = {
    "centre": "Uncalibrated",
    "centre+GP": "Uncalibrated + GP",
    "MAP-joint": "MAP + GP",
    "RML": "RML + GP",
    "IES": "IES + GP",
    "IES-reg": "Regularised IES + GP",
}


def endpoints(df):
    finals = (
        df[df.method.isin(["centre", "centre+GP", "MAP-joint"])]
        .groupby(["method", "fold"])
        .tail(1)
    )
    return pd.concat(
        [
            finals,
            df[
                (df.n == 16)
                & (
                    ((df.method == "RML") & (df.step == 8))
                    | ((df.method == "IES") & (df.step == 6))
                )
            ],
        ]
    )


def style(ax):
    ax.grid(axis="y", color="#d8e3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b8c6cd")
    ax.tick_params(axis="both", length=0, pad=6)


def head_plot(df):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    final = endpoints(df)
    for ax, col, title in zip(
        axes.flat,
        ["rmse", "tile_rmse", "crps", "coverage"],
        [
            "A   Withheld RMSE (m)",
            "B   Equal-tile RMSE (m)",
            "C   CRPS (m)",
            "D   Coverage of central 80% interval (%)",
        ],
        strict=True,
    ):
        for i, method in enumerate(list(COLOURS)[:5]):
            d = final[final.method == method].sort_values("fold")
            ax.bar(
                d.fold + 0.155 * (i - 2),
                d[col] * (100 if col == "coverage" else 1),
                width=0.14,
                color=COLOURS[method],
                label=NAMES[method],
            )
        if col == "coverage":
            ax.axhline(80, color=INK, ls="--", linewidth=1)
            ax.set_ylim(0, 100)
        ax.set_xticks([0, 1, 2], ["Fold 0", "Fold 1", "Fold 2"])
        ax.set_title(title, loc="left")
        style(ax)
    fig.suptitle(
        "Canterbury   /   Predicting heads across a 500 m buffer",
        x=0.065,
        y=0.975,
        ha="left",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.065,
        0.022,
        "GP uses training residuals only. Both ensembles have 16 members. RML uses eight evaluations and IES uses six updates.",
    )
    fig.subplots_adjust(
        left=0.065, right=0.98, top=0.81, bottom=0.108, hspace=0.41, wspace=0.18
    )
    fig.savefig(OUT / "heads.png", dpi=165)
    plt.close(fig)


def tradeoff(df, fields):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.7))
    cols = ["crps", "raw_rmse", "head_sd", "river_50"]
    joint = df.merge(fields, on=["fold", "method", "n", "step"])
    titles = [
        "A   CRPS after GP conditioning (m)",
        "B   Physical head RMSE (m)",
        "C   Physical head ensemble SD (m)",
        "D   Median net gain to rivers (million m³/day)",
    ]
    for ax, col, title in zip(axes.flat, cols, titles, strict=True):
        for method, n, ls in [
            ("RML", 16, "-"),
            ("RML", 32, "--"),
            ("RML", 64, ":"),
            ("IES", 16, "-"),
            ("IES", 32, "--"),
            ("IES", 64, ":"),
            ("IES-reg", 16, "-"),
        ]:
            d = joint[(joint.fold == 0) & (joint.method == method) & (joint.n == n)]
            if d.empty:
                continue
            value = d[col].to_numpy()
            if col == "river_50":
                value = value / 1.0e6
            ax.plot(
                d.wall / 60.0,
                value,
                color=COLOURS[method],
                ls=ls,
                marker="o",
                ms=3.5,
                lw=1.7,
                label=f"{method} {n}",
            )
        if col == "river_50":
            ax.axhline(0, color=INK, lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_title(title, loc="left")
        style(ax)
    fig.suptitle(
        "Canterbury   /   What additional CPU time buys on fold 0",
        x=0.075,
        y=0.975,
        ha="left",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=7,
        frameon=False,
        columnspacing=1.0,
    )
    fig.text(
        0.075,
        0.029,
        "Serial cost in minutes on a log scale, including shared prior runs. RML starts at Laplace. IES starts at the prior. Flux is unvalidated.",
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, top=0.81, bottom=0.11, hspace=0.42, wspace=0.22
    )
    fig.savefig(OUT / "cost.png", dpi=165)
    plt.close(fig)


def render():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "figure.titlesize": 17,
            "figure.titleweight": "bold",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlecolor": INK,
            "axes.titlepad": 10,
        }
    )
    predictions = pd.read_csv(OUT / "predictions.csv")
    head_plot(predictions)
    tradeoff(predictions, pd.read_csv(OUT / "hydro.csv"))


if __name__ == "__main__":
    render()
