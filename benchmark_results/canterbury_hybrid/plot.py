"""Figures from the sealed scores and measured solve histories."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .hydraulics import OUT, case_data
from .score import observations, path

INK = "#18334a"
GREEN = "#00786e"
ORANGE = "#c45525"
BLUE = "#4169a4"
GOLD = "#b88117"
PALETTE = [GREEN, ORANGE, BLUE, GOLD]
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#ccd6dc",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.axisbelow": True,
    }
)


def finish(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def performance():
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 6.3), sharex="col", sharey="row")
    _, _, y, _, test = observations()
    for col, (kind, title) in enumerate(
        [
            ("original", "116 pilots"),
            ("fine", "1,012 pilots"),
            ("cells", "280,836 cells"),
        ]
    ):
        axes[0, col].set_title(title, pad=9)
        for name, style in [("flat", "-"), ("tilt", "--")]:
            for method, color in [("baseline", GREEN), ("hybrid", ORANGE)]:
                df, pred = path(f"{kind}_{name}_{method}")
                win = np.flatnonzero(df.phi == df.phi.cummin())
                ix = np.maximum.accumulate(
                    np.where(np.isin(np.arange(len(df)), win), np.arange(len(df)), 0)
                )
                err = np.sqrt(np.mean((pred[ix][:, test] - y[test]) ** 2, axis=1))
                for ax, vals in zip(axes[:, col], [df.phi.cummin() / 1.0e3, err]):
                    ax.step(df.wall, vals, where="post", c=color, lw=1.8, ls=style)
        for ax in axes[:, col]:
            ax.grid(axis="y", color="#e2e9ec")
            ax.set_xlim(0, 305 if col == 2 else 132)
            ax.axvline(60, color="#95a8b1", lw=0.75, ls=":")
        axes[1, col].set_xlabel("Elapsed time (s)")
    axes[0, 0].set_ylabel("Training objective (thousands)")
    axes[1, 0].set_ylabel("Withheld RMSE (m)")
    handles = [
        Line2D([], [], color=c, lw=2.3, ls=l, label=t)
        for c, l, t in [
            (GREEN, "-", "L-BFGS-B"),
            (ORANGE, "-", "Hybrid"),
            (INK, "-", "Uniform start"),
            (INK, "--", "Regional gradient"),
        ]
    ]
    fig.suptitle(
        "Canterbury 100 m   |   Calibration and independent prediction",
        x=0.065,
        y=0.99,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.95),
    )
    fig.subplots_adjust(
        left=0.065, right=0.985, bottom=0.10, top=0.82, wspace=0.12, hspace=0.25
    )
    fig.text(
        0.065,
        -0.005,
        "Each point uses the lowest training objective so far. Both methods share the first 30 evaluations. Only the uniform cellwise runs extend to five minutes.",
        fontsize=9,
    )
    finish(fig, "progress")


def uncertainty():
    df = pd.read_csv(OUT / "uncertainty.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.3))
    for ax, (key, label) in zip(
        axes.flat,
        [
            ("holdout_rmse", "Withheld RMSE (m)"),
            ("crps", "CRPS (m)"),
            ("coverage", "80% interval coverage (%)"),
            ("width", "Mean 80% width (m)"),
        ],
    ):
        ax.set_title(label)
        for color, name, tag in zip(
            PALETTE,
            ["original_rml_local", "original_rml_hybrid", "original_ies", "fine_ies"],
            ["RML · 116", "Paired probe RML · 116", "IES · 116", "IES · 1,012"],
        ):
            rows = df[df.method == name]
            ax.plot(
                rows.wall / 60,
                rows[key] * (100 if key == "coverage" else 1),
                ".-",
                color=color,
                label=tag,
                lw=1.7,
            )
        ax.grid(axis="y", color="#e2e9ec")
        if key == "coverage":
            ax.axhline(80, ls="--", color="#687d8a", lw=1.0)
    for ax in axes[1]:
        ax.set_xlabel("Total elapsed time (min)")
    fig.suptitle(
        "Predictive performance at 365 withheld wells",
        x=0.065,
        y=0.995,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        frameon=False,
        ncol=4,
        bbox_to_anchor=(0.052, 0.96),
    )
    fig.subplots_adjust(
        left=0.065, right=0.985, bottom=0.12, top=0.82, wspace=0.18, hspace=0.38
    )
    fig.text(
        0.065,
        0.005,
        "Intervals and CRPS include observation error. RML times include calibration and the shared rank-12 sketch. Each point represents a complete 16-member ensemble.",
        fontsize=8.5,
    )
    finish(fig, "prediction")


def maps():
    c = case_data()
    _, xy, _, _, test = observations()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.imshow(
        np.where(c.active, 1.0, np.nan),
        cmap="Greys",
        vmin=0,
        vmax=6,
        interpolation="none",
    )
    for flag, col, lab, size in [
        (False, BLUE, "Training · 1,461", 4),
        (True, ORANGE, "Withheld · 365", 7),
    ]:
        pts = xy[test == flag]
        ax.scatter(pts[:, 1], pts[:, 0], s=size, c=col, lw=0, label=lab)
    ax.set_title("Spatial holdout   |   5 km blocks")
    ax.legend(loc="lower left", frameon=False, markerscale=2)
    ax.set_axis_off()
    ax = axes[1]
    for k, (kind, title) in enumerate(
        [("original", "116 pilots"), ("fine", "1,012 pilots"), ("cells", "Cellwise")]
    ):
        for method, marker, label in [
            ("baseline", "o", "L-BFGS-B"),
            ("hybrid", "^", "Hybrid"),
        ]:
            rows = []
            for start in ("flat", "tilt"):
                df, _ = path(f"{kind}_{start}_{method}")
                live = df[["forward", "adjoint", "tangent"]].sum(axis=1) <= 120
                rows.append(df.loc[df.loc[live, "phi"].idxmin()])
            a = pd.DataFrame(rows)
            ax.plot(
                a.coast / 1.0e6,
                a.river / 1.0e6,
                color=PALETTE[k],
                lw=1.3,
                marker=marker,
                ms=7,
                label=f"{title} · {label}",
            )
    ax.set_xlabel("Coastal discharge (million m³/day)")
    ax.set_ylabel("Net groundwater to rivers (million m³/day)")
    ax.grid(color="#e2e9ec")
    ax.set_title("Unvalidated fluxes   |   120 hydraulic solves")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.16, top=0.89, wspace=0.23)
    fig.text(
        0.025,
        0.018,
        "Lines connect the two starts. The flux spread measures sensitivity to initialisation. These pairs do not define probability intervals.",
        fontsize=9,
    )
    finish(fig, "spatial")


if __name__ == "__main__":
    performance()
    uncertainty()
    maps()
