"""Show where forecast errors change with the 22 additional sampled cells."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from freyberg.design import HDS, Design, heads
from freyberg.workflow_report import OUT


def plot():
    d = Design("model")
    ref = heads(d.folder / HDS)[7:, d.active]
    cells = np.argwhere(d.active)
    base = cells[d.select(2)]
    extra = cells[np.setdiff1d(d.select(3), d.select(2))]
    far = cKDTree(cells[d.select(3), 1:]).query(cells[:, 1:])[0] > 3
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 10))
    fig.subplots_adjust(
        left=0.07, right=0.88, top=0.86, bottom=0.08, wspace=0.05, hspace=0.15
    )
    rows = []
    with np.load(OUT / "fits.npz") as a:
        for col, (name, label) in enumerate(
            [("RML", "Adjoint + RML"), ("IES100", "IES 100"), ("IES32", "IES 32")]
        ):
            errors = []
            for row, p in enumerate((2, 3)):
                e = 1000 * (a[f"{name}_{p}_mean"][7:] - ref)
                errors.append(np.mean(e**2, axis=0))
                grid = np.full(d.active.shape, np.nan)
                grid[d.active] = errors[-1]
                assert np.all(d.active == d.active[0])
                values = np.sqrt(grid.mean(axis=0))
                ax = axes[row, col]
                im = ax.imshow(
                    values, vmin=0, vmax=25, cmap="magma", interpolation="nearest"
                )
                ax.scatter(
                    base[:, 2],
                    base[:, 1],
                    s=9,
                    edgecolor="white",
                    facecolor="none",
                    lw=0.8,
                )
                if row:
                    ax.scatter(
                        extra[:, 2], extra[:, 1], s=19, c="cyan", marker="+", lw=1
                    )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
                if not row:
                    ax.set_title(label, fontsize=13)
                if not col:
                    ax.set_ylabel(f"{p}% sampled", fontsize=13)
            rows.append(
                {
                    "method": name,
                    "improved_pct": 100 * np.mean(errors[1] < errors[0]),
                    "far_cells": far.sum(),
                    "far_2_mm": np.sqrt(errors[0][far].mean()),
                    "far_3_mm": np.sqrt(errors[1][far].mean()),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "change.csv", index=False)
    fig.colorbar(
        im,
        cax=fig.add_axes([0.89, 0.23, 0.015, 0.47]),
        extend="max",
        label="Forecast RMSE (mm)",
    )
    fig.text(
        0.07,
        0.948,
        "Freyberg   /   Where do forecast errors persist?",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.07,
        0.91,
        "Each pixel combines three layers and 18 withheld months. All six maps use the same scale.",
        fontsize=10,
    )
    fig.legend(
        [
            Line2D([], [], marker="o", mfc="none", mec="black", ls=""),
            Line2D([], [], marker="+", color="teal", ls=""),
        ],
        ["Original 42 sample locations", "22 additional locations"],
        loc="lower center",
        frameon=False,
        ncol=2,
    )
    fig.savefig(OUT / "maps.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
