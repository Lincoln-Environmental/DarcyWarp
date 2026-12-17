# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the UZF1 and LAK3 validation figures using the stored numerical traces."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

INK = "#12344a"
BLUE = "#006b79"
ORANGE = "#cb552b"
GREY = "#4c6573"


def page(title, subtitle):
    fig, panels = plt.subplots(2, 2, figsize=(11.7, 7.7))
    fig.subplots_adjust(top=0.815, bottom=0.099, left=0.09, right=0.973, hspace=0.53, wspace=0.245)
    fig.text(0.026, 0.934, title, color=INK, fontsize=21, weight="bold")
    fig.text(0.027, 0.889, subtitle, color=GREY, fontsize=11)
    for ax in panels.ravel():
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdd0d4")
        ax.grid(axis="y", color="#e0eaed")
        ax.set_axisbelow(True)
        ax.tick_params(colors=GREY, length=0, pad=6, labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    return fig, panels.ravel()


def labels(ax, title, ylabel):
    ax.set_title(title, loc="left", weight="bold", color=INK, fontsize=12, pad=11)
    ax.set_ylabel(ylabel, color=GREY, fontsize=10, labelpad=6)
    ax.set_xlabel("Elapsed time (days)", color=GREY, fontsize=9, labelpad=6)


def overlay(ax, traces, key, title, ylabel, reference, *, scale=1.0, shift=0.0, time=None, loc="best"):
    dw = (traces[key + "_dw"] - shift) * scale
    ref = (traces[key + "_ref"] - shift) * scale
    t = np.arange(1, len(dw) + 1) if time is None else time
    labels(ax, title, ylabel)
    ax.plot(t, dw, lw=2.25, color=BLUE, label="DarcyWarp")
    ax.plot(
        t,
        ref,
        linestyle="none",
        marker="o",
        markevery=1 if len(t) < 30 else 4,
        mfc="none",
        mew=1.45,
        color=ORANGE,
        ms=6.4,
        label=reference,
    )
    ax.margins(x=0.05, y=0.14)
    ax.legend(loc=loc, ncol=1, fontsize=8.8, frameon=False, labelcolor=INK, handlelength=1.7)


def save(fig, root, key):
    fig.savefig(root / (key + ".png"), dpi=180, facecolor="white")
    plt.close(fig)


def draw(root):
    metrics = json.loads((root / "results.json").read_text())
    with np.load(root / "traces.npz") as z:
        fig, (a, b, c, d) = page(
            "Infiltration and groundwater recharge",
            "Daily rates from two small models, followed by the USGS UZFtest2 simulation over a full year.",
        )
        overlay(
            a,
            z,
            "mf6_front_recharge",
            "A   First arrival at the water table",
            "Recharge (L/s)",
            "MODFLOW 6",
            scale=1000.0,
            loc="upper left",
        )
        arrival = metrics["arrival_days"]
        a.axvline(arrival, ls="--", color=GREY, lw=1.0)
        a.text(arrival - 0.12, 0.32, f"Front at {arrival:.2f} d", color=GREY, ha="right", fontsize=9)
        overlay(
            b,
            z,
            "mfnwt_pulse_recharge",
            "B   Pause and restart of infiltration",
            "Recharge (L/s)",
            "MODFLOW-NWT",
            scale=1000.0,
            loc="upper left",
        )
        b.axvspan(5, 15, color="#c9dce3", alpha=0.4, zorder=-1)
        b.text(10, 0.86, "No rainfall", ha="center", color=GREY, fontsize=9)
        if "usgs_time" in z:
            overlay(
                c,
                z,
                "usgs_head",
                "C   UZFtest2 at row 3, column 6",
                "Head (ft)",
                "MODFLOW-2005",
                time=z["usgs_time"],
                loc="upper right",
            )
            overlay(
                d,
                z,
                "usgs_recharge",
                "D   Recharge across all active cells",
                "Recharge (ft³/s)",
                "MODFLOW-2005",
                time=z["usgs_time"],
            )
            save(fig, root, "recharge")
        else:
            plt.close(fig)
        fig, (a, b, c, d) = page(
            "Lake stage and exchange with the aquifer",
            "Lines show accepted steps. Open circles show the reference at the same times.",
        )
        overlay(
            a,
            z,
            "analytical_stage",
            "A   Constant area and implicit storage",
            "Stage rise (mm)",
            "Closed form",
            scale=1000.0,
            shift=17.0,
        )
        overlay(
            b,
            z,
            "mf2005_table_stage",
            "B   Stage-dependent area and volume",
            "Lake stage (m)",
            "MODFLOW-2005",
        )
        overlay(
            c,
            z,
            "mfnwt_stream_stage",
            "C   Stream inflow and controlled release",
            "Lake stage (m)",
            "MODFLOW-NWT",
        )
        overlay(
            d,
            z,
            "mf2005_percolation_recharge",
            "D   Seepage through five metres of soil",
            "Recharge (L/s)",
            "MODFLOW-2005",
            scale=1000.0,
            loc="center right",
        )
        save(fig, root, "lakes")
        fig, (a, b, c, d) = page(
            "Solute and sensible heat in mobile water",
            "The soil receives a four-day pulse. The lake receives continuous inflow with no evaporation or bed conduction.",
        )
        overlay(
            a,
            z,
            "mf6_front_solute",
            "A   Soil tracer after infiltration",
            "Concentration (relative)",
            "MODFLOW 6 UZT",
            loc="lower left",
        )
        overlay(
            b,
            z,
            "analytical_front_heat",
            "B   Mobile soil water temperature",
            "Temperature (°C)",
            "Mixing balance",
            loc="lower left",
        )
        overlay(
            c,
            z,
            "mf6_vertical_solute",
            "C   Lake tracer concentration",
            "Concentration (relative)",
            "MODFLOW 6 LKT",
        )
        overlay(d, z, "mf6_vertical_heat", "D   Lake water temperature", "Temperature (°C)", "MODFLOW 6 LKE")
        save(fig, root, "scalars")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmark_results/uzf_lak"))
    draw(parser.parse_args().input)
