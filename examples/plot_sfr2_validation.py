# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plot the archived numerical, USGS executable and analytical comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

INK = "#142f44"
BLUE = "#116099"
ORANGE = "#cf551e"
JADE = "#008377"
MUTED = "#4f6270"


def _style(ax, title, unit, xlabel="Time (days)"):
    ax.set_title(title, loc="left", weight="bold", size=12, pad=12)
    ax.set_ylabel(unit)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color="#dae3ea", lw=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0.01, y=0.1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a4b3c0")
    ax.tick_params(length=0, pad=6, labelcolor=MUTED)


def _heading(fig, kicker, title, sub):
    fig.text(0.065, 0.949, kicker, weight="bold", size=10, color=JADE)
    fig.text(0.065, 0.895, title, weight="bold", size=19)
    fig.text(0.065, 0.855, sub, color=MUTED, size=10.5)


def _reference(ax, x, native, warp, stride=13):
    ax.plot(x, native, color=BLUE, lw=1.75)
    ax.plot(
        x,
        warp,
        linestyle="none",
        marker="o",
        markevery=stride,
        ms=3.6,
        mew=1.0,
        markerfacecolor="white",
        color=ORANGE,
        zorder=4,
    )


def _long(folder, device):
    series = np.load(folder / "traces.npz")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.735, bottom=0.12, hspace=0.61, wspace=0.25)
    _heading(
        fig,
        "SFR2    /    01     COUPLED SIMULATION",
        "Stream loss and groundwater response",
        "Each USGS example spans 50 stress periods. The first three panels show Sfr2weltab with two pumping wells.",
    )
    handles = [
        Line2D([], [], lw=2, color=BLUE, label="MODFLOW-NWT"),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            color=ORANGE,
            ls="",
            ms=5,
            label=f"DarcyWarp on {device}",
        ),
        Line2D([], [], lw=1.4, color=JADE, ls="--", label="DarcyWarp streambed infiltration"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.056, 0.835), ncol=3, frameon=False)
    v = series["Sfr2weltab"]
    time = v[:, 0] / 86400
    a, b, c, d = axes.ravel()
    _style(a, "A    Groundwater head at reach 60", "Head (m)")
    _reference(a, time, v[:, 1], v[:, 2], 22)
    _style(b, "B    Recharge from all 100 reaches", "Rate (m³/s)")
    b.plot(time, v[:, 5], lw=1.25, ls="--", color=JADE)
    _reference(b, time, v[:, 3], v[:, 4], 10)
    b.set_xlim(0, 650)
    _style(c, "C    Water stored beneath reach 60", "Volume (m³)")
    _reference(c, time, v[:, 6], v[:, 7], 17)
    c.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _style(d, "D    Largest head error among the 700 cells", "Absolute difference (mm)")
    for key, label, color, line in [
        ("eight_point", "2005  •  Tabulated, eight-point", "#6e559c", "-"),
        ("testsfr2", "2005  •  testsfr2", BLUE, "--"),
        ("rectangular", "2005  •  Tabulated, rectangular", JADE, "-"),
        ("Sfr2weltab", "NWT   •  Sfr2weltab", ORANGE, "-"),
    ]:
        values = series[key]
        d.plot(values[:, 0] / 86400, values[:, 10] * 1000.0, lw=1.25, label=label, color=color, ls=line)
    d.set_ylim(0.0, 1.0)
    d.legend(frameon=False, fontsize=8.4, loc="upper right", handlelength=2.0)
    fig.text(
        0.065,
        0.033,
        "Markers sample the computed series for clarity. Error metrics use every timestep. "
        "Panel B shows the first 650 days to make delayed recharge visible.",
        size=9.5,
        color=MUTED,
    )
    fig.savefig(folder / "coupled.png", dpi=170)
    plt.close(fig)


def _short(folder, device):
    data = np.loadtxt(folder / "ratings.csv", skiprows=1, delimiter=",")
    front = np.loadtxt(folder / "front.csv", skiprows=1, delimiter=",")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.0, 6.25))
    fig.subplots_adjust(left=0.08, right=0.965, bottom=0.185, top=0.676, wspace=0.26)
    _heading(
        fig,
        "SFR2    /    02     ANALYTICAL CHECKS",
        "Channel ratings and wetting-front arrival",
        f"Lines show independent equations. Open circles show DarcyWarp on {device}.",
    )
    _style(a, "A    Depth at a prescribed discharge", "Depth (m)", "Discharge (m³/s)")
    for m, (label, color) in enumerate(
        zip(
            ["Fixed", "Rectangle", "Eight-point", "Power law", "Table"],
            [MUTED, JADE, BLUE, ORANGE, "#754d99"],
            strict=True,
        )
    ):
        subset = data[data[:, 0] == m]
        a.plot(subset[:, 1], subset[:, 2], color=color, lw=1.7, label=f"{m}   {label}")
        a.plot(subset[:, 1], subset[:, 3], color=color, ls="", marker="o", ms=4.5, mfc="white")
    a.legend(loc="upper left", ncol=1, frameon=False, fontsize=8.5)
    _style(b, "B    Infiltration into an initially dry column", "Water above residual (m³)")
    time = front[:, 0] / 86400.0
    arrival = 3.0 * 0.2 * (front[0, 1] / (100 * 86400 * 2.0e-5)) ** (1.0 / 3.5) / (front[0, 1] / 100)
    b.axvline(arrival, color=JADE, lw=1.0, ls="--")
    b.plot(
        np.r_[0.0, time[:2], arrival, time[2:]],
        np.r_[0.0, front[:2, 1], arrival * front[0, 1], front[2:, 1]],
        color=BLUE,
        lw=1.75,
    )
    b.plot(time, front[:, 2], ls="", marker="o", color=ORANGE, mfc="white", ms=5)
    b.text(arrival + 0.28, 13.0, f"Front arrives at {arrival:.2f} days", size=10, weight="bold", color=JADE)
    b.text(arrival + 0.28, 9.5, "First nonzero recharge in step 3", size=9.5, color=MUTED)
    b.set_ylim(0.0, 32.0)
    fig.text(
        0.065,
        0.045,
        "Panel A uses 16 discharges per method. Panel B uses a 3 m initial column and 100 m² of bed. "
        "After arrival the volume calculation uses the simulated water table.",
        size=9.2,
        color=MUTED,
    )
    fig.savefig(folder / "analytical.png", dpi=170)
    plt.close(fig)


def _extensions(folder, device):
    """Plot complete traces and give the largest differences over all compared values."""
    metrics = json.loads((folder / "extensions.json").read_text())["checks"]
    with np.load(folder / "extensions.npz") as f:
        pairs = {k: f[k] for k in f.files}

    def maximum(prefix, suffix):
        return max(v["max_abs"] for k, v in metrics.items() if k.startswith(prefix) and k.endswith(suffix))

    def frame(kicker, title, subtitle):
        fig, axs = plt.subplots(2, 2, figsize=(13, 8.8))
        fig.subplots_adjust(left=0.092, right=0.935, bottom=0.16, top=0.77, hspace=0.62, wspace=0.30)
        _heading(fig, kicker, title, subtitle)
        return fig, axs.flat

    def trace(ax, values, x, color=BLUE, label=None):
        computed, ref = values
        ax.plot(x, ref, color=color, lw=1.85, label=label)
        ax.plot(x, computed, "o", color=color, markerfacecolor="white", markeredgewidth=1.45, ms=5.0)
        ax.margins(x=0.04)

    def save(fig, name, line1, line2):
        fig.text(0.065, 0.059, line1, fontsize=10.5, color=INK, weight="bold")
        fig.text(0.065, 0.03, line2, fontsize=10, color=MUTED)
        fig.savefig(folder / name, dpi=165, facecolor="white")
        plt.close(fig)

    fig, ax = frame(
        f"04   /   SFR2     •     WARP {device}",
        "Layered groundwater, channel storage and delayed transport",
        "Lines show USGS output in A and B and analytical solutions in C and D. Open circles show DarcyWarp.",
    )
    _style(ax[0], "A   Deep pumping well in layer 3", "Head (m)")
    for b, color, label in ((0, BLUE, "No interbed"), (1, JADE, "Confining bed")):
        trace(ax[0], pairs[f"nwt_layers_0_{b}_head"][:, :, 2, 0, 1], np.arange(1, 7), color, label)
    ax[0].legend(loc="center right", frameon=False, fontsize=9)
    _style(ax[1], "B   Kinematic routing from a dry start", "Outlet flow (m³/s)", "Time (s)")
    for m, color, label in (
        (1, BLUE, "Manning"),
        (2, JADE, "8 stations"),
        (3, ORANGE, "Power"),
        (4, "#754c91", "Table"),
    ):
        trace(ax[1], pairs[f"mf2005_channel_{m}"][:, :4], np.arange(1, 5) * 90, color, label)
    ax[1].set_xticks(np.arange(1, 5) * 90)
    ax[1].legend(loc="lower right", ncol=2, frameon=False, fontsize=9)
    _style(ax[2], "C   Constant-area lake with bed leakage", "Water volume (m³)")
    trace(ax[2], pairs["lake_volume"], np.arange(1, 5), JADE)
    ax[2].set_xticks(np.arange(1, 5))
    _style(ax[3], "D   Pulse through unsaturated storage", "Normalised value")
    trace(ax[3], pairs["solute_unsaturated"], np.arange(1, 9), BLUE, "Stored concentration")
    trace(
        ax[3],
        pairs["heat_delivered"] / pairs["heat_delivered"][1].max(),
        np.arange(1, 9),
        ORANGE,
        "Heat flux / peak flux",
    )
    ax[3].legend(frameon=False, fontsize=8.5, loc="upper right")
    head = max(v["max_abs"] for k, v in metrics.items() if "_layers_" in k and k.endswith("head"))
    save(
        fig,
        "layered.png",
        f"The largest head difference over eight three-layer runs was {head * 1e3:.4f} mm. All four diversion rules matched both USGS models.",
        "The lake uses a linear storage balance. The pulse uses two implicit mixing balances with the same accepted water rates.",
    )

    fig, ax = frame(
        f"05   /   MODFLOW 6     •     WARP {device}",
        "A pumping well and a losing stream on three refined grids",
        "Lines show MF6 GWF, SFT, GWT and GWE results. Circles show SFR2 coupled to the 3D solver, solute transport and heat.",
    )
    _style(ax[0], "A   Groundwater head in every cell", "DarcyWarp head (m)", "MF6 head (m)")
    _style(ax[1], "B   Stream outlet concentration", "Concentration", "Time (minutes)")
    _style(ax[2], "C   Largest aquifer concentration change", "Change × 10⁶", "Time (minutes)")
    _style(ax[3], "D   Largest aquifer temperature change", "Warming (µ°C)", "Time (minutes)")
    lo, hi = 1.0e6, -1.0e6
    for method, color, label in zip(
        ("rectilinear", "blocks", "quadtree"),
        (BLUE, ORANGE, JADE),
        ("Rectilinear", "Blocks", "Quadtree"),
        strict=True,
    ):

        def values(key, method=method):
            return pairs[f"mf6_{method}_{key}"]

        x = np.arange(1, 9) * 1.44
        dw, mf = values("head")[:, 0]
        lo, hi = min(lo, mf.min()), max(hi, mf.max())
        ax[0].plot(mf, dw, "o", label=label, markeredgecolor=color, markerfacecolor="white", ms=5.0, mew=1.5)
        trace(ax[1], values("sft")[:, :, -1], x, color)
        trace(ax[2], (values("solute").max(axis=2) - 0.1) * 1.0e6, x, color)
        trace(ax[3], (values("temperature").max(axis=2) - 10.0) * 1.0e6, x, color)
    ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=1.5, zorder=0)
    ax[0].legend(loc="upper left", frameon=False, fontsize=9)
    save(
        fig,
        "refined.png",
        f"Maximum absolute differences     Head {maximum('mf6_', '_head'):.2e} m     Stream temperature {maximum('mf6_', '_sfe'):.2e} °C     Aquifer temperature {maximum('mf6_', '_temperature'):.2e} °C",
        "The common wide-channel case uses steady groundwater and eight transport steps. MF6 has no SFR2 unsaturated wave model.",
    )


def _report(folder, path):
    """Combine the summary and paired figures. The extension run is optional."""
    from matplotlib import font_manager
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    for name, weight in (("DW", "normal"), ("DWbold", "bold")):
        font = font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font)))
    pdf = canvas.Canvas(str(path), pagesize=(936, 672), invariant=1)
    pdf.setTitle("DarcyWarp | SFR2 validation against MODFLOW-2005, NWT and MF6")
    pdf.setAuthor("DarcyWarp")
    data = json.loads((folder / "results.json").read_text())
    cases = data["cases"]
    extended = (folder / "extensions.json").exists() and (folder / "extensions.npz").exists()
    pages = 5 if extended else 3
    blank_rows = cases["rectangular"]["identified_empty_gage_subtotals"]
    worst_rate = max(c["metrics"]["reach_recharge_m3_s"]["max_abs"] for c in cases.values())
    checks = sum(data[k]["cases"] for k in ("small_mf2005", "small_nwt"))
    build = folder / "cuda_sm80.json"
    compiled = "The kernels compiled for CUDA SM80. " if build.exists() else ""

    def text(x, y, value, size=11, color=INK, bold=False, right=False):
        pdf.setFont("DWbold" if bold else "DW", size)
        pdf.setFillColor(HexColor(color))
        if right:
            pdf.drawRightString(x, y, value)
        else:
            pdf.drawString(x, y, value)

    def rule(y):
        pdf.setStrokeColor(HexColor("#d7e3eb"))
        pdf.line(60, y, 876, y)

    def finish(page):
        rule(34)
        text(
            60,
            16,
            "DarcyWarp    /    SFR2 validation     •     Warp "
            + data["warp"]
            + " on "
            + data["device"].upper(),
            9,
            MUTED,
        )
        text(876, 16, f"{page}    /    {pages}", 9, MUTED, right=True)
        pdf.showPage()

    text(60, 622, "DARCYWARP     /     SFR2     /     VALIDATION REPORT", 11, JADE, True)
    text(60, 579, "Stream routing and delayed aquifer recharge", 27, INK, True)
    text(
        60,
        549,
        "The four USGS runs cover 4.2 million groundwater heads and 600,000 reach recharge rates.",
        13,
    )
    text(
        60,
        529,
        "The comparisons use MODFLOW-2005 1.12.00 and MODFLOW-NWT 1.3.0 binary output at every step.",
        12,
    )
    worst_h = max(c["metrics"]["head_m"]["max_abs"] for c in cases.values())
    worst_q = max(c["relative_volume_error"] for c in cases.values())
    for i, (value, description) in enumerate(
        [
            (f"{worst_h * 1000:.3f} mm", "Largest absolute head error"),
            (f"{worst_q * 100:.5f}%", "Largest cumulative recharge error"),
            (f"{checks} cases", "Short runs across both engines"),
        ]
    ):
        x = 60 + i * 274
        pdf.setFillColor(HexColor("#edf5f6"))
        pdf.rect(x, 430, 266, 73, fill=1, stroke=0)
        text(x + 15, 464, value, 21, JADE, True)
        text(x + 15, 443, description, 10.5)
    text(60, 396, "Results over 1,500 timesteps per model", 14, INK, True)
    for pos, label in zip(
        [60, 385, 510, 687, 865],
        ["Reference input", "Max head", "Head RMSE", "Recharge RMSE", "Volume error"],
    ):
        text(pos, 367, label, 10, INK, True, pos != 60)
    for pos, unit in zip([385, 510, 687, 865], ["mm", "mm", "m³/s per reach", "% of native volume"]):
        text(pos, 352, unit, 9, MUTED, right=True)
    rule(344)
    for j, (name, label) in enumerate(
        [
            ("Sfr2weltab", "NWT   /   Sfr2weltab"),
            ("testsfr2", "2005   /   testsfr2"),
            ("rectangular", "2005   /   Tabulated, rectangular"),
            ("eight_point", "2005   /   Tabulated, eight-point"),
        ]
    ):
        stats = cases[name]
        m = stats["metrics"]
        y = 323 - j * 27
        text(60, y, label, 10.5)
        for pos, value in zip(
            [385, 510, 687, 865],
            [
                f"{1000 * m['head_m']['max_abs']:.3f}",
                f"{1000 * m['head_m']['rmse']:.4f}",
                f"{m['reach_recharge_m3_s']['rmse']:.3e}",
                f"{100 * stats['relative_volume_error']:.6f}",
            ],
        ):
            text(pos, y, value, 10.5, right=True)
        rule(y - 8)
    text(60, 206, "How to read the checks", 13, INK, True)
    text(
        60,
        183,
        "Head errors compare all 700 cells. Recharge uses the binary STREAM LEAKAGE record under the 100 reaches.",
    )
    text(
        60,
        165,
        f"In the rectangular case, {blank_rows} gage rows show zero storage and recharge while the binary file reports recharge.",
    )
    text(
        60,
        147,
        f"All binary records are included. The largest single reach recharge difference was {worst_rate:.4g} m³/s.",
    )
    text(60, 112, "Scope of the published cases", 13, INK, True)
    text(
        60,
        90,
        "One convertible layer, LPF or UPW, instantaneous channel routing and optional transient unsaturated flow.",
    )
    text(
        60,
        72,
        f"{compiled}The numerical comparisons ran on {data['device'].upper()}. See docs/SFR2.md for limits,",
    )
    text(60, 54, "source references and reproduction commands. RMSE denotes root mean square error.")
    finish(1)
    pdf.drawImage(str(folder / "coupled.png"), 7, 37, 922, 624, preserveAspectRatio=True)
    finish(2)
    pdf.drawImage(str(folder / "analytical.png"), 0, 213, 936, 450, preserveAspectRatio=True)
    rule(210)
    a = data["analytical"]
    text(60, 183, "Analytical results", 14, INK, True)
    text(
        60,
        160,
        f"The largest depth difference over {a['ratings']} steady ratings was {a['max_depth_m']:.3g} m. "
        "The wetting front arrives after " + f"{a['front_arrival_s'] / 86400:.3f} days.",
    )
    text(
        60,
        142,
        "Recharge begins in the third daily step. The maximum difference in water volume above residual moisture",
    )
    text(
        60,
        124,
        f"was {a['max_storage_m3']:.3g} m³. Once the water table rises, the storage check is conditional on its height.",
    )
    text(60, 93, "Short coupled runs", 13, INK, True)
    text(
        60,
        72,
        "Each reference engine ran 18 combinations of ICALC and ISFROPT. Only methods 1 and 2 use unsaturated flow.",
    )
    text(
        60,
        54,
        "The largest head difference among those runs was "
        + f"{max(data[k]['max_head_m'] for k in ('small_mf2005', 'small_nwt')):.3g} m.",
    )
    finish(3)
    if extended:
        info = json.loads((folder / "extensions.json").read_text())
        _extensions(folder, info["device"].upper())
        for page, name in enumerate(("layered.png", "refined.png"), 4):
            pdf.drawImage(str(folder / name), 7, 37, 922, 624, preserveAspectRatio=True)
            finish(page)
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("benchmark_results/sfr2"))
    parser.add_argument("--pdf", type=Path, default=Path("docs/sfr2_validation.pdf"))
    args = parser.parse_args()
    with mpl.rc_context(
        {"text.color": INK, "axes.labelcolor": INK, "font.size": 10.0, "axes.titlecolor": INK}
    ):
        device = json.loads((args.path / "results.json").read_text())["device"].upper()
        _long(args.path, device)
        _short(args.path, device)
        _report(args.path, args.pdf)
