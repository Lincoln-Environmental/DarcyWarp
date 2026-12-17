# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render the measured arrays from examples.refined_validation as a PDF."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from DARCY_WARP_PACKAGE.validation.refined_cases import METHODS, regional_grid

ink = "#112F45"
muted = "#435F70"
teal = "#00776F"
amber = "#BB5522"
blue = "#4169A2"
mist = "#E9F4F3"
rule = "#D1E0E4"
names = ["Rectilinear", "Blocks", "Quadtree"]
colors = [blue, amber, teal]
width = 612
height = 792
margin = 43
span = width - 2 * margin
for font, suffix in (("Book", ""), ("Bold", "-Bold")):
    pdfmetrics.registerFont(
        TTFont(
            font, str(Path(mpl.get_data_path()) / "fonts/ttf" / ("DejaVuSans" + suffix + ".ttf"))
        )
    )
mpl.rcParams.update(
    {
        "font.size": 10.5,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": rule,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 11,
        "axes.titlesize": 12,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "grid.color": rule,
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "legend.fontsize": 9.3,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    }
)


def render(directory, output):
    folder = Path(directory)
    meta = json.loads((folder / "metrics.json").read_text())
    records = [meta[m] for m in METHODS]
    arrays = [dict(np.load(folder / (m + ".npz"))) for m in METHODS]
    q = arrays[2]
    c = canvas.Canvas(str(output), pagesize=(width, height), pageCompression=1, invariant=True)
    c.setTitle("DarcyWarp  |  Grid refinement validation")
    c.setAuthor("DarcyWarp")

    def text(x, y, s, size=10, color=ink, bold=False, right=False):
        c.setFillColor(HexColor(color))
        font = "Bold" if bold else "Book"
        c.setFont(font, size)
        (c.drawRightString if right else c.drawString)(x, height - y, s)

    def paragraph(y, body, size=10.4, col=muted, leading=15, x=margin, w=span):
        for line in simpleSplit(body, "Book", size, w):
            text(x, y, line, size, col)
            y += leading
        return y

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, height - y - h, w, h, stroke=0, fill=1)

    def page(n, topic, title, body):
        c.bookmarkPage(topic)
        c.addOutlineEntry(title, topic)
        rect(margin, 29, 23, 4, teal)
        text(margin + 31, 35, "DARCYWARP    /    GRID REFINEMENT", 9, teal, True)
        text(width - margin, 35, topic.upper(), 9, muted, True, True)
        text(margin, 81, title, 23, ink, True)
        y = paragraph(108, body, 11.0, muted, 16)
        if y > 157:
            raise ValueError(f"Long subtitle on page {n}")
        rect(margin, 749, span, 0.65, rule)
        text(
            margin,
            768,
            f"VALIDATION    /    WARP {meta['warp']}     •     {meta['device'].upper()}     •     FP64     •     MODFLOW 6.6.2",
            8,
            muted,
            True,
        )
        text(width - margin, 768, f"{n:02d}  /  08", 8, teal, True, True)

    def chart(fig, y, h):
        buf = BytesIO()
        fig.set_size_inches(8.2, 8.2 * h / span)
        fig.savefig(buf, format="png", dpi=220, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        c.drawImage(ImageReader(buf), margin, height - y - h, width=span, height=h)

    def table(y, headers, rows, ends):
        rect(margin, y, span, 24, ink)
        for j, (s, x) in enumerate(zip(headers, ends, strict=True)):
            text(margin + x, y + 16, s, 8.6, "#FFFFFF", True, j > 0)
        for i, row in enumerate(rows):
            t = y + 24 + 24 * i
            if i % 2 == 0:
                rect(margin, t, span, 24, "#F0F5F7")
            for j, (s, x) in enumerate(zip(row, ends, strict=True)):
                text(margin + x, t + 16, str(s), 9.3, ink, j == 0, j > 0)

    def note(y, title, body):
        lines = simpleSplit(body, "Book", 9.8, span - 28)
        h = 35 + 14 * len(lines)
        if y + h > 740:
            raise ValueError(f"{title} exceeds page")
        rect(margin, y, span, h, mist)
        rect(margin, y, 3, h, teal)
        text(margin + 14, y + 18, title, 10, teal, True)
        paragraph(y + 35, body, 9.8, ink, 14, margin + 14, span - 28)

    def fmt(x):
        return f"{x:.2e}"

    def sub(nrows=1, ncols=2, **kwargs):
        return plt.subplots(nrows, ncols, layout="constrained", **kwargs)

    def pair(ax, x, obs, ref, title, label="MODFLOW 6", xlabel="Elapsed time (h)"):
        ax.plot(x, ref, color=ink, lw=1.6, label=label)
        ax.plot(x, obs, "o", color=teal, mfc="white", mew=1.7, ms=6, label="DarcyWarp")
        ax.set_title(title)
        ax.set_xlabel(xlabel)

    def legend(ax):
        ax.legend(loc="best", handlelength=1.7, labelspacing=0.4)

    def subtitle(y, title):
        text(margin, y, title, 12, ink, True)

    page(
        1,
        "Groundwater",
        "Grid refinement validation",
        "All three grids reproduced the pumping response beside an ideal stream. At 12 hours, drawdown error stayed below 1.4% and stream depletion error stayed below 0.9% on the tested meshes.",
    )
    fig, ax = sub()
    t = np.arange(1, 81) * 0.15
    for j, (a, k, label) in enumerate(
        zip(ax, [0, 8], ["Drawdown east of well (m)", "Stream depletion (m³/day)"], strict=True)
    ):
        for ix, (name, d, color, mark) in enumerate(zip(names, arrays, colors, "os^", strict=True)):
            v = d["pumping"]
            if ix == 0:
                a.plot(t, v[:, 4 if not j else 9], color=ink, label="Analytical", lw=1.8)
            a.plot(
                t,
                v[:, k],
                mark,
                markevery=(ix + 1, 6),
                color=color,
                mfc="white",
                mew=1.4,
                ms=5,
                label=name,
            )
        a.set(title=label, xlabel="Time since pumping began (h)", xlim=(0, 12.3))
        if j == 0:
            a.legend(loc="lower right", handlelength=1.7)
    chart(fig, 159, 202)
    paragraph(
        379,
        "Lines show the Theis image-well and Glover–Balmer solutions. Symbols sample 80 backward Euler steps. The eastern observation lies about 50 m from the well.",
        9.4,
    )
    subtitle(431, "At the final time")
    table(
        444,
        ["Mesh", "Drawdown error", "Stream loss (m³/day)", "Loss error"],
        [
            [
                name,
                f"{100 * r['pumping'][0]:.3f}%",
                f"{a['pumping'][-1, 8]:.4f}",
                f"{100 * r['pumping'][1]:.3f}%",
            ]
            for name, a, r in zip(names, arrays, records, strict=True)
        ],
        [10, 228, 391, 515],
    )
    paragraph(
        563,
        "The well pumps 200 m³/day at 406.25 m from a fixed-stage stream. Transmissivity is 100 m²/day, storativity is 0.001 and the target well spacing is 12.5 m. Drawdown error is the maximum relative error over four observation cells. The exact stream loss is 39.7812 m³/day.",
    )
    note(
        640,
        "How to read the comparisons",
        "The analytical solutions test the physical response. The live MF6 comparisons on the following pages use identical grids to isolate differences between implementations. All numerical results here use Warp on the CPU.",
    )
    c.showPage()

    page(
        2,
        "Transient coupling",
        "A changing pumping cycle",
        "Six three-hour periods change pumping, stream stage, solute input and temperature. DarcyWarp and MF6 track the same pressure and transport responses in the lower-layer well cell.",
    )
    fig, axs = sub(2, 2)
    x = np.arange(1, 7) * 3.0
    a = axs.flat[0]
    a.step(
        np.r_[0, x],
        np.r_[q["hydraulic_forcing"][0, 1], q["hydraulic_forcing"][:, 1]],
        where="pre",
        c=amber,
    )
    a.set_xticks(np.arange(0, 19, 3))
    a.set(title="Imposed withdrawal (m³/day)", xlabel="Elapsed time (h)", ylim=(0, 2.3))
    for j, title in enumerate(
        ["Hydraulic head (m)", "Concentration (mass/m³)", "Temperature (°C)"]
    ):
        a = axs.flat[j + 1]
        pair(a, x, q["transient"][j], q["native"][j], title)
        a.set_xticks(x)
    legend(axs.flat[1])
    chart(fig, 153, 300)
    paragraph(
        471,
        "The plots show the quadtree well. The stream is a general-head boundary with stages from 3.60 to 4.30 m. The table covers all cells and all six endpoints.",
        9.5,
    )
    subtitle(517, "Largest absolute difference from MF6")
    table(
        529,
        ["Mesh", "Head (m)", "Concentration (mass/m³)", "Temperature (°C)"],
        [[name, *map(fmt, r["changing"])] for name, r in zip(names, records, strict=True)],
        [10, 177, 368, 515],
    )
    note(
        647,
        "Storage convention",
        "This case uses the MF6 interval convention for elastic storage. It reconstructs the starting water volume from the ending saturation and accepted storage flux. The equilibrated option separately carries inventory between intervals.",
    )
    c.showPage()

    page(
        3,
        "Stream routing",
        "A pulse moves downstream",
        "The routed channel receives water at 50 m³/day. Inflow concentration rises from 0.1 to 1 and temperature from 10 to 20°C. Each reach mixes the incoming water and exchanges water with the aquifer.",
    )
    fig, ax = sub()
    for j, (a, label) in enumerate(
        zip(ax, ["Concentration (mass/m³)", "Temperature (°C)"], strict=True)
    ):
        for i, color in zip([0, 1, 5], [blue, teal, amber], strict=True):
            a.plot(
                q["distance"],
                q["channel_native"][j, i],
                color=color,
                label=f"{(i + 1) * 86.4:.1f} s",
            )
            a.plot(
                q["distance"], q["channel"][j, i], "o", mfc="white", mew=1.4, ms=4.8, color=color
            )
        a.set(title=label, xlabel="Distance along channel (m)")
        a.legend(loc="lower left")
    chart(fig, 158, 209)
    paragraph(
        385,
        "Quadtree reach centres. MF6 SFT and SFE are shown as lines, DarcyWarp as open circles. The temperature comparison uses sensible heat advection with zero streambed thermal conduction.",
        9.5,
    )
    subtitle(435, "Largest absolute difference over all reaches and times")
    table(
        449,
        ["Mesh", "Reaches", "Concentration (mass/m³)", "Temperature (°C)"],
        [
            [name, len(a["distance"]), *map(fmt, r["channel"][-2:])]
            for name, a, r in zip(names, arrays, records, strict=True)
        ],
        [10, 162, 355, 515],
    )
    paragraph(
        569,
        "A second run steepened the bed slope from 0.001 to 0.045, producing both gaining and losing reaches. Across the three meshes, the largest difference from MF6 stayed below 1.2 × 10⁻¹¹ in stream concentration and 1.4 × 10⁻¹⁰°C in reach temperature.",
    )
    note(
        642,
        "A separate reservoir check",
        "At constant volume V and throughput Q, the first reach approaches its inflow concentration by the factor V / (V + Q Δt) each implicit step. The local grids reproduce that recurrence to within 10⁻¹⁰ for a unit input.",
    )
    c.showPage()

    page(
        4,
        "Water inventory",
        "Recharge and sharp releases",
        "The unconfined test starts with 5 m of saturated thickness. Recharge adds 10 mm/day for eight days. Both 1 m and 10 m base grids now pass the same mobile storage check.",
    )
    fig, ax = sub()
    x = np.arange(1, 9)
    for j, title in enumerate(["Concentration (mass/m³)", "Temperature (°C)"]):
        pair(
            ax[j],
            x,
            q["recharge"][:, 1, j + 1],
            q["recharge"][:, 0, j + 1],
            title,
            "Analytical",
            "Day",
        )
        ax[j].set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    legend(ax[0])
    chart(fig, 152, 185)
    paragraph(
        357,
        "Quadtree means on the 10 m base grid. For recharge R and elapsed days t, C = (1.5 × 0.4 + R t) / (1.5 + R t). The equivalent heat balance mixes 20°C water into a 10°C aquifer. MF6 differences stayed below 1.7 × 10⁻¹⁰ in concentration and 1.2 × 10⁻⁹°C.",
    )
    subtitle(422, "One-hour pulse test at a refinement transition")
    table(
        436,
        ["Mesh", "XT3D min C", "Limited min C", "XT3D min °C", "Limited min °C"],
        [
            [name, f"{m[0][0]:.6f}", f"{m[1][0]:.6f}", f"{m[0][1]:.6f}", f"{m[1][1]:.6f}"]
            for name, m in zip(names, [r["minima"] for r in records], strict=True)
        ],
        [10, 184, 297, 402, 515],
    )
    paragraph(
        557,
        "The release starts at concentration 1 and 20°C in one cell, surrounded by 0 and 10°C water. MF6 and DarcyWarp agree on the small XT3D undershoot. The optional limiter constrains the shared face transfer and removes the undershoot.",
    )
    note(
        637,
        "Conservation check",
        "The bounded runs closed to within 2.1 × 10⁻¹⁴ mass units and 7.2 × 10⁻¹⁰ W. In a separate drain–dry–rewet test, a load applied while dry remained in the cell and dissolved when the water returned.",
    )
    c.showPage()

    page(
        5,
        "Solute transport",
        "A plume crosses the fine cells",
        "The Gaussian pulse moves 7 m in seven days. Limited MUSCL reconstruction keeps the peak closer to the analytical solution on all three meshes, reducing the area-weighted RMS error by more than 60%.",
    )
    fig, axs = sub(1, 3, sharey=True)
    for a, data, name in zip(axs, arrays, names, strict=True):
        x, y, _exact, donor, muscl = data["plume"]
        xx = np.linspace(4, 16, 300)
        sigma = np.sqrt(0.85**2 + 2 * 0.012 * 7)
        a.plot(
            xx,
            0.85 / sigma * np.exp(-0.5 * ((xx - 11.0) / sigma) ** 2),
            color=ink,
            lw=1.7,
            label="Analytical",
        )
        # Use the centres of the first cells intersected north of y=2 m.
        ind = []
        for xx in np.unique(x):
            options = np.flatnonzero(x == xx)
            ind.append(options[abs(y[options] - 2.0001).argmin()])
        a.plot(x[ind], donor[ind], ":", color=amber, label="Upwind")
        a.plot(x[ind], muscl[ind], "o", color=teal, mfc="white", ms=4, mew=1.3, label="MUSCL")
        a.set(
            title=name,
            xlabel="Distance east (m)",
            xlim=(5, 16),
            ylim=(-0.02, 0.99),
            xticks=[6, 9, 12, 15],
        )
    axs[0].set_ylabel("Concentration (mass/m³)")
    axs[0].legend(loc="upper left", fontsize=8.7, handlelength=1.2)
    chart(fig, 153, 211)
    paragraph(
        383,
        "Plots sample cell centres nearest the middle of the strip. The error calculation uses every cell. The infinite-strip solution has centre 4 + v t and variance 0.85² + 2 D t, with v = 1 m/day and D = 0.012 m²/day.",
        9.5,
    )
    subtitle(441, "Area-weighted RMS error after 160 time steps")
    table(
        454,
        ["Mesh", "Upwind", "MUSCL", "Reduction"],
        [
            [name, f"{u:.5f}", f"{v:.5f}", f"{100 * (1 - v / u):.1f}%"]
            for name, (u, v) in zip(names, [r["plume"] for r in records], strict=True)
        ],
        [10, 244, 368, 515],
    )
    paragraph(
        575,
        "The finest cells lie around (8, 2) m, between the starting and final centres. The upwind solution spreads the plume more than the specified physical dispersion. The higher-order scheme still smooths the peak.",
    )
    note(
        648,
        "Particle travel time",
        "Three particles released at different transverse positions crossed the two resolution transitions on each local mesh. After ten days, their displacements agreed with v t = 10 m within 10⁻⁹ m. Reversing the flow returned them to their release points.",
    )
    c.showPage()

    page(
        6,
        "Anisotropy",
        "Rotated spreading and heat flow",
        "A rotated tensor stretches a circular pulse along a diagonal. A separate steady test changes the conductivity at a material interface. Both tests use independent analytical solutions.",
    )
    fig, axs = sub()
    x, y, _ex, c1, _t1, slab, temperature = q["tensor"]
    a = axs[0]
    xx, yy = np.meshgrid(np.linspace(3.5, 10.5, 151), np.linspace(2.5, 9.5, 151))
    pos = np.stack([xx - 7, yy - 6], axis=-1)
    cov = np.eye(2) + 2 * 172800.0e-6 * np.array([[2.0, 0.9], [0.9, 1.0]])
    curve = np.exp(-0.5 * np.einsum("...i,ij,...j->...", pos, np.linalg.inv(cov), pos)) / np.sqrt(
        np.linalg.det(cov)
    )
    levels = [0.05, 0.2, 0.45, 0.6]
    a.contour(xx, yy, curve, levels=levels, colors=ink, linewidths=1.5)
    a.tricontour(x, y, c1, levels=levels, colors=amber, linestyles="--", linewidths=1.6)
    a.set(
        title="Solute at 48 h",
        xlabel="East (m)",
        ylabel="North (m)",
        xlim=(3.2, 10.8),
        ylim=(2.1, 9.9),
        aspect="equal",
    )
    a.legend(
        handles=[
            Line2D([0], [0], color=ink, label="Analytical"),
            Line2D([0], [0], color=amber, ls="--", label="DW"),
        ],
        loc="lower right",
        fontsize=8.0,
    )
    a = axs[1]
    idx = np.argsort(x)
    a.plot(x[idx], slab[idx], color=ink, label="Analytical")
    a.plot(x, temperature, "o", mfc="white", ms=4.8, mew=1.1, c=teal, label="DarcyWarp")
    a.axvline(8, color=amber, lw=1.2, ls="--")
    a.set(
        title="Steady temperature (°C)", xlabel="East (m)", xlim=(0, 16), xticks=[0, 4, 8, 12, 16]
    )
    legend(a)
    chart(fig, 149, 230)
    paragraph(
        398,
        "Quadtree results. Left, contours at 0.05, 0.20, 0.45 and 0.60. Right, two materials in series with normal conductivities of 1 and 3 W/(m K). The interface follows a cell edge.",
        9.5,
    )
    subtitle(448, "Errors against the Gaussian and thermal resistance solutions")
    table(
        461,
        ["Mesh", "Solute RMS¹", "Heat RMS¹", "Slab max. (°C)"],
        [
            [name, f"{100 * s:.3f}%", f"{100 * t:.3f}%", fmt(e)]
            for name, (s, t, e) in zip(names, [r["tensor"] for r in records], strict=True)
        ],
        [10, 230, 359, 515],
    )
    paragraph(
        579,
        "¹ RMS as a fraction of the initial amplitude. Normalised heat and concentration use matched diffusivities. The covariance is I + 2 D t with Dxx = 2, Dyy = 1 and Dxy = 0.9 in units of 10⁻⁶ m²/s. The finite box has insulated sides.",
        9.6,
    )
    note(
        648,
        "Interpreting the slab test",
        "A constant heat flux gives a temperature drop proportional to the cumulative resistance. Local-grid errors peak near the split faces. The largest absolute temperature difference was below 0.006°C.",
    )
    c.showPage()

    page(
        7,
        "Regional case",
        "Three wells beside a routed stream",
        "A two-layer, 10 × 6 km aquifer has spatially varying conductivity. Three lower-layer wells withdraw 2,050 m³/day in total. The stream follows a diagonal line through the upper layer.",
    )
    fig, axs = sub(1, 3)
    for a, name, method in zip(axs, names, METHODS, strict=True):
        g, line, wells = regional_grid(method, 200.0)
        if method == "rectilinear":
            x, y = np.meshgrid(g.x_centres, g.y_centres)
            centres = np.stack([x.ravel(), y.ravel()], axis=1)
            widths = np.stack(np.meshgrid(g.delr, g.delc), axis=-1).reshape(-1, 2)
        else:
            centres, widths = g.centres, g.widths
        vertices = centres[:, None, :] + widths[:, None, :] * np.array(
            [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]
        )
        a.grid(False)
        a.add_collection(
            PolyCollection(
                vertices / 1000.0, facecolors="white", edgecolors="#5F7D90", linewidths=0.21
            )
        )
        a.plot(*np.array(line).T / 1000.0, lw=2.1, color=teal)
        a.plot(*np.array(wells).T / 1000.0, "o", ms=5.0, color=amber, mec="white", mew=0.65)
        a.set(
            title=name,
            xlabel="East (km)",
            xlim=(0, 10),
            ylim=(0, 6),
            xticks=[0, 5, 10],
            yticks=[0, 3, 6],
            aspect="equal",
        )
    axs[0].set_ylabel("North (km)")
    chart(fig, 151, 161)
    paragraph(
        326,
        "The meshes use a 200 m base size, 100 m near the stream and 50 m around the wells. Teal marks the channel. Orange points locate the pumps.",
        9.6,
    )
    subtitle(380, "Regional MF6 head comparison and scalar budgets")
    table(
        394,
        ["Mesh", "Cells", "Reaches", "Max. Δh (m)", "Mass error¹", "Energy (W)"],
        [
            [
                n,
                f"{r['cells']:,}",
                r["reaches"],
                fmt(r["mf6_head"]),
                fmt(r["solute_error"]),
                fmt(r["energy_error"]),
            ]
            for n, r in zip(names, [r["regional"] for r in records], strict=True)
        ],
        [9, 153, 225, 327, 421, 518],
    )
    paragraph(
        514,
        "¹ Maximum absolute relative solute mass error. Energy is the maximum absolute power imbalance. Both use five 30-day steps on steady groundwater, with prescribed stream concentration and temperature. The regional MF6 comparison covers groundwater head.",
    )
    paragraph(
        578,
        "Each DarcyWarp grid has its own matched MF6 grid. The minimum head ranged from 22.87 to 22.91 m across layouts. Grid choice affects well-cell averages and the number of routed reaches.",
    )
    note(
        650,
        "Choosing a layout",
        "The quadtree used 74% fewer cells than the rectilinear grid for this footprint. For a new site, check drawdown and breakthrough at fixed observation coordinates as the spacing decreases.",
    )
    c.showPage()

    timing = json.loads((folder / "timing.json").read_text())
    if [r["method"] for r in timing] != list(METHODS) or any(
        r["device"] != meta["device"] for r in timing
    ):
        raise ValueError("Benchmark and validation devices or meshes differ")
    build = json.loads((folder / "cuda.json").read_text())
    page(
        8,
        "Execution and scope",
        "Repeated steps and verification",
        "Repeated solute and heat advances on steady water reuse the face operator and keep the active fields on the Warp device. Each later step returns compact solver and balance diagnostics.",
    )
    subtitle(172, "Median milliseconds per paired step")
    table(
        185,
        ["Mesh", "Cells", "Individual", "Batched", "Time saved"],
        [
            [
                name,
                f"{r['cells']:,}",
                f"{r['individual_ms']:.2f}",
                f"{r['resident_ms']:.2f}",
                f"{100 * (1 - r['resident_ms'] / r['individual_ms']):.1f}%",
            ]
            for name, r in zip(names, timing, strict=True)
        ],
        [10, 179, 289, 397, 515],
    )
    paragraph(
        304,
        f"Each timing is the median of {timing[0]['repeats']} warmed runs of {timing[0]['steps']} paired transport and heat steps. The benchmark uses a 16 × 4 m strip, 600 s steps and a {timing[0]['size']} m base size. Synchronisation brackets each run. Setup and compilation are excluded. The largest endpoint difference was {max(r['max_error'] for r in timing):.2e}.",
    )
    subtitle(390, "Additional verification")
    for i, (tag, body) in enumerate(
        [
            (
                "Sensitivities",
                "Centred finite differences check groundwater, heat and solute derivatives on the two local grids. Routed flow includes the downstream channel response.",
            ),
            (
                "Regridding",
                "The tests move committed water, solute and energy between mesh types at a time boundary and advance the new model.",
            ),
            (
                "Execution",
                "Both CSR and hybrid sparse layouts reproduced individually audited steps. The confined series also matched MF6 on both local grids.",
            ),
        ]
    ):
        y = 417 + i * 52
        text(margin, y, tag, 10, teal, True)
        paragraph(y, body, 9.7, muted, 13.5, margin + 106, span - 106)
    subtitle(583, "Reference and reproducibility")
    paragraph(
        605,
        f"The driver verified the executable digest before running MODFLOW 6.6.2 with FloPy {meta['flopy']}. The repository includes the arrays, metrics, benchmark settings and plotting code. Use examples.refined_validation to regenerate the comparison fields.",
        9.7,
    )
    text(margin, 657, "SHA-256   " + meta["sha256"], 8.3, muted)
    note(
        673,
        "Hardware coverage",
        f"{len(build['cubin_bytes'])} Warp modules compiled and assembled for {build['architecture'].upper()}. "
        + (
            "No CUDA device was available for numerical validation or timing. These timings describe this CPU run only."
            if meta["device"] == "cpu"
            else f"The measured runs used {meta['device']}."
        ),
    )
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output)
