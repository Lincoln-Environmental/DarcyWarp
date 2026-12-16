# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare a pumping well beside a stream on four layouts, in metres and days.

The stream has constant stage and a fully connected bed, modelled as an
integrated linear boundary (not routed). Run as python -m examples.grid_refinement.
"""

from time import perf_counter
import numpy as np

from DARCY_WARP_PACKAGE import GridBuilder, RectilinearGrid, WarpDarcySolver3D
from DARCY_WARP_PACKAGE.local_refinement import LocalConfinedSolver


STREAM = [(150.0, 230.0), (570.0, 410.0), (760.0, 620.0), (1120.0, 720.0), (1450.0, 980.0)]
WELL = (831.25, 531.25)
T = 200.0  # m²/day
PUMPING = 500.0  # m³/day
BED = 0.4  # bed K times width divided by thickness, m/day


def run(grid, device):
    """Solve drawdown relative to initial head and stream stage, both zero."""
    local = not isinstance(grid, RectilinearGrid)
    if local:
        shape = (grid.n,)
        lengths = np.zeros(shape)
        for i, a, b in grid.intersect_line(STREAM):
            lengths[i] += b - a
        x = grid.centres[:, 0]
        dx, dy = grid.widths.T
        edge = np.isclose(x - dx / 2, 0.0) | np.isclose(x + dx / 2, 1600.0)
        side = np.where(edge, 2 * T * dy / dx, 0.0)
    else:
        shape = (1, grid.ny, grid.nx)
        lengths = np.zeros(shape)
        for row, col, a, b in grid.intersect_line(STREAM):
            lengths[0, row, col] += b - a
        side = np.zeros(shape)
        for col in (0, -1):
            side[0, :, col] = 2 * T * grid.delc / grid.delr[col]
    # Locate zero-head boundaries at the same two physical faces on
    # every grid, even where several refinement levels meet an edge.
    fixed = np.zeros(shape, dtype=bool)
    conductance = BED * lengths + side
    rate = np.zeros(shape)
    well = grid.world_to_cell(*WELL)
    well = well if local else (0, *well)
    rate[well] = -PUMPING
    start = perf_counter()
    if local:
        solver = LocalConfinedSolver(
            grid, transmissivity=T, fixed=fixed, conductance=conductance, device=device
        )
        result = solver.solve(prescribed=0.0, source=rate)
        head, iterations = result.head, result.iterations
    else:
        with WarpDarcySolver3D(
            **grid.solver_kwargs, nz=1, formulation="mf6_6_6_2_npf", implementation="fast", device=device
        ) as solver:
            k = np.full(shape, T / 10.0)
            solver.build_from_layers(
                z_interfaces=np.stack([k[0] * 0.0 + 10.0, k[0] * 0.0]),
                active=np.ones(shape),
                bc_mask=fixed,
                bc_values=np.zeros(shape),
                initial_head=np.zeros(shape),
                kx_field=k,
                ky_field=k,
                kz_field=k,
                wel_entries=[(well, -PUMPING)],
                ghb_conductance=conductance,
                ghb_head=0.0,
            )
            head, info = solver.solve(acceptance_mode="independent")
            if not info["converged"]:
                raise RuntimeError(info["stop_reason"])
            iterations = info["krylov_iterations"]
    return dict(
        cells=head.size,
        length_m=float(lengths.sum()),
        drawdown_m=float(-head[well]),
        stream_loss_m3_day=float(-(BED * lengths * head).sum()),
        iterations=iterations,
        seconds=perf_counter() - start,
    )


def layouts():
    builder = GridBuilder(extent=(0.0, 0.0, 1600.0, 1200.0), base_size=50.0)
    builder.refine_points([WELL], cell_size=12.5, radius=75.0)
    builder.refine_lines([STREAM], cell_size=12.5, buffer=25.0)
    yield "uniform fine", RectilinearGrid.uniform(nx=128, ny=96, dx=12.5)
    yield "rectilinear", builder.build()
    for method in ("blocks", "quadtree"):
        yield method, builder.build_local(method=method, block_size=2)


def plot_layouts(path):
    """Render the actual cell outlines, with the same scale and extent in every panel."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    fig.subplots_adjust(left=0.045, right=0.955, top=0.91, bottom=0.085, hspace=0.28, wspace=0.10)
    for ax, (name, grid) in zip(axes.flat, layouts(), strict=True):
        ax.set(xlim=(0, 1600), ylim=(0, 1200), aspect="equal")
        ax.set_axis_off()
        if isinstance(grid, RectilinearGrid):
            lines = [[(x, 0), (x, 1200)] for x in grid.x_edges]
            lines.extend([[(0, y), (1600, y)] for y in grid.y_edges])
            ax.add_collection(LineCollection(lines, colors="#69899b", linewidths=0.33))
            cells = grid.ny * grid.nx
        else:
            corners = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]])
            polygons = grid.centres[:, None, :] + grid.widths[:, None, :] * corners
            ax.add_collection(
                PolyCollection(polygons, facecolors="none", edgecolors="#69899b", linewidths=0.33)
            )
            cells = grid.n
        (stream,) = ax.plot(*zip(*STREAM), color="#0060b6", lw=3, label="Stream")
        (well,) = ax.plot(
            *WELL, "o", ms=9, color="#db450c", markeredgecolor="white", label="Pumping well"
        )
        ax.set_title(name.capitalize(), loc="left", color="#0b243a", weight="bold", fontsize=13, pad=10)
        ax.set_title(f"{cells:,} cells", loc="right", color="#385571", fontsize=11, pad=10)
    fig.legend(
        handles=[stream, well], loc="lower left", bbox_to_anchor=(0.04, 0.01), ncol=2, frameon=False
    )
    fig.text(0.95, 0.035, "1,600 × 1,200 m   /   12.5 m target spacing", ha="right", color="#385571")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    for name, grid in layouts():
        print(name, run(grid, device="cpu"))
