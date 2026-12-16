# SPDX-License-Identifier: AGPL-3.0-or-later
"""Transient well beside an ideal stream. Compare to the image well and Glover-Balmer."""

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc, exp1

from DARCY_WARP_PACKAGE import (
    GridBuilder,
    LocalFlowSolver,
    RectilinearGrid,
    WarpDarcySolver3D,
)

METHODS = ("rectilinear", "blocks", "quadtree")
EXTENT = (-406.25, -1606.25, 1593.75, 1593.75)
WELL = (0.0, 0.0)
RATE = 200.0  # m³/day pumped
T = 100.0  # m²/day
S = 0.001  # dimensionless
DURATION = 0.5  # days


def layout(method, well_size=12.5):
    """Resolve the source and keep one straight line of specified heads."""
    west, south, _, north = EXTENT
    builder = GridBuilder(extent=EXTENT, base_size=100.0)
    builder.refine_points([WELL], cell_size=well_size, radius=100.0)
    builder.refine_lines([[(west, south), (west, north)]], cell_size=50.0, buffer=40.0)
    return builder.build(method=method, block_size=2)


@dataclass
class PumpingRun:
    grid: object
    conductance: np.ndarray
    wells: list
    heads: np.ndarray
    depletion: np.ndarray
    residual: np.ndarray
    left: np.ndarray
    right: np.ndarray
    face_flow: np.ndarray

    def analytical(self):
        """Evaluate both equations at the observation centres and the stream face."""
        xy = centres(self.grid)
        source = xy[self.wells[0][0][1:]]
        distance = source[0] - EXTENT[0]
        image = source - [2 * distance, 0.0]
        targets = source + np.array([[50.0, 0.0], [-50.0, 0.0], [0.0, 50.0], [0.0, -50.0]])
        coords = xy.reshape(-1, 2)
        obs = np.array([np.argmin(np.linalg.norm(coords - p, axis=1)) for p in targets])
        times = np.linspace(0.0, DURATION, len(self.heads) + 1)[1:]
        factor = S / (4 * T * times)
        real_r2 = np.sum((coords[obs] - source) ** 2, axis=1)
        image_r2 = np.sum((coords[obs] - image) ** 2, axis=1)
        exact = (
            RATE / (4 * np.pi * T) * (exp1(factor[:, None] * real_r2) - exp1(factor[:, None] * image_r2))
        )
        drawdown = -self.heads.reshape(len(self.heads), -1)[:, obs]
        return drawdown, exact, RATE * erfc(distance * np.sqrt(factor))


def centres(grid):
    if isinstance(grid, RectilinearGrid):
        return np.stack(np.meshgrid(grid.x_centres, grid.y_centres), axis=-1)
    return grid.centres


def run(method, device="cpu", *, steps=20, well_size=12.5):
    """Advance through half a day, retaining results for each MF6 comparison."""
    dt = DURATION / steps
    grid = layout(method, well_size)
    x = centres(grid)[..., 0]
    # A fixed stage at the west face of every boundary cell. Using the
    # half-cell resistance keeps the same stream line across level changes.
    if isinstance(grid, RectilinearGrid):
        dx, dy = grid.delr[None, :], grid.delc[:, None]
    else:
        dx, dy = grid.widths.T
    west = np.isclose(x - dx / 2, EXTENT[0], atol=1.0e-10, rtol=0.0)
    conductance = np.where(west, 2 * T * dy / dx, 0.0)[None, ...]
    fixed = np.zeros_like(conductance, dtype=bool)
    wells = grid.well_entries([(*WELL, 0, -RATE)])
    if isinstance(grid, RectilinearGrid):
        zero = np.zeros(fixed.shape)
        k = zero + T / 10.0
        with WarpDarcySolver3D(
            **grid.solver_kwargs, nz=1, device=device, implementation="fast", formulation="mf6_6_6_2_npf"
        ) as solver:
            solver.build_from_layers(
                z_interfaces=np.stack([zero[0] + 10.0, zero[0]]),
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=np.ones_like(zero),
                bc_mask=fixed,
                bc_values=zero,
                initial_head=zero,
                wel_entries=wells,
                ghb_conductance=conductance,
                ghb_head=zero,
            )
            solver.enable_water_receipts()
            heads, info = solver.solve_transient_npf(
                dt=[dt] * steps, head_prev=zero, ss=S / 10.0, sy=0.0
            )
            if info["accepted_steps"] != steps:
                raise RuntimeError("Incomplete pumping history")
            receipts = [
                solver.accepted_water_receipt(head=h, info=p)
                for h, p in zip(heads, info["periods"], strict=True)
            ]
        depletion = [r.source_components["ghb"].injection_rate.sum() for r in receipts]
        residual = [np.max(np.abs(r.cell_residual_rate)) for r in receipts]
        ids = np.arange(fixed.size).reshape(x.shape)
        left = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
        right = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
        flow = [np.r_[r.qx_rate[0, :, 1:-1].ravel(), r.qy_rate[0, 1:-1, :].ravel()] for r in receipts]
    else:
        solver = LocalFlowSolver(grid, z_interfaces=[10.0, 0.0], kx=T / 10.0, fixed=fixed, device=device)
        left, right = solver.faces.left, solver.faces.right
        heads, depletion, residual, flow = [], [], [], []
        ghb = [(p, conductance[p], 0.0) for p in zip(*np.nonzero(conductance))]
        h = np.zeros(fixed.shape)
        for _ in range(steps):
            step = solver.solve(head_prev=h, dt=dt, ss=S / 10.0, ghb_entries=ghb, wel_entries=wells)
            h = step.head
            heads.append(h)
            depletion.append(step.budget["GHB"].sum())
            residual.append(np.max(np.abs(step.residual)))
            flow.append(step.face_flow)
    return PumpingRun(
        grid,
        conductance,
        wells,
        np.array(heads),
        np.array(depletion),
        np.array(residual),
        left,
        right,
        np.array(flow),
    )


if __name__ == "__main__":
    for method in METHODS:
        result = run(method)
        drawdown, exact, depletion = result.analytical()
        print(f"{method} ({result.conductance.size} cells) at {DURATION} days")
        print(f"  Max drawdown error {np.max(abs(drawdown[-1] / exact[-1] - 1)):.3%}")
        print(f"  Stream depletion {result.depletion[-1]:.4f} vs {depletion[-1]:.4f} m³/day")
