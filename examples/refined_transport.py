# SPDX-License-Identifier: AGPL-3.0-or-later
"""Move solute and heat from a stream to a pumping well on three refined meshes."""

from dataclasses import dataclass

import numpy as np

from DARCY_WARP_PACKAGE import (
    DarcyTransport,
    GridBuilder,
    LocalFlowSolver,
    RectilinearGrid,
    WarpDarcySolver3D,
)
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties

DAY = 86400.0
DT = DAY / 8
METHODS = ("rectilinear", "blocks", "quadtree")
STREAM = [(4.25, 1.4), (5.7, 8.48)]
WELL = (8.3, 5.1)
CONCENTRATION = {"chd": 0.2, "ghb": 1.0, "wel": 0.7}
TEMPERATURE = {"chd": 12.0, "ghb": 22.0, "wel": 17.0}
PHI = 0.3
DIFFUSION = 3.0e-7
THERMAL = HeatProperties(PHI, saturated_conductivity=2.0)


@dataclass
class Case:
    grid: object
    z: np.ndarray
    fixed: np.ndarray
    start: np.ndarray
    wells: list
    conductance: np.ndarray
    stage: float = 3.95
    k: float = 4.0

    @property
    def structured(self):
        return isinstance(self.grid, RectilinearGrid)

    @property
    def ghb(self):
        return [(p, self.conductance[p], self.stage) for p in zip(*np.nonzero(self.conductance))]

    def water(self, device="cpu"):
        """Record the same stresses in m and days in native grid order."""
        if self.structured:
            with WarpDarcySolver3D(
                **self.grid.solver_kwargs,
                nz=len(self.start),
                device=device,
                implementation="fast",
                formulation="mf6_6_6_2_npf",
            ) as model:
                k = np.full_like(self.start, self.k)
                model.build_from_layers(
                    z_interfaces=self.z,
                    kx_field=k,
                    ky_field=k,
                    kz_field=k,
                    active=np.ones_like(k),
                    bc_mask=self.fixed,
                    bc_values=self.start,
                    initial_head=self.start,
                    wel_entries=self.wells,
                    ghb_conductance=self.conductance,
                    ghb_head=self.stage,
                )
                model.enable_water_receipts()
                head, info = model.solve(acceptance_mode="independent")
                return model.accepted_water_receipt(head=head, info=info)
        model = LocalFlowSolver(
            self.grid, z_interfaces=self.z, kx=self.k, fixed=self.fixed, device=device
        )
        model.enable_water_receipts()
        result = model.solve(
            prescribed=self.start,
            initial_head=self.start,
            wel_entries=self.wells,
            ghb_entries=self.ghb,
            atol=1.0e-10,
        )
        return model.accepted_water_receipt(result)

    def thermal_order(self, array):
        # Structured DarcyHeat uses ascending physical z and y. Local fields
        # retain the top-first water-receipt order.
        return array[::-1, ::-1] if self.structured else array


def layout(method):
    builder = GridBuilder(extent=(0.0, 0.0, 14.0, 10.0), base_size=1.0)
    builder.refine_points([WELL], radius=0.65, cell_size=0.25)
    builder.refine_lines([STREAM], buffer=0.45, cell_size=0.5)
    grid = builder.build(method=method, block_size=2)
    if isinstance(grid, RectilinearGrid):
        x, y = np.meshgrid(grid.x_centres, grid.y_centres)
    else:
        x, y = grid.centres.T
    shape = (2, *x.shape)
    z = np.broadcast_to(np.array([2.5, 1.0, 0.0]).reshape(-1, *([1] * x.ndim)), (3, *x.shape)).copy()
    fixed = np.broadcast_to((x < 1.0) | (x > 13.0), shape).copy()
    start = np.broadcast_to(4.0 - 0.04 * x + 0.015 * y, shape).copy()
    wells = grid.well_entries([(*WELL, 1, -0.4), (*WELL, 1, 0.07)])
    conductance = np.zeros(shape)
    for *p, a, b in grid.intersect_line(STREAM):
        conductance[(0, *p)] += 0.8 * (b - a)
    return Case(grid, z, fixed, start, wells, conductance)


def run(case, *, steps=6, device="cpu"):
    water = case.water(device)
    solute = DarcyTransport(
        water, PHI, 0.1, dispersion_m2_s=DIFFUSION, time_unit_seconds=DAY, device=device
    )
    heat = DarcyHeat(
        water,
        THERMAL,
        10.0,
        time_unit_seconds=DAY,
        device=device,
        row_order="decreasing_y" if case.structured else "increasing_y",
    )
    concentrations, temperatures, budgets = [], [], []
    for _ in range(steps):
        mass = solute.advance(water, duration_s=DT, package_concentrations=CONCENTRATION)
        energy = heat.advance(water, duration_s=DT, package_temperatures=TEMPERATURE)
        concentrations.append(solute.concentration)
        temperatures.append(case.thermal_order(heat.heat.temperature))
        budgets.append((mass, energy))
    return water, np.array(concentrations), np.array(temperatures), budgets


if __name__ == "__main__":
    for name in METHODS:
        case = layout(name)
        water, c, t, reports = run(case)
        well = case.wells[0][0]
        print(
            name,
            "cells",
            case.start.size,
            "well concentration",
            c[-1][well],
            "well °C",
            t[-1][well],
            "peak mass error",
            max(abs(m.mass_error) for m, e in reports),
            "peak energy error (W)",
            max(abs(e.error_w) for m, e in reports),
        )
