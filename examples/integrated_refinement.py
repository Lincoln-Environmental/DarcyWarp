# SPDX-License-Identifier: AGPL-3.0-only
"""Independent resolution checks. Run with python -m examples.integrated_refinement."""

import numpy as np

from DARCY_WARP_PACKAGE.integrated import (
    Aquifer,
    Controls,
    Grid,
    Land,
    Outlet,
    RegionalSoilConfig,
)
from examples.integrated_hydrology import experiment


def coupled_metrics(*, soil_seconds=900, groundwater_seconds=10800, cfl=0.2):
    """End heads and integrated volumes for the same three-day experiment."""
    sim = experiment(
        cfl=cfl,
        controls=Controls(soil_seconds=soil_seconds, groundwater_seconds=groundwater_seconds),
    )
    steps = list(sim.run())
    return dict(
        recharge=sum(s.recharge.sum() for s in steps),
        receiving=sum(s.land.infiltration[:, 2:].sum() for s in steps),
        outlet=sum(s.groundwater.outlet.sum() for s in steps),
        withdrawal=sum(s.groundwater.pumping.sum() for s in steps),
        baseflow=sum(s.groundwater.stream_gain.clip(min=0).sum() for s in steps),
        head=sim.head[0, 0, 0],
        error=sim.budget.residual,
    )


def spatial_metrics(*, native, spacing):
    """Keep the 400 m by 200 m plane, donor boundary and storm fixed."""
    ny, nx = int(200 / native), int(400 / native)
    column = (np.arange(nx) + 0.5) * native
    donor = np.broadcast_to(column < 200.0, (ny, nx))
    plane = np.broadcast_to(21.25 - 0.005 * column, (ny, nx))
    land = Land(
        elevation_m=plane,
        spacing_m=native,
        manning_n=0.04,
        factor=int(spacing / native),
        paw_mm=100.0,
        raw_mm=40.0,
        initial_smd_mm=np.where(donor, 36.0, 0.1),
        soil_config=RegionalSoilConfig(
            conductivity_mm_day=np.where(donor, 1.0, 150.0),
            recharge_mm_day=20.0,
            percolation_mm_day=30.0,
        ),
        maximum_dt=60.0,
        cfl=0.2,
        outlets=tuple(Outlet("east", i) for i in range(int(200 / spacing))),
    )
    # Report peaks on common 15-minute bins, independent of hydraulic subcycling.
    receiving = recharge = 0.0
    hydrograph = []
    for i in range(24):
        step = land.advance(
            water_mm=5.0 * donor if i < 8 else 0.0,
            pet_mm_day=0.0,
            seconds=900,
            soil_seconds=900,
        )
        receiving += step.infiltration[~donor].sum()
        recharge += step.recharge.sum()
        hydrograph.append(step.outlets.sum() / 900.0)
    return dict(
        receiving=receiving,
        recharge=recharge,
        outlet=sum(hydrograph) * 900.0,
        peak_m3_s=max(hydrograph),
        peak_end_s=(np.argmax(hydrograph) + 1) * 900,
    )


def cosine_error(n):
    """One implicit day. Compare cell means with the continuous-space BE solution."""
    width, bed, k, ss = 400.0, 10.0, 10.0, 0.001
    dx = width / n
    grid = Grid(np.arange(n + 1) * dx, [0.0, 200.0])
    model = Aquifer(
        grid=grid,
        interfaces=np.array([bed, 0.0])[:, None, None],
        initial_head=np.full((1, 1, n), 12.0),
        k=k,
        ss=ss,
    )
    omega = np.pi / width
    cosine = np.diff(np.sin(omega * grid.x)) / (omega * dx)
    recharge = 0.001 * (1 + cosine) * grid.area
    step = model.solve(
        head=model.initial_head,
        channel=None,
        seconds=86400,
        recharge=recharge,
        wells=(),
        pumping=np.empty(0),
        lateral=np.empty(0),
    )
    expected = 12.0 + 0.001 / (ss * bed) + 0.001 * cosine / (ss * bed + k * bed * omega**2)
    return float(np.max(abs(step.head - expected)))


def study():
    for name, values in (
        ("cfl", (0.4, 0.2, 0.1)),
        ("soil_seconds", (1800, 900, 450)),
        ("groundwater_seconds", (21600, 10800, 5400)),
    ):
        for value in values:
            yield name, value, coupled_metrics(**{name: value})
    for i in (1, 2, 4):
        yield (
            "joint",
            i,
            coupled_metrics(cfl=0.4 / i, soil_seconds=1800 // i, groundwater_seconds=21600 // i),
        )
    for spacing in (100, 50, 25, 12.5, 6.25):
        yield "hydraulic_m", spacing, spatial_metrics(native=6.25, spacing=spacing)
        yield "native_m", spacing, spatial_metrics(native=spacing, spacing=100)
    for n in (8, 16, 32, 64):
        yield "groundwater_columns", n, dict(max_error_m=cosine_error(n))


if __name__ == "__main__":
    for name, value, metrics in study():
        print(name, value, *(f"{key}={number:.10g}" for key, number in metrics.items()), flush=True)
