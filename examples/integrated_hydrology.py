# SPDX-License-Identifier: AGPL-3.0-only
"""Two fields, one well and a stream. All inputs are synthetic, in metres and days."""

from datetime import datetime, timedelta

import numpy as np

from DARCY_WARP_PACKAGE.integrated import (
    Aquifer,
    Controls,
    CropDefinition,
    Grid,
    Irrigation,
    IrrigationSystem,
    Land,
    Outlet,
    RegionalSoilConfig,
    Session,
    Weather,
    Well,
)
from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage


def experiment(
    *,
    rain=40.0,
    efficiency=0.8,
    conductivity=150.0,
    delay=2.0,
    deficit=36.0,
    bed_k=0.02,
    head=12.0,
    storage=None,
    operating_heads=None,
    seed=0,
    controls=Controls(),
    maximum_dt=300.0,
    cfl=0.4,
    factor=1,
    runoff=True,
    local_runoff=False,
    k=10.0,
    ss=0.005,
    kc=0.9,
):
    """1 ha soil cells, two groundwater columns, a two-hour storm crossing midnight."""
    z = np.tile([21.0, 20.5, 20.0, 19.5], (2, 1))
    donor = np.indices(z.shape)[1] < 2
    source = np.where(donor, 1.0, conductivity)
    land = Land(
        elevation_m=z,
        spacing_m=100.0,
        manning_n=0.04,
        paw_mm=100.0,
        raw_mm=40.0,
        initial_smd_mm=np.where(donor, deficit, 0.1),
        maximum_dt=maximum_dt,
        factor=factor,
        cfl=cfl,
        local_runoff=local_runoff,
        soil_config=RegionalSoilConfig(
            conductivity_mm_day=source,
            recharge_mm_day=20.0,
            recharge_delay_days=delay,
            percolation_mm_day=30.0,
        ),
        outlets=tuple(Outlet("east", i, 0) for i in range(1 if local_runoff else 2 // factor))
        if runoff
        else (),
    )
    grid = Grid([0.0, 200.0, 400.0], [0.0, 200.0])
    reach = Reach(
        length=200.0,
        width=2.0,
        bed_top=11.5,
        bed_thickness=0.5,
        bed_k=bed_k,
        slope=0.002,
        manning_n=0.035,
        cell=(0, 0, 1),
    )
    sfr = SFRPackage(
        network=SFRNetwork([reach], []),
        inflow=[100.0],
        lateral=[0.0],
        storage_weight=storage,
        unit_conversion=86400.0,
        depth_tolerance=1e-11,
        use_graph=False,
    )
    aquifer = Aquifer(
        grid=grid,
        interfaces=np.array([10.0, 0.0])[:, None, None],
        initial_head=np.full((1, 1, 2), head),
        k=k,
        ss=ss,
        sfr=sfr,
    )
    irrigation = Irrigation(
        crop=CropDefinition(
            "pasture", kc=kc, trigger_depletion_fraction=0.3, target_depletion_fraction=0.2
        ),
        system=IrrigationSystem(efficiency, 25.0, minimum_return_interval_days=3),
        wells=(Well((0, 0, 0), donor, 4000.0, 1000.0, operating_heads),),
        duration_s=21600,
    )
    start = datetime(2024, 2, 28)
    weather = [
        Weather(start, 23 * 3600, 0.0, 3.0),
        Weather(start + timedelta(hours=23), 7200, rain * donor, 3.0),
        Weather(start + timedelta(hours=25), 47 * 3600, 0.0, 3.0),
    ]
    return Session(
        land=land,
        aquifer=aquifer,
        irrigation=irrigation,
        weather=weather,
        controls=controls,
        seed=seed,
    )


if __name__ == "__main__":
    simulation = experiment()
    for step in simulation.run():
        print(
            step.start,
            f"pumped {step.groundwater.pumping.sum():.4f} m³, "
            f"recharged {step.recharge.sum():.4f} m³, "
            f"outflow {step.groundwater.outlet.sum():.4f} m³, "
            f"closure {step.budget.residual:.3g} m³",
        )
    print("Cumulative closure (m³)", simulation.budget.residual)
