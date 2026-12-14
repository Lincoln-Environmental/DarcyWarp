"""Run a 20-day thermal front using an accepted DarcyWarp NPF flow field."""

from dataclasses import asdict

import numpy as np
from DARCY_WARP_PACKAGE import WarpDarcySolver3D
from DARCY_WARP_PACKAGE.heat import DarcyHeat, HeatProperties


def steady_water(cells, q, device):
    """Return an accepted 1 m column transect with positive Darcy flux q in m/s."""
    shape = (1, 1, cells)
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[..., 0] = fixed[..., -1] = 1
    # K = 8.64 m/day = 1e-4 m/s.
    head0 = np.broadcast_to(
        np.linspace(2.0 + (cells - 1) * q / 1.0e-4, 2.0, cells), shape
    ).copy()
    k = np.full(shape, 8.64)
    with WarpDarcySolver3D(
        nx=cells,
        ny=1,
        nz=1,
        dx=1.0,
        dy=1.0,
        dz=1.0,
        device=device,
        implementation="fast",
        formulation="mf6_6_6_2_npf",
    ) as model:
        model.build_from_K_fields(
            kx_field=k,
            ky_field=k,
            kz_field=k,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=fixed,
            bc_values=head0,
            initial_head=head0,
        )
        model.enable_water_receipts()
        head, info = model.solve()
        return model.accepted_water_receipt(head=head, info=info)


def run(device="cpu"):
    water = steady_water(30, 2.0e-6, device)

    thermal = DarcyHeat(
        water,
        HeatProperties(porosity=0.3),
        10.0,
        time_unit_seconds=86400.0,
        device=device,
    )
    for _ in range(80):
        budget = thermal.advance(
            water, duration_s=21600.0, package_temperatures={"chd": 24.0}
        )
    return thermal.heat.temperature, budget


if __name__ == "__main__":
    temperatures, last = run()
    print(temperatures[0, 0])
    print(asdict(last))
