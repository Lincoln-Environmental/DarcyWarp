"""One seasonal cycle of the Stallman solution with downward water flux."""

import numpy as np
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D


def seasonal_column(layers, steps, device="cpu", *, advection="upwind"):
    """Compare the full temperature history with the periodic half-space solution."""
    period = 365.25 * 86400.0
    depth = 12.0
    water_flux = 0.30 / period
    omega = 2.0 * np.pi / period
    grid = StructuredGrid3D(1, 1, layers, z_faces=np.linspace(-depth, 0.0, layers + 1))
    props = HeatProperties(0.3)
    capacity = 0.7 * props.solid_capacity + 0.3 * props.water_capacity
    alpha = props.saturated_conductivity / capacity
    speed = water_flux * props.water_capacity / capacity
    exponent = (speed - np.sqrt(speed**2 + 4.0j * omega * alpha)) / (2.0 * alpha)

    def exact(depth_m, time_s):
        return 12.0 + 6.0 * np.real(np.exp(exponent * depth_m + 1.0j * omega * time_s))

    initial = exact(-grid.z_centres, 0.0).reshape(grid.shape)
    solver = HeatSolver(grid, props, initial, device=device, advection=advection)
    peak, squared, imbalance = 0.0, 0.0, 0.0
    for step in range(1, steps + 1):
        t = period * step / steps
        top = exact(0.0, t)
        report = solver.advance(
            period / steps,
            qz=-water_flux,
            inflow_temperatures={"zmax": top},
            temperature_boundaries={"zmax": top, "zmin": exact(depth, t)},
        )
        difference = solver.temperature.ravel() - exact(-grid.z_centres, t)
        peak = max(peak, float(np.max(np.abs(difference))))
        squared += float(np.mean(difference**2))
        imbalance = max(imbalance, abs(report.error_w))
    return {
        "layers": layers,
        "steps": steps,
        "max_abs_K": peak,
        "rms_K": float(np.sqrt(squared / steps)),
        "max_budget_error_W": imbalance,
    }


if __name__ == "__main__":
    coarse = seasonal_column(30, 120)
    fine = seasonal_column(60, 240)
    print(coarse)
    print(fine)
    if fine["rms_K"] >= 0.7 * coarse["rms_K"] or fine["max_abs_K"] > 0.1:
        raise AssertionError("Seasonal profile failed accuracy or refinement check")
