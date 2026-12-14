"""Analytical qualification for heat. Run python -m examples.heat_analytical."""

import json

import numpy as np
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D

CW = 4.18e6
CS = 2.2e6
N = 0.30
K = 2.2
C = (1 - N) * CS + N * CW
ALPHA = K / C


def errors(computed, exact):
    delta = np.asarray(computed) - np.asarray(exact)
    if not np.isfinite(delta).all():
        raise ArithmeticError("Non-finite verification field")
    return {
        "rms_K": float(np.sqrt(np.mean(delta**2))),
        "max_K": float(np.max(np.abs(delta))),
    }


def spatial(count):
    """Steady 3-D Poisson eigenmode with nonzero Dirichlet datum."""
    grid = StructuredGrid3D(count, count, count)
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    mode = 3 * np.sin(np.pi * x) * np.sin(2 * np.pi * y) * np.sin(np.pi * z)
    power = 6 * K * np.pi**2 * mode * grid.cell_volumes
    solver = HeatSolver(grid, HeatProperties(N), 11.0)
    sides = {axis + end: 11.0 for axis in "xyz" for end in ("min", "max")}
    report = solver.advance(None, power_w=power, temperature_boundaries=sides)
    # The eigenvalue of the independent second-difference stencil.
    discrete = (
        4
        * count**2
        * (2 * np.sin(np.pi / (2 * count)) ** 2 + np.sin(np.pi / count) ** 2)
    )
    truth = 11 + mode
    result = solver.temperature
    return {
        "cells_per_axis": count,
        **errors(result, truth),
        "stencil_max_K": errors(result, 11 + mode * (6 * np.pi**2 / discrete))["max_K"],
        "balance_W": abs(report.error_w),
    }


def temporal(steps):
    """A well-mixed cell with fixed throughflow over one thermal residence time."""
    inlet, initial, q = 22.0, 7.0, 2.0e-6
    solver = HeatSolver(StructuredGrid3D(1, 1, 1), HeatProperties(N), initial)
    dt = C / (CW * q * steps)
    outflow = 0.0
    for _ in range(steps):
        solver.advance(dt, injection=q, extraction=q, injection_temperature=inlet)
        outflow += CW * q * dt * solver.temperature.item()
    value = solver.temperature.item()
    closure = C * (value - initial) - (CW * q * inlet * steps * dt - outflow)
    return {
        "steps": steps,
        **errors(value, inlet + (initial - inlet) * np.exp(-1.0)),
        "discrete_max_K": abs(
            value - (inlet + (initial - inlet) * (1.0 + 1.0 / steps) ** (-steps))
        ),
        "independent_energy_J": abs(closure),
    }


def wetting(steps):
    """Throughflow and simultaneous accumulation, W increasing by 0.15 m³."""
    inlet, initial = 25.0, 8.0
    start, net, qi = 0.08, 1.0e-6, 3.0e-6
    duration = 0.15 / net
    dt = duration / steps
    c0 = (1.0 - N) * CS + CW * start
    solver = HeatSolver(StructuredGrid3D(1, 1, 1), HeatProperties(N), initial)
    exact, calculated = [], []
    energy = c0 * initial
    peak = 0.0
    for step in range(1, steps + 1):
        w = start + step * dt * net
        solver.advance(
            dt,
            water_start=start + (step - 1) * dt * net,
            water_end=w,
            injection=qi,
            extraction=qi - net,
            injection_temperature=inlet,
        )
        value = solver.temperature.item()
        capacity = (1.0 - N) * CS + CW * w
        energy += dt * CW * (qi * inlet - (qi - net) * value)
        peak = max(peak, abs(energy - capacity * value))
        exact.append(inlet + (initial - inlet) * (c0 / capacity) ** (qi / net))
        calculated.append(value)
    return {"steps": steps, **errors(calculated, exact), "independent_energy_J": peak}


def plume(count, steps=None, *, advection="upwind"):
    """Unbounded Gaussian, 10 K amplitude, 1 m standard deviation, high cell Peclet number."""
    grid = StructuredGrid3D(count, 1, 1, x_faces=np.linspace(-16.0, 24.0, count + 1))
    x = grid.x_centres
    dx = 40.0 / count
    duration, q = 4.0e5, 1.0e-5
    speed = CW * q / C
    if steps is None:
        steps = count // 2
    dt = duration / steps
    initial = 10.0 * np.exp(-0.5 * x**2)
    solver = HeatSolver(grid, HeatProperties(N), initial, advection=advection)
    krylov = nonlinear = 0
    peak_budget = 0.0
    for _ in range(steps):
        report = solver.advance(dt, qx=q, inflow_temperatures={"xmin": 0.0})
        peak_budget = max(peak_budget, abs(report.error_w))
        krylov += report.iterations
        nonlinear += report.nonlinear_iterations
    value = solver.temperature.ravel()
    centre = np.average(x, weights=value)
    var = np.average((x - centre) ** 2, weights=value)
    expected_centre = speed * duration
    expected_var = 1.0 + 2 * ALPHA * duration
    exact = (
        10.0
        / np.sqrt(expected_var)
        * np.exp(-0.5 * (x - expected_centre) ** 2 / expected_var)
    )
    # Donor cell and backward Euler each add a term to the second moment.
    upwind = {}
    if advection == "upwind":
        predicted = expected_var + duration * (speed * dx + speed**2 * dt)
        upwind = {
            "predicted_variance_m2": predicted,
            "discrete_variance_error_m2": abs(var - predicted),
        }
    return {
        "cells": count,
        "dx_m": dx,
        "dt_s": dt,
        "Pe": speed * dx / ALPHA,
        **errors(value, exact),
        "max_budget_W": peak_budget,
        "centroid_error_m": abs(centre - expected_centre),
        "variance_m2": var,
        "exact_variance_m2": expected_var,
        **upwind,
        "mean_linear_iterations": krylov / steps,
        "mean_nonlinear_iterations": nonlinear / steps,
        "peak_K": float(value.max()),
        "exact_continuous_peak_K": 10.0 / np.sqrt(expected_var),
        "relative_energy_change": abs(value.sum() / initial.sum() - 1.0),
    }


def interface():
    """Mixed Neumann/Dirichlet column with contrasting dry and wet layers."""
    dz = np.array([0.4, 0.2, 1.6, 0.08, 0.3, 0.7])
    saturation = np.array([1.0, 0.7, 0.25, 0.0, 0.0, 0.45])
    dry = np.array([1.8, 0.25, 0.4, 0.06, 0.2, 0.32])
    wet = np.array([3.2, 1.0, 2.2, 0.5, 0.82, 1.65])
    phi = np.array([0.1, 0.25, 0.22, 0.4, 0.33, 0.35])
    d = np.array([1.0e-6, 2.0e-7, 0.0, 0.0, 0.0, 1.0e-7])
    k = dry + (wet - dry) * saturation + CW * phi * saturation * d
    resistance = dz / k
    flux, top = 0.12, 5.0
    exact = top + flux * (resistance[::-1].cumsum()[::-1] - 0.5 * resistance)
    grid = StructuredGrid3D(1, 1, dz.size, z_faces=np.r_[0.0, np.cumsum(dz)])
    props = HeatProperties(
        phi[:, None, None],
        dry_conductivity=dry[:, None, None],
        saturated_conductivity=wet[:, None, None],
        dispersion_m2_s=d[:, None, None],
    )
    solver = HeatSolver(grid, props, 10.0)
    report = solver.advance(
        None,
        water_start=(phi * saturation * dz)[:, None, None],
        heat_flux={"zmin": flux},
        temperature_boundaries={"zmax": top},
    )
    values = solver.temperature.ravel()
    reconstructed = (values[:-1] - values[1:]) / (
        0.5 * (resistance[1:] + resistance[:-1])
    )
    return {
        **errors(values, exact),
        "face_flux_error_W_m2": float(np.max(abs(reconstructed - flux))),
        "budget_W": abs(report.error_w),
    }


def rates(records):
    e = np.array([row["rms_K"] for row in records])
    return np.log2(e[:-1] / e[1:]).tolist()


def check(data):
    """Gate convergence and discrete conservation separately from pointwise accuracy."""
    face = data["interface"]
    if max(face["max_K"], face["face_flux_error_W_m2"], face["budget_W"]) > 1.0e-9:
        raise AssertionError(face)
    for key, order in (
        ("spatial", 1.9),
        ("temporal", 0.9),
        ("wetting", 0.9),
        ("plume", 0.45),
    ):
        if not np.all(np.asarray(data[key]["rms_orders"]) > order):
            raise AssertionError(data[key])
    for row in data["spatial"]["cases"]:
        if max(row["stencil_max_K"], row["balance_W"]) > 1.0e-8:
            raise AssertionError(row)
    for row in data["temporal"]["cases"]:
        if row["discrete_max_K"] > 1.0e-10:
            raise AssertionError(row)
    for row in data["temporal"]["cases"] + data["wetting"]["cases"]:
        if row["independent_energy_J"] > 1.0e-5:
            raise AssertionError(row)
    for row in data["plume"]["cases"] + data["plume_controls"]:
        if (
            row["centroid_error_m"] > 1.0e-6
            or row["discrete_variance_error_m2"] > 1.0e-5
            or row["relative_energy_change"] > 1.0e-7
            or row["max_budget_W"] > 1.0e-8
        ):
            raise AssertionError(row)
    if data["plume"]["cases"][-1]["max_K"] > 1.0:
        raise AssertionError("Excessive peak error on the finest transect")


def main():
    data = {"interface": interface()}
    for name, function, sizes in [
        ("spatial", spatial, [6, 12, 24]),
        ("temporal", temporal, [10, 20, 40, 80]),
        ("wetting", wetting, [10, 20, 40, 80]),
        ("plume", plume, [80, 160, 320, 640]),
    ]:
        rows = [function(size) for size in sizes]
        data[name] = {"cases": rows, "rms_orders": rates(rows)}
    # Hold dx and dt fixed in turn to separate the two sources of spreading.
    data["plume_controls"] = [plume(80, 160), plume(320, 40)]
    check(data)
    return data


if __name__ == "__main__":
    results = main()
    print(json.dumps(results, indent=2, allow_nan=False))
