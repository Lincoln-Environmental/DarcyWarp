"""Heat advection verification. Run python -m examples.verify_heat_tvd."""

import json

import numpy as np
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D

from examples.heat_analytical import CW, K, N, errors, plume, rates


def smooth(count, advection, q=1.0e-5):
    """Steady manufactured advection and conduction with insulated end faces."""
    grid = StructuredGrid3D(count, 1, 1)

    def exact(x):
        return -3.0 * np.cos(np.pi * x)

    x = grid.x_faces
    flux = CW * q * exact(x) - 3.0 * K * np.pi * np.sin(np.pi * x)
    power = np.diff(flux)
    side = "xmin" if q > 0 else "xmax"
    temperature = exact(0.0) if q > 0 else exact(1.0)
    solver = HeatSolver(
        grid,
        HeatProperties(N),
        0.0,
        advection=advection,
        restart=count,
        maximum_iterations=1000,
    )
    report = solver.advance(
        None, qx=q, inflow_temperatures={side: temperature}, power_w=power
    )
    return {
        "cells": count,
        **errors(solver.temperature.ravel(), exact(grid.x_centres)),
        "budget_W": abs(report.error_w),
        "updates": report.nonlinear_iterations,
        "iterations": report.iterations,
    }


def square(count=64, courant=1.5):
    """Signed square pulse at high Péclet number, with flow reversal."""
    q = 1.0e-4
    dx = 0.25
    grid = StructuredGrid3D(count, 1, 1, x_faces=np.arange(count + 1) * dx)
    k = 0.1
    initial = np.full(count, -5.0)
    initial[count // 4 : count // 2] = 15.0
    props = HeatProperties(N, saturated_conductivity=k, dry_conductivity=k)
    capacity = (1 - N) * props.solid_capacity + N * CW
    dt = courant * dx * capacity / (CW * q)
    solver = HeatSolver(grid, props, initial, advection="tvd")
    incoming = outgoing = 0.0
    worst = excess = 0.0
    tv = 40.0
    growth = 0.0
    updates = iterations = 0
    for direction in [1.0] * 6 + [-1.0] * 6:
        side = "xmin" if direction > 0 else "xmax"
        report = solver.advance(dt, qx=q * direction, inflow_temperatures={side: -5.0})
        x = solver.temperature.ravel()
        incoming += CW * q * dt * (-5.0)
        outgoing += CW * q * dt * x[-1 if direction > 0 else 0]
        error = capacity * dx * np.sum(x - initial) - (incoming - outgoing)
        worst = max(worst, abs(error))
        excess = max(excess, x.max() - 15.0, -5.0 - x.min())
        current_tv = np.sum(np.abs(np.diff(np.r_[-5.0, x, -5.0])))
        growth = max(growth, current_tv - tv)
        tv = current_tv
        updates = max(updates, report.nonlinear_iterations)
        iterations = max(iterations, report.iterations)
    return {
        "Pe": CW * q * dx / k,
        "courant": courant,
        "overshoot_K": float(excess),
        "max_tv_increase_K": float(growth),
        "energy_J": float(worst),
        "max_updates": updates,
        "max_iterations": iterations,
    }


def oblique(count, advection):
    """Manufactured steady 3D solution with a different gradient on each axis."""
    grid = StructuredGrid3D(count, count, count)
    spacing = 1.0 / count
    area = spacing**2
    # T = sum A_i cos(pi x_i), so all external conductive fluxes vanish.
    temperature = np.zeros(grid.shape)
    power = np.zeros(grid.shape)
    incoming = {}
    rates = {}
    for axis, q, amplitude in zip("xyz", (8.0e-6, -4.0e-6, 2.0e-6), (-3.0, -1.5, 1.0)):
        dim = 2 - "xyz".index(axis)
        reshape = [1, 1, 1]
        reshape[dim] = -1
        centres = getattr(grid, axis + "_centres")
        faces = getattr(grid, axis + "_faces")
        temperature += amplitude * np.cos(np.pi * centres).reshape(reshape)
        flux = (
            amplitude
            * area
            * (CW * q * np.cos(np.pi * faces) + K * np.pi * np.sin(np.pi * faces))
        )
        power += np.diff(flux).reshape(reshape)
        rates["q" + axis] = q * area
    for axis, amplitude in zip("xyz", (-3.0, -1.5, 1.0)):
        dim = 2 - "xyz".index(axis)
        sign = 1 if rates["q" + axis] > 0 else -1
        side = axis + ("min" if sign > 0 else "max")
        incoming[side] = temperature.take(
            0 if sign > 0 else -1, axis=dim
        ) + amplitude * sign * (1.0 - np.cos(0.5 * np.pi * spacing))
    solver = HeatSolver(
        grid, HeatProperties(N), 0.0, advection=advection, maximum_iterations=800
    )
    report = solver.advance(None, power_w=power, inflow_temperatures=incoming, **rates)
    return {
        "cells_per_axis": count,
        **errors(solver.temperature, temperature),
        "budget_W": abs(report.error_w),
        "updates": report.nonlinear_iterations,
        "iterations": report.iterations,
    }


def transient_problem():
    grid = StructuredGrid3D(
        48, 24, 12, x_faces=np.arange(49), y_faces=np.arange(25), z_faces=np.arange(13)
    )
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    initial = 10.0 + 10.0 * np.exp(
        -0.5
        * (((x - 16.0) / 2.0) ** 2 + ((y - 12.0) / 2.0) ** 2 + ((z - 6.0) / 1.5) ** 2)
    )
    options = {
        "qx": 2.0e-5,
        "qy": -6.0e-6,
        "qz": 3.0e-6,
        "inflow_temperatures": {"xmin": 10.0, "ymax": 10.0, "zmin": 10.0},
    }
    return grid, initial, options


def transient_cost():
    """One warmed CPU run per scheme. Exclude setup, JIT and field export."""
    from time import perf_counter

    grid, initial, options = transient_problem()
    data = {}
    for mode in ("upwind", "tvd", "mf6_tvd"):
        model = HeatSolver(
            grid, HeatProperties(N), initial, advection=mode, device="cpu"
        )
        saved = model.checkpoint()
        model.advance(10000.0, **options)
        model.restore(saved)
        start = perf_counter()
        reports = [model.advance(10000.0, **options) for _ in range(12)]
        elapsed = perf_counter() - start
        data[mode] = {
            "seconds": elapsed,
            "krylov_steps": sum(r.iterations for r in reports),
            "newton_steps": sum(r.nonlinear_iterations for r in reports),
            "max_budget_W": max(abs(r.error_w) for r in reports),
            "peak_rise_K": float(model.temperature.max() - 10.0),
        }
    return data


def jacobian():
    """Compare matrix-free Newton actions with central differences on a stretched grid."""
    import warp as wp
    from DARCY_WARP_PACKAGE._heat_tvd import _add_jacobian

    results = {}
    rng = np.random.default_rng(817)
    g = StructuredGrid3D(
        9, 5, 4, x_faces=np.cumsum(np.r_[0.0, rng.uniform(0.5, 1.5, 9)])
    )
    for label in ("tvd", "mf6_tvd"):
        t = rng.normal(size=g.shape)
        solver = HeatSolver(g, HeatProperties(0.3), t, advection=label)
        solver.advance(
            13000.0,
            qx=-9.0e-6,
            qy=4.0e-6,
            qz=-3.0e-6,
            inflow_temperatures={"xmax": 11.0, "ymin": 10.0, "zmax": 3.0},
        )
        tvd = solver._tvd
        v = rng.normal(size=g.size)
        x = solver._upload(v)
        y = wp.empty_like(x)
        state = rng.normal(size=g.size)
        tvd._evaluate(solver, solver._upload(state))
        solver._apply(x, y)
        wp.launch(
            _add_jacobian,
            g.size,
            inputs=[tvd.geometry, tvd.terms, x, y],
            device=solver.device,
        )
        exact = y.numpy().copy()
        results[label] = []
        for h in [1.0e-4, 1.0e-5, 1.0e-6]:
            tvd._evaluate(solver, solver._upload(state + h * v))
            pos = tvd.residual.numpy().copy()
            tvd._evaluate(solver, solver._upload(state - h * v))
            neg = tvd.residual.numpy().copy()
            # The defect is minus the equation residual.
            diff = (neg - pos) / 2.0 / h
            error = np.linalg.norm(diff - exact) / np.linalg.norm(exact)
            results[label].append({"step": h, "relative_error": float(error)})
        if not error < 1.0e-7:
            raise AssertionError(results[label])
    return results


def main():
    data = {"jacobian": jacobian()}
    for label, func, sizes in (
        ("smooth", smooth, (12, 24, 48, 96)),
        ("oblique", oblique, (5, 10, 20)),
    ):
        table = {}
        for scheme in ("upwind", "tvd", "mf6_tvd"):
            rows = [func(n, scheme) for n in sizes]
            table[scheme] = {"cases": rows, "orders": rates(rows)}
            if max(r["budget_W"] for r in rows) > 1.0e-7:
                raise AssertionError(rows)
        if (
            min(table["tvd"]["orders"]) < 1.9
            or table["tvd"]["cases"][-1]["rms_K"]
            > 0.1 * table["upwind"]["cases"][-1]["rms_K"]
        ):
            raise AssertionError(table)
        data[label] = table

    pulse = []
    for n in (80, 160, 320, 640):
        rows = {method: plume(n, advection=method) for method in ("upwind", "tvd")}
        limited = rows["tvd"]
        if (
            limited["max_K"] > 0.65 * rows["upwind"]["max_K"]
            or limited["max_budget_W"] > 1.0e-8
            or limited["relative_energy_change"] > 1.0e-7
        ):
            raise AssertionError(rows)
        pulse.append(rows)
    data["gaussian"] = pulse
    shocks = [square(courant=c) for c in (0.3, 1.5, 4.0, 10.0)]
    for row in shocks:
        if (
            row["overshoot_K"] > 1.0e-8
            or row["max_tv_increase_K"] > 1.0e-8
            or row["energy_J"] > 0.01
        ):
            raise AssertionError(row)
    data["reversal"] = shocks
    return data


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
