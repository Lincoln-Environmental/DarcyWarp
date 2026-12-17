# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coupled GWF, GWT and GWE on DIS and locally refined DISV meshes."""

import numpy as np
import pytest

from examples import refined_transport as ex
from examples.refined_mf6 import reference as _reference

pytest.importorskip("shapely")


def test_transport_heat_mf6(subtests, solver_device, pinned_mf6, tmp_path_factory):
    for method in ex.METHODS:
        with subtests.test(method=method):
            _check_transport_heat_mf6(
                method,
                solver_device,
                pinned_mf6,
                tmp_path_factory.mktemp("model"),
            )


def _check_transport_heat_mf6(method, solver_device, pinned_mf6, tmp_path):
    case = ex.layout(method)
    steps = 6
    water, c, t, budgets = ex.run(case, steps=steps, device=solver_device)
    heads, solute, heat = _reference(case, tmp_path, pinned_mf6, steps)
    print(
        method,
        "max head, solute, temperature",
        np.max(abs(heads - water.head_end)),
        np.max(abs(solute - c)),
        np.max(abs(heat - t)),
    )
    np.testing.assert_allclose(water.head_end, heads[-1], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(c, solute, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(t, heat, atol=1.0e-7, rtol=0.0)
    assert max(abs(m.mass_error) for m, _ in budgets) < 1.0e-9
    assert max(abs(e.error_w) for _, e in budgets) < 1.0e-6


def test_analytical_heat_and_solute_profiles(subtests, solver_device):
    for method in ex.METHODS:
        with subtests.test("cosine_decay", method=method):
            _check_cosine_decay(method, solver_device)
    for method in ["blocks", "quadtree"]:
        with subtests.test("steady_heat_and_fixed_scalar_gradient", method=method):
            _check_steady_heat_and_fixed_scalar_gradient(method, solver_device)
    for method in ["blocks", "quadtree"]:
        with subtests.test("flushing_time_convergence", method=method):
            _check_flushing_time_convergence(method, solver_device)


def _check_cosine_decay(method, solver_device):
    """No-flow boundaries. Equal thermal diffusivity and solute dispersion give the same eigenmode."""
    from dataclasses import replace

    case = ex.layout(method)
    case = replace(
        case, start=np.full_like(case.start, 4.0), wells=[], conductance=np.zeros_like(case.start)
    )
    water = case.water(solver_device)
    grid = case.grid
    x = grid.x_centres if case.structured else grid.centres[:, 0]
    # Integrate the eigenfunction over each control volume. Midpoint
    # samples on an asymmetric refinement do not have exactly zero mean.
    width = grid.delr if case.structured else grid.widths[:, 0]
    profile = np.broadcast_to(np.cos(np.pi * x / 14.0) * np.sinc(width / 28.0), case.start.shape)
    volume = -np.diff(case.z, axis=0) * grid.cell_areas
    material = ex.THERMAL
    alpha = material.saturated_conductivity / (
        ex.PHI * material.water_capacity + (1.0 - ex.PHI) * material.solid_capacity
    )
    solute = ex.DarcyTransport(
        water,
        ex.PHI,
        1.0 + profile,
        dispersion_m2_s=alpha,
        time_unit_seconds=ex.DAY,
        device=solver_device,
        matrix_layout="hybrid",
    )
    heat = ex.DarcyHeat(
        water,
        material,
        case.thermal_order(10.0 + 5.0 * profile),
        time_unit_seconds=ex.DAY,
        row_order="decreasing_y" if case.structured else "increasing_y",
        device=solver_device,
    )
    steps = 24
    duration = 0.25 / (alpha * (np.pi / 14.0) ** 2)
    for _ in range(steps):
        solute.advance(water, duration_s=duration / steps)
        heat.advance(water, duration_s=duration / steps)
    exact = profile * np.exp(-alpha * (np.pi / 14.0) ** 2 * duration)

    def rms(state):
        return np.sqrt(np.sum(volume * (state - exact) ** 2) / np.sum(volume))

    errors = (
        rms(solute.concentration - 1.0),
        rms((case.thermal_order(heat.heat.temperature) - 10.0) / 5.0),
    )
    print(method, "cosine amplitude RMS", errors)
    assert max(errors) < 0.004
    np.testing.assert_allclose((solute.concentration * volume).sum(), volume.sum(), rtol=1.0e-10)


def test_storage_and_replay(subtests, solver_device):
    for method in ["blocks", "quadtree"]:
        with subtests.test("local_storage_and_replay", method=method):
            _check_local_storage_and_replay(method, solver_device)
    with subtests.test("dis_existing_transport_interval"):
        _check_dis_existing_transport_interval(solver_device)
    with subtests.test("changing_flow_direction_and_cached_matrix"):
        _check_changing_flow_direction_and_cached_matrix(solver_device)


def _check_local_storage_and_replay(method, solver_device):
    """Uniform recharge into an elastic aquifer with a changing water inventory."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    grid = ex.layout(method).grid
    model = LocalFlowSolver(grid, z_interfaces=[1.0, 0.0], kx=1.0, device=solver_device)
    model.enable_water_receipts()
    head = 2.0
    periods = []
    for dt in (0.5, 0.25):
        step = model.solve(head_prev=head, dt=dt, ss=0.02, recharge=0.001, atol=1.0e-11)
        periods.append(model.accepted_water_receipt(step))
        head = step.head
    a = periods[0]
    with pytest.raises(ValueError, match="mobile pore-volume"):
        ex.DarcyTransport(a, ex.PHI, 0.1, time_unit_seconds=ex.DAY, device=solver_device).advance(
            a, package_concentrations={"recharge": 1.0}
        )
    solute = ex.DarcyTransport(
        a, ex.PHI, 0.1, time_unit_seconds=ex.DAY, device=solver_device, storage="equilibrated"
    )
    heat = ex.DarcyHeat(a, ex.THERMAL, 10.0, time_unit_seconds=ex.DAY, device=solver_device)
    before = heat.checkpoint(), solute.checkpoint()
    for receipt in periods:
        with pytest.raises(ValueError, match="Missing"):
            heat.advance(receipt, package_temperatures={})
        mass = solute.advance(receipt, package_concentrations={"recharge": 1.0})
        energy = heat.advance(receipt, package_temperatures={"recharge": 20.0})
        assert abs(mass.mass_error) < 1.0e-10 and abs(energy.error_w) < 1.0e-7
    added = 0.001 * 0.75
    cap = ex.PHI + (1.0 - ex.PHI) * ex.THERMAL.solid_capacity / ex.THERMAL.water_capacity
    np.testing.assert_allclose(
        heat.heat.temperature, (10.0 * cap + 20.0 * added) / (cap + added), rtol=0.0, atol=1.0e-8
    )
    np.testing.assert_allclose(
        solute.concentration, (0.1 * ex.PHI + added) / (ex.PHI + added), rtol=0.0, atol=1.0e-9
    )
    with pytest.raises(ValueError, match="Discontinuous"):
        solute.advance(a, package_concentrations={"recharge": 1.0})
    heat.restore(before[0])
    solute.restore(before[1])
    assert heat.heat.time_s == solute.time_s == 0.0
    np.testing.assert_array_equal(heat.heat.temperature, 10.0)
    np.testing.assert_array_equal(solute.concentration, 0.1)


def _check_dis_existing_transport_interval(solver_device):
    """Cross-check the established structured transport interface on stretched axes."""
    from DARCY_WARP_PACKAGE.transport import (
        TransientTransportSolver,
        darcywarp_transport_grid,
        darcywarp_transport_interval,
    )

    case = ex.layout("rectilinear")
    water, c, _, _ = ex.run(case, steps=1, device=solver_device)
    grid = darcywarp_transport_grid(water, row_order="decreasing_y")
    np.testing.assert_allclose(
        grid.cell_volumes, case.thermal_order(-np.diff(case.z, axis=0) * case.grid.cell_areas)
    )
    solute = TransientTransportSolver(
        grid,
        backend="warp",
        device=solver_device,
        method="backward_euler",
        advection="upwind",
        linear_relative_tolerance=1.0e-11,
    )
    weighted = sum(
        v.injection_rate * ex.CONCENTRATION.get(name, 0.0)
        for name, v in water.source_components.items()
    )
    mixed = np.divide(
        weighted,
        water.injection_rate,
        out=np.zeros_like(weighted),
        where=water.injection_rate > 0.0,
    )
    packet = darcywarp_transport_interval(
        grid,
        water,
        row_order="decreasing_y",
        effective_porosity=ex.PHI,
        start_time=0.0,
        time_unit_seconds=ex.DAY,
        steady_duration=ex.DT,
        dispersion=ex.DIFFUSION,
        injection_concentration=mixed,
    )
    solute.reset(0.1, water_volume=packet.water_volume_start)
    solute.advance(packet)
    state = case.thermal_order(solute.snapshot()["concentration"])
    np.testing.assert_allclose(state, c[0], atol=1.0e-8, rtol=0.0)


def _check_steady_heat_and_fixed_scalar_gradient(method, solver_device):
    """Unit x gradient across coarse/fine interfaces and a prescribed heat flux."""
    from dataclasses import replace

    case = ex.layout(method)
    case = replace(
        case, start=np.full_like(case.start, 4.0), wells=[], conductance=np.zeros_like(case.start)
    )
    water = case.water(solver_device)
    x = np.broadcast_to(case.grid.centres[:, 0], water.shape)
    heat = ex.DarcyHeat(water, ex.THERMAL, 12.0, time_unit_seconds=ex.DAY, device=solver_device)
    with pytest.raises(ValueError, match="connected component"):
        heat.advance(water)
    with pytest.raises(ValueError, match="both"):
        heat.advance(water, temperature_boundaries={"xmin": 10.0}, heat_flux={"xmin": 2.0})
    budget = heat.advance(water, temperature_boundaries={"xmin": 10.0}, heat_flux={"xmax": 2.0})
    np.testing.assert_allclose(heat.heat.temperature, 10.0 + x, rtol=0.0, atol=1.0e-8)
    assert abs(budget.boundary_w) < 1.0e-7
    budget = heat.advance(water, temperature_boundaries={"xmin": 30.0, "xmax": 16.0})
    np.testing.assert_allclose(heat.heat.temperature, 30.0 - x, rtol=0.0, atol=1.0e-8)
    assert abs(budget.error_w) < 1.0e-7 and heat.heat.time_s == 0.0

    solute = ex.DarcyTransport(
        water,
        ex.PHI,
        x,
        dispersion_m2_s=ex.DIFFUSION,
        time_unit_seconds=ex.DAY,
        device=solver_device,
    )
    mass = solute.advance(
        water, duration_s=ex.DAY, dispersion_boundaries={"xmin": 0.0, "xmax": 14.0}
    )
    np.testing.assert_allclose(solute.concentration, x, rtol=0.0, atol=1.0e-9)
    assert mass.boundary_in == pytest.approx(ex.DAY * ex.PHI * ex.DIFFUSION * 10.0 * 2.5)
    assert mass.boundary_out == pytest.approx(mass.boundary_in)


def test_vertical_and_package_exchange(subtests, solver_device):
    for method in ["blocks", "quadtree"]:
        with subtests.test("stream_exchange_and_gross_well_rates", method=method):
            _check_stream_exchange_and_gross_well_rates(method, solver_device)
    with subtests.test("vertical_pass_through_and_rollback"):
        _check_vertical_pass_through_and_rollback(solver_device)


def _check_stream_exchange_and_gross_well_rates(method, solver_device):
    """Replaying SFR and simultaneous pumping/injection preserves a uniform tracer."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver
    from DARCY_WARP_PACKAGE.physics.sfr import SFRPackage

    grid = ex.layout(method).grid
    model = LocalFlowSolver(
        grid, kx=3.0, z_interfaces=[3.0, 0.0], fixed=grid.centres[:, 0] < 1.0, device=solver_device
    )
    net = grid.stream_network(
        ex.STREAM,
        layer=0,
        upstream_bed=4.2,
        slope=0.001,
        width=0.5,
        bed_k=0.06,
        bed_thickness=0.5,
        manning_n=0.035,
    )
    n = len(net.reaches)
    sfr = SFRPackage(
        network=net,
        inflow=np.r_[50.0, np.zeros(n - 1)],
        lateral=np.zeros(n),
        unit_conversion=ex.DAY,
        depth_tolerance=1.0e-10,
    )
    model.enable_water_receipts()
    wells = grid.well_entries([(*ex.WELL, 0, -0.4), (*ex.WELL, 0, 0.07)])
    first = model.solve(prescribed=4.0, initial_head=4.0, wel_entries=wells, sfr_packages=(sfr,))
    water = model.accepted_water_receipt(first)
    assert water.source_components["wel"].injection_rate.sum() == pytest.approx(0.07)
    assert water.source_components["wel"].extraction_rate.sum() == pytest.approx(0.4)
    np.testing.assert_allclose(water.package_entries["sfr"].rates, -first.sfr_results[0].exchange)
    assert water.source_components["sfr"].injection_rate.sum() > 0.0
    second = model.solve(prescribed=4.0, initial_head=4.0, wel_entries=wells)
    first.head[:] = 0.0
    with pytest.raises(ValueError, match="Head"):
        model.accepted_water_receipt(first)
    assert not water.face_rate.flags.writeable and np.all(water.head_end > 0.0)
    heat = ex.DarcyHeat(water, ex.THERMAL, 12.0, time_unit_seconds=ex.DAY, device=solver_device)
    solute = ex.DarcyTransport(water, ex.PHI, 0.8, time_unit_seconds=ex.DAY, device=solver_device)
    for receipt in (water, water, second.water_receipt):
        mass = solute.advance(
            receipt,
            duration_s=ex.DT,
            package_concentrations={name: 0.8 for name in receipt.source_components},
        )
        energy = heat.advance(receipt, duration_s=ex.DT, injection_temperature=12.0)
        np.testing.assert_allclose(solute.concentration, 0.8, atol=1.0e-9, rtol=0.0)
        np.testing.assert_allclose(heat.heat.temperature, 12.0, atol=1.0e-8, rtol=0.0)
        assert abs(mass.mass_error) < 1.0e-10 and abs(energy.error_w) < 1.0e-7


def _check_flushing_time_convergence(method, solver_device):
    """Constant throughput per area. Inventory times the decay rate equals withdrawal."""
    from DARCY_WARP_PACKAGE.local_refinement import LocalConfinedSolver

    grid = ex.layout(method).grid
    thickness = 3.0
    rate = 0.45
    model = LocalConfinedSolver(
        grid,
        transmissivity=10.0,
        fixed=False,
        conductance=rate * grid.areas,
        thickness_m=thickness,
        device=solver_device,
    )
    model.enable_water_receipts()
    step = model.solve(prescribed=4.0, source=-rate * grid.areas, stage=5.0)
    water = step.water_receipt
    np.testing.assert_allclose(water.saturated_thickness_end, thickness)
    thermal_storage = (
        ex.PHI + (1.0 - ex.PHI) * ex.THERMAL.solid_capacity / ex.THERMAL.water_capacity
    )
    exact = 1.0 - np.exp(-rate / (thickness * np.array([ex.PHI, thermal_storage])))
    errors = []
    for count in (8, 32):
        solute = ex.DarcyTransport(
            water, ex.PHI, 0.0, time_unit_seconds=ex.DAY, device=solver_device
        )
        heat = ex.DarcyHeat(water, ex.THERMAL, 10.0, time_unit_seconds=ex.DAY, device=solver_device)
        for _ in range(count):
            solute.advance(water, duration_s=ex.DAY / count, package_concentrations={"ghb": 1.0})
            heat.advance(water, duration_s=ex.DAY / count, package_temperatures={"ghb": 20.0})
        actual = [solute.concentration, (heat.heat.temperature - 10.0) / 10.0]
        errors.append(
            np.array([np.max(abs(u - target)) for u, target in zip(actual, exact, strict=True)])
        )
    print(method, "flushing errors at 8 and 32 steps", errors)
    assert np.all(errors[-1] < errors[0] * 0.28)
    assert np.all(errors[-1] < 0.0025)


def _check_vertical_pass_through_and_rollback(solver_device):
    """A skipped layer adds distance but has no thermal or solute inventory."""
    from dataclasses import replace

    from DARCY_WARP_PACKAGE import LocalFlowSolver

    grid = ex.layout("quadtree").grid
    domain = np.ones((3, grid.n))
    domain[1] = -1.0
    model = LocalFlowSolver(
        grid,
        z_interfaces=[4.0, 3.0, 2.0, 0.0],
        kx=2.0,
        fixed=[[1], [0], [0]],
        idomain=domain,
        device=solver_device,
    )
    model.enable_water_receipts()
    step = model.solve(prescribed=5.0, initial_head=5.0)
    water = step.water_receipt
    heat = ex.DarcyHeat(water, ex.THERMAL, 10.0, device=solver_device, time_unit_seconds=ex.DAY)
    budget = heat.advance(water, temperature_boundaries={"zmax": 20.0, "zmin": 10.0})
    np.testing.assert_allclose(heat.heat.temperature[0], 18.75, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(heat.heat.temperature[2], 12.5, atol=1.0e-8, rtol=0.0)
    np.testing.assert_array_equal(heat.heat.temperature[1], 0.0)
    vertical = water.mesh.axis == 2
    np.testing.assert_allclose(
        heat.heat.face_flux[vertical], 5.0 * grid.areas, atol=1.0e-8, rtol=0.0
    )
    assert abs(budget.error_w) < 1.0e-7
    solute = ex.DarcyTransport(water, ex.PHI, 1.0, device=solver_device, time_unit_seconds=ex.DAY)
    trial = solute.advance(water, duration_s=120.0)
    assert trial.final_mass == pytest.approx(ex.PHI * 3.0 * grid.areas.sum())
    before = solute.concentration
    bad = replace(water, face_rate=np.ones_like(water.face_rate))
    with pytest.raises(ValueError, match="balance"):
        solute.advance(bad, duration_s=120.0)
    assert solute.time_s == 120.0 and solute.budget is trial
    np.testing.assert_array_equal(solute.concentration, before)


def _check_changing_flow_direction_and_cached_matrix(solver_device):
    """The graph stays valid if a new flow reverses all upstream choices."""
    from DARCY_WARP_PACKAGE import LocalFlowSolver

    grid = ex.layout("blocks").grid
    x = grid.centres[:, 0]
    model = LocalFlowSolver(
        grid, z_interfaces=[1.0, 0.0], kx=1.0, fixed=(x < 1.0) | (x > 13.0), device=solver_device
    )
    model.enable_water_receipts()

    def water(sign):
        start = 20.0 + sign * x
        return model.solve(initial_head=start, prescribed=start).water_receipt

    east, west = water(-1.0), water(1.0)
    solute = ex.DarcyTransport(
        east, ex.PHI, 0.0, time_unit_seconds=ex.DAY, device=solver_device, matrix_layout="hybrid"
    )
    solute.advance(east, duration_s=600.0, injection_concentration=1.0)
    coefficients = solute.equation._coefficients
    solute.advance(east, duration_s=600.0, injection_concentration=2.0)
    assert solute.equation._coefficients is coefficients
    old = solute.concentration
    solute.advance(west, duration_s=600.0, injection_concentration=1.0)
    assert solute.equation._coefficients is not coefficients
    fresh = ex.DarcyTransport(
        west, ex.PHI, old, time_unit_seconds=ex.DAY, device=solver_device, matrix_layout="csr"
    )
    fresh.advance(west, duration_s=600.0, injection_concentration=1.0)
    np.testing.assert_allclose(solute.concentration, fresh.concentration, atol=1.0e-10, rtol=0.0)
    assert old[0, x > 13.0].max() < 1.0e-8 and solute.concentration[0, x > 13.0].min() > 0.01
