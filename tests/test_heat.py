"""Physical, analytic and transactional checks of the FP64 energy equation."""

import numpy as np
import pytest
from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver
from DARCY_WARP_PACKAGE.transport import StructuredGrid3D


def test_steady_heat_flux_and_sources(subtests):
    with subtests.test("dry_solid_and_nonuniform_resistance_in_steady_state"):
        _check_dry_solid_and_nonuniform_resistance_in_steady_state()
    with subtests.test("geothermal_flux_and_separate_signed_source"):
        _check_geothermal_flux_and_separate_signed_source()


def _check_dry_solid_and_nonuniform_resistance_in_steady_state():
    grid = StructuredGrid3D(3, 1, 1, x_faces=[0.0, 1.0, 3.0, 4.0])
    # Resistances of the three cells are 1, 1, 1 K/W, including dry rock.
    props = HeatProperties(0.3, dry_conductivity=[1.0, 2.0, 1.0])
    solver = HeatSolver(grid, props, 0.0)
    budget = solver.advance(
        None, water_start=0.0, temperature_boundaries={"xmin": -2.0, "xmax": 10.0}
    )
    np.testing.assert_allclose(
        solver.temperature.ravel(), [0.0, 4.0, 8.0], atol=1.0e-11
    )
    assert abs(budget.error_w) < 1.0e-10
    assert budget.error_j is None and solver.time_s == 0.0


def _check_geothermal_flux_and_separate_signed_source():
    grid = StructuredGrid3D(1, 1, 1, x_faces=[0.0, 2.0], y_faces=[0.0, 3.0])
    props = HeatProperties(0.4, solid_capacity=2.0e6)
    solver = HeatSolver(grid, props, 0.0)
    budget = solver.advance(
        3600.0, water_start=0.0, heat_flux={"zmin": 0.1}, power_w=-1.0
    )
    assert budget.boundary_w == pytest.approx(0.6)
    assert budget.applied_w == pytest.approx(-1.0)
    assert solver.temperature.item() == pytest.approx(-0.4 * 3600 / (6 * 0.6 * 2.0e6))
    assert abs(budget.error_j) < 1.0e-9


def test_water_and_heat_inventory(subtests):
    with subtests.test("drying_rewetting_and_thermal_inventory_are_conservative"):
        _check_drying_rewetting_and_thermal_inventory_are_conservative()
    with subtests.test("gross_simultaneous_injection_withdrawal_and_failed_replay"):
        _check_gross_simultaneous_injection_withdrawal_and_failed_replay()
    with subtests.test("coincident_inflows_are_mixed_before_extraction"):
        _check_coincident_inflows_are_mixed_before_extraction()


def _check_drying_rewetting_and_thermal_inventory_are_conservative():
    solver = HeatSolver(StructuredGrid3D(1, 1, 1), HeatProperties(0.25), 12.0)
    solver.advance(100.0, water_end=0.0, extraction=0.0025)
    assert solver.temperature.item() == pytest.approx(12.0)
    solver.advance(100.0, water_end=0.25, injection=0.0025, injection_temperature=4.0)
    capacity = 0.75 * 2.2e6
    expected = (12 * capacity + 4 * 0.25 * 4.18e6) / (capacity + 0.25 * 4.18e6)
    assert solver.temperature.item() == pytest.approx(expected)
    assert abs(solver.last_budget.error_j) < 1.0e-7


def test_failed_heat_step_rollback(subtests):
    with subtests.test("isolated_component_and_invalid_inputs_fail_without_commit"):
        _check_isolated_component_and_invalid_inputs_fail_without_commit()
    with subtests.test("unconverged_solve_does_not_rotate_temperature"):
        _check_unconverged_solve_does_not_rotate_temperature()


def _check_isolated_component_and_invalid_inputs_fail_without_commit():
    grid = StructuredGrid3D(3, 1, 1, active=[[[True, False, True]]])
    solver = HeatSolver(grid, HeatProperties(0.25), 9.0)
    with pytest.raises(ValueError, match="component"):
        solver.advance(None, temperature_boundaries={"xmin": 14.0})
    with pytest.raises(ValueError, match="masked"):
        solver.advance(10.0, qx=1.0)
    with pytest.raises(ValueError, match="balance"):
        solver.advance(10.0, water_end=0.0)
    with pytest.raises(ValueError, match="temperature"):
        solver.advance(10.0, injection=[1.0, 0.0, 0.0], extraction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="both"):
        solver.advance(
            10.0, temperature_boundaries={"zmin": 8.0}, heat_flux={"zmin": 0.1}
        )
    with pytest.raises(ValueError, match="saturation"):
        solver.advance(10.0, water_start=0.3)
    assert solver.time_s == 0.0 and solver.last_budget is None
    np.testing.assert_array_equal(solver.temperature, [[[9.0, 0.0, 9.0]]])


def _check_gross_simultaneous_injection_withdrawal_and_failed_replay():
    solver = HeatSolver(StructuredGrid3D(1, 1, 1), HeatProperties(0.3), -1.0)
    saved = solver.checkpoint()
    report = solver.advance(
        100.0, injection=0.001, extraction=0.001, injection_temperature=18.0
    )
    c = 0.7 * 2.2e6 + 0.3 * 4.18e6
    expected = (-c + 0.1 * 4.18e6 * 18) / (c + 0.1 * 4.18e6)
    assert solver.temperature.item() == pytest.approx(expected)
    assert report.advective_out_w == pytest.approx(4.18e3 * expected)
    with pytest.raises(ValueError, match="discontinuity"):
        solver.advance(100.0, water_start=0.0)
    assert solver.last_budget is report
    solver.restore(saved)
    assert solver.temperature.item() == -1.0 and solver.time_s == 0.0
    assert (
        solver.advance(
            100.0, injection=0.001, extraction=0.001, injection_temperature=18.0
        )
        == report
    )


def test_analytical_heat_transport(subtests):
    with subtests.test("fourier_mode_with_bulk_storage_and_dispersion"):
        _check_fourier_mode_with_bulk_storage_and_dispersion()
    with subtests.test("advected_gaussian_travels_at_thermal_velocity"):
        _check_advected_gaussian_travels_at_thermal_velocity()


def _check_fourier_mode_with_bulk_storage_and_dispersion():
    grid = StructuredGrid3D(64, 1, 1)
    x = grid.x_centres
    props = HeatProperties(0.25, dispersion_m2_s=5.0e-7)
    solver = HeatSolver(grid, props, np.sin(np.pi * x))
    diffusivity = (2.2 + 4.18e6 * 0.25 * 5.0e-7) / (0.75 * 2.2e6 + 0.25 * 4.18e6)
    for _ in range(40):
        solver.advance(200.0, temperature_boundaries={"xmin": 0.0, "xmax": 0.0})
    exact = np.sin(np.pi * x) * np.exp(-(np.pi**2) * diffusivity * solver.time_s)
    np.testing.assert_allclose(solver.temperature.ravel(), exact, atol=1.3e-4, rtol=0)


def _check_advected_gaussian_travels_at_thermal_velocity():
    grid = StructuredGrid3D(160, 1, 1, x_faces=np.linspace(-4, 4, 161))
    x = grid.x_centres
    width, q = 0.5, 2.0e-6
    solver = HeatSolver(grid, HeatProperties(0.3), np.exp(-0.5 * (x / width) ** 2))
    for _ in range(40):
        solver.advance(1500.0, qx=q, inflow_temperatures={"xmin": 0.0})
    c = 0.7 * 2.2e6 + 0.3 * 4.18e6
    centre = 4.18e6 * q * solver.time_s / c
    spread = np.sqrt(width**2 + 2.0 * 2.2 * solver.time_s / c)
    exact = width / spread * np.exp(-0.5 * ((x - centre) / spread) ** 2)
    result = solver.temperature.ravel()
    assert np.dot(result, x) / result.sum() == pytest.approx(centre, abs=2.0e-6)
    # First-order upwind has a finite numerical spreading error.
    assert np.max(np.abs(result - exact)) < 0.012


def _check_unconverged_solve_does_not_rotate_temperature():
    solver = HeatSolver(
        StructuredGrid3D(12, 1, 1), HeatProperties(0.3), 10.0, maximum_iterations=1
    )
    with pytest.raises(RuntimeError, match="Heat solve"):
        solver.advance(1.0e6, temperature_boundaries={"xmin": 30.0})
    np.testing.assert_array_equal(solver.temperature, 10.0)
    assert solver.time_s == 0.0 and solver.last_budget is None


def test_groundwater_heat_exchange(subtests):
    with subtests.test("native_npf_steady_and_elastic_transient"):
        _check_native_npf_steady_and_elastic_transient()
    with subtests.test("native_2d_changing_saturation_and_opposing_river_exchange"):
        _check_native_2d_changing_saturation_and_opposing_river_exchange()
    with subtests.test(
        "convertible_npf_changes_storage_and_saturation_on_fixed_thermal_grid"
    ):
        _check_convertible_npf_changes_storage_and_saturation_on_fixed_thermal_grid()


def _check_native_npf_steady_and_elastic_transient():
    from DARCY_WARP_PACKAGE.heat import DarcyHeat
    from test_transport_receipts import model_3d

    shape = (2, 2, 5)
    initial = np.broadcast_to(np.linspace(2.0, 1.0, 5), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, :, 0] = fixed[:, :, -1] = 1
    with model_3d(
        shape=shape,
        dx=1.0,
        dy=2.0,
        dz=3.0,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
    ) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
        bridge = DarcyHeat(
            receipt, HeatProperties(0.3), 12.0, time_unit_seconds=86400.0
        )
        report = bridge.advance(
            receipt, duration_s=900.0, package_temperatures={"chd": 12.0}
        )
        assert report.advective_in_w == pytest.approx(6.0 * 4.18e6 * 12.0 / 86400.0)
        model.update_rhs(np.full(shape, 0.01))
        next_head, next_info = model.solve(
            transient=True, head_prev=head, dt=0.5, ss=0.1, sy=0.0
        )
        transient = model.accepted_water_receipt(head=next_head, info=next_info)
        budget = bridge.advance(transient, injection_temperature=12.0)
        assert abs(budget.error_j) < 1.0e-5 and budget.storage_w > 0
        assert bridge.heat.time_s == 44100.0
        np.testing.assert_allclose(bridge.heat.temperature, 12.0, rtol=0.0, atol=1.0e-7)
        with pytest.raises(ValueError, match="Discontinuous"):
            bridge.advance(transient, injection_temperature=12.0)


def _check_native_2d_changing_saturation_and_opposing_river_exchange():
    from DARCY_WARP_PACKAGE.heat import DarcyHeat
    from test_transport_receipts_2d import _model, _options

    shape = (4, 5)
    model, initial = _model(
        recharge=0.305,
        riv_mask=np.ones(shape, dtype=np.int32),
        riv_stage=np.full(shape, 5.5),
        riv_rbot=np.full(shape, 4.5),
        riv_cond=np.full(shape, 0.4),
    )
    with model:
        head, info = model.solve(
            **_options(initial),
            transient=True,
            dt=1.0,
            head_prev=initial,
            sy=0.2,
            ss=0.01,
        )
        receipt = model.accepted_water_receipt(head=head, info=info)
    with pytest.raises(ValueError, match="thickness"):
        DarcyHeat(receipt, HeatProperties(0.3), 10.0, time_unit_seconds=86400.0)
    bridge = DarcyHeat(
        receipt, HeatProperties(0.3), 10.0, time_unit_seconds=86400.0, thickness_m=10.0
    )
    saved = bridge.checkpoint()
    budget = bridge.advance(receipt, injection_temperature=20.0)
    assert budget.advective_in_w > budget.advective_out_w > 0.0
    assert np.min(bridge.heat.temperature) > 10.0
    assert abs(budget.error_w) < 1.0e-6
    bridge.restore(saved)
    assert bridge.advance(receipt, injection_temperature=20.0) == budget


def _check_coincident_inflows_are_mixed_before_extraction():
    from DARCY_WARP_PACKAGE.heat import DarcyHeat
    from test_transport_receipts import model_3d

    shape = (1, 1, 3)
    fixed = np.array([[[1, 0, 1]]], dtype=np.int32)
    with model_3d(
        shape=shape,
        bc_mask=fixed,
        rhs=np.array([[[2.0, 0.0, 0.0]]]),
        wel_entries=[((0, 0, 0), 1.0)],
    ) as model:
        head, info = model.solve()
        receipt = model.accepted_water_receipt(head=head, info=info)
    bridge = DarcyHeat(receipt, HeatProperties(0.3), 10.0, time_unit_seconds=86400.0)
    with pytest.raises(ValueError, match="Missing temperature"):
        bridge.advance(receipt, duration_s=600.0, package_temperatures={"wel": 16.0})
    budget = bridge.advance(
        receipt, package_temperatures={"volumetric": 10.0, "wel": 16.0}
    )
    assert budget.advective_in_w == pytest.approx(36 * 4.18e6 / 86400.0)
    np.testing.assert_allclose(bridge.heat.temperature, 12.0, atol=1.0e-8)


def _check_convertible_npf_changes_storage_and_saturation_on_fixed_thermal_grid():
    from DARCY_WARP_PACKAGE.heat import DarcyHeat
    from test_transport_receipts import model_3d

    shape = (1, 1, 4)
    fixed = np.array([[[1, 0, 0, 1]]], dtype=np.int32)
    initial = np.array([[[0.8, 0.6, 0.4, 0.2]]])
    with model_3d(
        shape=shape,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
        rhs=np.full(shape, 0.01),
    ) as model:
        head, info = model.solve(unconfined=True, top_elevation=1.0)
        receipt = model.accepted_water_receipt(head=head, info=info)
        bridge = DarcyHeat(
            receipt, HeatProperties(0.35), 12.0, time_unit_seconds=86400.0
        )
        heads, history = model.solve_transient_npf(
            head_prev=head,
            dt=[0.1, 0.2],
            ss=0.01,
            sy=0.2,
            unconfined=True,
            top_elevation=1.0,
            source_factors=[2.0, -1.0],
        )
        assert history["accepted_steps"] == 2
        for i, period in enumerate(history["periods"]):
            step = model.accepted_water_receipt(head=heads[i], info=period)
            assert (
                np.max(
                    np.abs(
                        step.saturated_thickness_end - step.saturated_thickness_start
                    )
                )
                > 0.0
            )
            report = bridge.advance(step, injection_temperature=12.0)
            assert abs(report.error_w) < 1.0e-7
        np.testing.assert_allclose(bridge.heat.temperature, 12.0, rtol=0.0, atol=1.0e-6)
