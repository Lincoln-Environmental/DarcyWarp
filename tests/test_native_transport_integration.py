"""Actual DarcyWarp flow-to-transport integration regressions."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.transport import (
    ParticleStatus,
    ParticleTracker,
    RandomWalkTransportSolver,
    TransientTransportSolver,
)
from DARCY_WARP_PACKAGE.transport.native import (
    darcywarp_particle_interval,
    darcywarp_transport_grid,
)

DAY = 86400.0


def _native():
    warp = pytest.importorskip("warp")
    if warp.__version__ != "1.17.0":
        pytest.skip(
            "The pinned native DarcyWarp transient implementation requires Warp 1.17.0."
        )
    import DARCY_WARP_PACKAGE as native

    for name in ("WarpDarcySolver", "WarpDarcySolver3D"):
        solver = getattr(native, name, None)
        assert callable(getattr(solver, "enable_water_receipts", None))
    return native


def test_paths_and_transient_mobile_water(subtests, tmp_path_factory):
    with subtests.test("actual_3d_darcywarp_paths_transient_storage_and_random_walk"):
        _check_actual_3d_darcywarp_paths_transient_storage_and_random_walk(
            tmp_path_factory.mktemp("model")
        )
    with subtests.test("actual_transient_eulerian_solute_uses_accepted_mobile_water"):
        _check_actual_transient_eulerian_solute_uses_accepted_mobile_water(
            tmp_path_factory.mktemp("model")
        )


def _check_actual_3d_darcywarp_paths_transient_storage_and_random_walk(tmp_path):
    _native()
    from examples.run_native_darcywarp_particles import run

    summary = run(tmp_path, particle_count=4096)
    assert summary["steady_head_maximum_error_m"] < 1e-10
    assert summary["steady_path_maximum_error_m"] < 1e-10
    assert summary["native_transient_intervals"] == 3
    assert summary["maximum_hydraulic_storage_volume_m3"] > 0
    assert summary["maximum_transient_head_change_m"] > 0
    assert summary["mobile_water_change_m3"] == 0
    assert summary["steady_numpy_warp_difference_m"] < 2e-12
    assert summary["transient_numpy_warp_difference_m"] < 2e-12
    assert max(summary["steady_backward_errors_m"].values()) < 2e-12
    assert max(summary["transient_backward_errors_m"].values()) < 2e-12
    assert np.all(
        np.asarray(summary["transient_final_status"]) == ParticleStatus.ACTIVE
    )
    assert summary["elastic_storage_mass_transport_rejected"]
    statistics = summary["random_walk"]
    assert statistics["particles"] == 4096
    assert np.max(np.abs(statistics["mean_standard_errors"])) < 4
    assert statistics["relative_covariance_error"] < 0.08
    assert abs(statistics["mass_error_kg"]) < 1e-12


def _check_actual_transient_eulerian_solute_uses_accepted_mobile_water(tmp_path):
    _native()
    from examples.run_native_solute_transport import run

    report = run(tmp_path)
    assert report["accepted_hydraulic_steps"] == 4
    assert report["maximum_mobile_water_change_m3"] > 0
    assert report["numpy_warp_concentration_difference"] < 2e-12
    for backend in ("numpy", "warp"):
        assert report["uniform_concentration_error"][backend] < 2e-12
        budget = report["budgets"][backend]
        assert budget["injection"] > 0
        assert budget["extraction"] > 0
        assert abs(budget["mass_error"]) < 1e-12


def test_two_dimensional_paths_and_reversal(subtests):
    with subtests.test("actual_2d_confined_paths_gross_wells_and_storage"):
        _check_actual_2d_confined_paths_gross_wells_and_storage()
    with subtests.test(
        "actual_2d_unconfined_substep_history_keeps_mobile_water_and_reversibility"
    ):
        _check_actual_2d_unconfined_substep_history_keeps_mobile_water_and_reversibility()


def _check_actual_2d_confined_paths_gross_wells_and_storage():
    native = _native()
    shape = (2, 5)
    exact_head = np.broadcast_to(np.linspace(2.0, 1.0, 5), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, 0] = fixed[:, -1] = 1
    porosity = np.broadcast_to(np.array([0.2, 0.3])[:, None], shape).copy()
    initial_positions = np.array([[3.2, 1.0, 0.5], [7.2, 3.0, 0.5]])
    with native.WarpDarcySolver(
        nx=5, ny=2, dx=2.0, device="cpu", solver_type="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=np.full(shape, 3.0),
            R_field=0.0,
            active=np.ones(shape, dtype=np.int32),
            bc_mask=fixed,
            bc_values=exact_head,
            wel_entries=[((0, 2), 0.4), ((0, 2), -0.4)],
        )
        model.enable_water_receipts()
        head, info = model.solve(
            initial_head=exact_head, rel_tol=1e-12, abs_tol_min=1e-12
        )
        assert info["converged"]
        np.testing.assert_allclose(head, exact_head, rtol=0, atol=1e-10)
        steady = model.accepted_water_receipt(head=head, info=info)
        np.testing.assert_allclose(steady.qx_rate[:, 1:-1], 0.75, rtol=0, atol=1e-11)
        assert steady.source_components["wel"].injection_rate[0, 2] == pytest.approx(
            0.4
        )
        assert steady.source_components["wel"].extraction_rate[0, 2] == pytest.approx(
            0.4
        )
        grid = model.transport_grid(head=head, info=info)
        stationary = model.particle_interval(
            grid,
            head=head,
            info=info,
            effective_porosity=porosity,
            saturated_thickness=4.0,
            start_time=0,
            time_unit_seconds=DAY,
            steady_duration=DAY,
        )
        np.testing.assert_allclose(
            stationary.water_volume_start, 16 * porosity[None], rtol=0, atol=0
        )
        dissolved = model.solute_interval(
            grid,
            head=head,
            info=info,
            effective_porosity=porosity,
            saturated_thickness=4.0,
            start_time=0,
            time_unit_seconds=DAY,
            steady_duration=DAY,
            dispersion=1e-7,
            injection_concentration=0.05,
        )
        for backend in ("numpy", "warp"):
            solute = TransientTransportSolver(grid, backend=backend, device="cpu")
            solute.reset(0.05, water_volume=dissolved.water_volume_start)
            solute_account = solute.advance(dissolved).budget
            np.testing.assert_allclose(
                solute.snapshot()["concentration"], 0.05, atol=1e-12
            )
            assert abs(solute_account.mass_error) < 1e-12
            assert solute_account.injection > 0
            assert solute_account.extraction == pytest.approx(solute_account.injection)
        model.update_R_in_place(0.01)
        changed_head, changed_info = model.solve(
            initial_head=head,
            transient=True,
            storage_coeff=0.2,
            head_prev=head,
            dt=0.5,
            rel_tol=1e-12,
            abs_tol_min=1e-12,
        )
        assert changed_info["converged"]
        transient = model.accepted_water_receipt(head=changed_head, info=changed_info)
        assert np.max(np.abs(transient.storage_uptake_rate)) > 0
        assert transient.storage_uptake_rate[0, 1] > 0
        assert transient.extraction_rate[0, 1] == 0
        evolving = model.particle_interval(
            grid,
            head=changed_head,
            info=changed_info,
            effective_porosity=porosity,
            saturated_thickness=4.0,
            start_time=DAY,
            time_unit_seconds=DAY,
        )
        np.testing.assert_array_equal(
            evolving.water_volume_start, evolving.water_volume_end
        )
        assert np.max(np.abs(evolving.hydraulic_storage_change)) > 0
        history = [stationary, evolving]
        final_positions = []
        final_random_walk = []
        expected_stationary = initial_positions.copy()
        expected_stationary[:, 0] += [0.46875, 0.3125]
        for backend in ("numpy", "warp"):
            forward = ParticleTracker(
                grid, backend=backend, device="cpu", sink_policy="pass"
            )
            forward.reset(initial_positions, start_time=0)
            result = forward.run(history, output_times=[DAY])
            np.testing.assert_allclose(
                result.snapshots[1].positions, expected_stationary, rtol=0, atol=1e-10
            )
            assert np.all(result.final_snapshot.status == ParticleStatus.ACTIVE)
            final_positions.append(result.final_snapshot.positions)
            backward = ParticleTracker(
                grid,
                backend=backend,
                device="cpu",
                direction="backward",
                sink_policy="pass",
            )
            backward.reset(result.final_snapshot.positions, start_time=1.5 * DAY)
            backward.run(history)
            np.testing.assert_allclose(
                backward.snapshot().positions, initial_positions, rtol=0, atol=2e-12
            )
            capture = ParticleTracker(grid, backend=backend, device="cpu")
            capture.reset([[3.2, 1.0, 0.5], [5.0, 1.0, 0.5]], start_time=DAY)
            capture.advance(evolving)
            np.testing.assert_array_equal(
                capture.snapshot().status, [ParticleStatus.ACTIVE, ParticleStatus.SINK]
            )
            assert capture.snapshot().times[1] == DAY
            mass_interval = model.random_walk_interval(
                grid,
                head=changed_head,
                info=changed_info,
                effective_porosity=porosity,
                saturated_thickness=4.0,
                storage_convention="mobile_pore_volume",
                start_time=DAY,
                time_unit_seconds=DAY,
                dispersion=1e-7,
                injection_concentration=0.05,
            )
            walk = RandomWalkTransportSolver(
                grid,
                backend=backend,
                device="cpu",
                seed=22,
                maximum_time_step=DAY / 8,
                particles_per_source=4,
            )
            walk.reset(
                initial_positions,
                [0.5, 0.5],
                water_volume=evolving.water_volume_start,
                start_time=DAY,
            )
            account = walk.advance(mass_interval).budget
            assert abs(account.mass_error) < 1e-12
            assert account.injection == pytest.approx(
                np.sum(evolving.injection_volume) * 0.05
            )
            assert np.max(np.abs(evolving.hydraulic_storage_change)) > 0
            np.testing.assert_array_equal(
                walk.water_volume, evolving.water_volume_start
            )
            np.testing.assert_array_equal(walk.snapshot().positions[:2, 2], [0.5, 0.5])
            final_random_walk.append(walk.snapshot())
        np.testing.assert_allclose(
            final_positions[0], final_positions[1], rtol=0, atol=2e-12
        )
        np.testing.assert_allclose(
            final_random_walk[0].positions,
            final_random_walk[1].positions,
            rtol=0,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            final_random_walk[0].masses, final_random_walk[1].masses, rtol=0, atol=1e-14
        )


def test_layered_paths_and_pass_through(subtests, tmp_path_factory):
    with subtests.test(
        "actual_layered_random_walk_with_independent_storage_and_moving_geometry"
    ):
        _check_actual_layered_random_walk_with_independent_storage_and_moving_geometry(
            tmp_path_factory.mktemp("model")
        )
    with subtests.test(
        "actual_unconfined_layered_pass_through_and_applied_package_paths"
    ):
        _check_actual_unconfined_layered_pass_through_and_applied_package_paths(
            tmp_path_factory.mktemp("model")
        )


def _check_actual_layered_random_walk_with_independent_storage_and_moving_geometry(
    tmp_path,
):
    _native()
    from examples.run_native_darcywarp_layered_random_walk import run

    report = run(tmp_path)
    assert report["accepted_hydraulic_steps"] == 3
    assert report["maximum_saturated_thickness_change_m"] > 0.01
    assert report["maximum_hydraulic_mobile_storage_difference_m3"] > 1e-4
    assert report["maximum_water_residual_m3_per_day"] < 1e-8
    assert report["pass_through_release_crossings"] >= 1
    assert report["numpy_warp_cells_equal"]
    assert report["numpy_warp_status_equal"]
    assert report["numpy_warp_position_difference_m"] < 2e-12
    assert report["numpy_warp_mass_difference_kg"] < 1e-14
    assert max(report["checkpoint_output_replay_error_m"].values()) == 0
    assert report["final_parcels"] > report["initial_parcels"]
    for budget in report["budgets"].values():
        assert budget["initial_mass"] == pytest.approx(1)
        assert budget["injection"] == pytest.approx(report["expected_injected_mass_kg"])
        assert budget["extraction"] > 0
        assert abs(budget["mass_error"]) < 1e-12


def _check_actual_unconfined_layered_pass_through_and_applied_package_paths(tmp_path):
    _native()
    from examples.run_native_darcywarp_layered_particles import run

    summary = run(tmp_path)
    assert summary["receipt_api_version"] == 2
    assert summary["accepted_transient_steps"] == 3
    assert summary["pass_through_connections"] == 3
    assert summary["pass_through_marker_crossings"] >= 1
    assert summary["maximum_saturated_thickness_change_m"] > 0.01
    assert summary["maximum_water_residual_m3_per_day"] < 1e-8
    assert summary["numpy_warp_position_difference_m"] < 2e-12
    assert max(summary["round_trip_error_m"].values()) < 2e-12
    assert max(summary["output_subdivision_error_m"].values()) < 2e-12
    assert summary["captured_status"] == [ParticleStatus.SINK, ParticleStatus.SINK]
    assert summary["capture_packages"] == [["sfr"], ["reducing_wel"]]
    assert summary["backward_source_status"] == [ParticleStatus.SOURCE]
    assert summary["backward_source_packages"] == [["sfr"]]
    stream_rates = summary["sfr_applied_groundwater_rates_m3_per_day"]
    assert stream_rates[0] < 0 < stream_rates[1]
    assert -0.03 < summary["reducing_well_applied_rates_m3_per_day"][0] < 0


def _check_actual_2d_unconfined_substep_history_keeps_mobile_water_and_reversibility():
    native = _native()
    shape = (4, 5)
    initial = np.broadcast_to(np.linspace(4.5, 4.0, shape[1]), shape).copy()
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, 0] = fixed[:, -1] = 1
    active = np.ones(shape, dtype=np.int32)
    bottom, top = np.zeros(shape), np.full(shape, 10.0)
    conductivity = np.ones(shape)
    with native.WarpDarcySolver(
        nx=5, ny=4, dx=2.0, device="cpu", solver_type="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=initial.copy(),
            R_field=0.0,
            active=active,
            bc_mask=fixed,
            bc_values=initial,
        )
        model.enable_water_receipts()
        steady_head, steady_info = model.solve(
            formulation="unconfined",
            solver="unconfined_semismooth_newton_kcycle",
            initial_head=initial,
            K_field=conductivity,
            zbot_field=bottom,
            ztop_field=top,
        )
        assert steady_info["converged"]
        heads, history = model.solve_transient_2d_unconfined(
            solver="unconfined_semismooth_newton_kcycle",
            initial_head=steady_head,
            recharge_rates=[0.01, -0.005],
            k_field=conductivity,
            zbot_field=bottom,
            ztop_field=top,
            sy=0.2,
            ss=0.001,
            dt=0.2,
            active=active,
            bc_mask=fixed,
            bc_values=initial,
            solve_controls={"experimental_max_dt": 0.1},
        )
        steps = history["water_receipt_steps"]
        assert len(steps) == 4
        assert len(heads) == 2
        packets = []
        clock = 0.0
        grid = None
        for step in steps:
            receipt = model.accepted_water_receipt(head=step["head"], info=step)
            if grid is None:
                grid = darcywarp_transport_grid(receipt)
            packet = darcywarp_particle_interval(
                grid,
                receipt,
                effective_porosity=0.25,
                start_time=clock,
                time_unit_seconds=DAY,
            )
            np.testing.assert_allclose(
                packet.water_volume_end[0],
                receipt.saturated_thickness_end,
                rtol=0,
                atol=0,
            )
            packets.append(packet)
            clock = packet.end_time
        assert clock == pytest.approx(0.4 * DAY)
        assert (
            np.max(np.abs(packets[0].water_volume_end - packets[0].water_volume_start))
            > 0
        )
        positions = np.array([[3.2, 3.0, 0.5], [5.1, 5.0, 0.7]])
        finals = []
        for backend in ("numpy", "warp"):
            forward = ParticleTracker(
                grid, backend=backend, device="cpu", sink_policy="pass"
            )
            forward.reset(positions, start_time=0.0)
            result = forward.run(packets, output_times=[0.05 * DAY, 0.25 * DAY])
            final = result.final_snapshot
            finals.append(final.positions)
            assert np.all(final.status == ParticleStatus.ACTIVE)
            np.testing.assert_array_equal(final.positions[:, 2], positions[:, 2])
            reverse = ParticleTracker(
                grid,
                backend=backend,
                device="cpu",
                direction="backward",
                sink_policy="pass",
            )
            reverse.reset(final.positions, cell_indices=final.cells, start_time=clock)
            reverse.run(packets)
            np.testing.assert_allclose(
                reverse.snapshot().positions, positions, rtol=0, atol=2e-12
            )
        np.testing.assert_allclose(finals[0], finals[1], rtol=0, atol=2e-12)
