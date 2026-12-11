"""Actual DarcyWarp 3D steady/transient paths and steady random-walk transport.

The installed DarcyWarp package owns flow and transport.
Native flow uses metres/days; transport uses SI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE.transport import (
    ParticleTracker,
    RandomWalkTransportSolver,
    darcywarp_particle_interval,
    darcywarp_transport_grid,
    darcywarp_transport_interval,
)

DAY = 86400.0


def _model():
    from DARCY_WARP_PACKAGE import WarpDarcySolver3D

    shape = (3, 5, 11)
    interfaces = np.broadcast_to(
        np.array([15.0, 10.0, 6.0, 3.0])[:, None, None], (4, 5, 11)
    ).copy()
    z = 0.5 * (interfaces[:-1] + interfaces[1:])
    y = np.arange(shape[1], dtype=float)[None, :, None] + 0.5
    x = np.arange(shape[2], dtype=float)[None, None, :] + 0.5
    analytical_head = 24.0 - 0.1 * x - 0.04 * y + 0.03 * z
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[[0, -1], :, :] = 1
    fixed[:, [0, -1], :] = 1
    fixed[:, :, [0, -1]] = 1
    model = WarpDarcySolver3D(
        nx=shape[2],
        ny=shape[1],
        nz=shape[0],
        dx=1.0,
        dy=1.0,
        device="cpu",
        implementation="fast",
        solver="kcycle",
        formulation="mf6_6_6_2_npf",
    )
    conductivity = np.full(shape, 0.2)
    model.build_from_layers(
        z_interfaces=interfaces,
        kx_field=conductivity,
        ky_field=conductivity,
        kz_field=conductivity,
        active=np.ones(shape, dtype=np.int32),
        bc_mask=fixed,
        bc_values=np.where(fixed, analytical_head, 0.0),
        initial_head=np.full(shape, 24.0),
    )
    model.enable_water_receipts()
    return model, analytical_head


def _track(grid, intervals, positions, output):
    results = {}
    for backend in ("numpy", "warp"):
        tracker = ParticleTracker(
            grid, backend=backend, device="cpu", sink_policy="pass"
        )
        tracker.reset(positions, start_time=intervals[0].start_time)
        result = tracker.run(intervals)
        result.save(output / backend)
        final = result.snapshots[-1]
        reverse = ParticleTracker(
            grid,
            backend=backend,
            device="cpu",
            direction="backward",
            sink_policy="pass",
        )
        reverse.reset(final.positions, start_time=intervals[-1].end_time)
        reverse.run(intervals)
        results[backend] = {
            "final": final,
            "round_trip_error": float(
                np.max(np.abs(reverse.snapshot().positions - positions))
            ),
        }
    return results


def run(output_directory="outputs/native_darcywarp_particles", *, particle_count=4096):
    """Solve actual steady and transient DarcyWarp fields, then track their receipts.

    :param output_directory: Directory for path, hydraulic and mass outputs.
    :param particle_count: Single seeded ensemble size for the steady Gaussian check.
    """
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    model, analytical_head = _model()
    controls = dict(
        max_outer=20,
        max_cycles=150,
        abs_tol_min=1.0e-13,
        final_budget_relative_tol=1.0e-12,
    )
    porosity = 0.25
    positions = np.array([[3.2, 2.15, 7.2], [4.3, 2.35, 8.1], [5.1, 2.6, 7.8]])
    try:
        steady_head, steady_info = model.solve(**controls)
        if not steady_info["converged"]:
            raise RuntimeError(
                "DarcyWarp steady example failed its native acceptance gate."
            )
        steady = model.accepted_water_receipt(head=steady_head, info=steady_info)
        grid = darcywarp_transport_grid(steady)
        stationary = darcywarp_particle_interval(
            grid,
            steady,
            effective_porosity=porosity,
            start_time=0.0,
            time_unit_seconds=DAY,
            steady_duration=2.0 * DAY,
        )
        steady_paths = _track(grid, [stationary], positions, output / "steady_paths")
        exact_velocity_day = np.array([0.08, 0.032, -0.024])
        exact_end = positions + 2.0 * exact_velocity_day

        durations = np.array([0.25, 0.4, 0.35])
        wells = [[((1, 2, 6), -0.025)], [((1, 2, 6), 0.018)], [((1, 2, 6), -0.012)]]
        heads, history = model.solve_transient_npf(
            dt=durations,
            head_prev=steady_head,
            ss=0.01,
            sy=0.0,
            wel_rates=wells,
            **controls,
        )
        if history["accepted_steps"] != len(durations):
            raise RuntimeError(
                "DarcyWarp transient example did not accept every requested step."
            )
        periods = history["periods"]
        receipts = []
        intervals = []
        clock = 0.0
        for index in range(history["accepted_steps"]):
            receipt = model.accepted_water_receipt(
                head=heads[index], info=periods[index]
            )
            packet = darcywarp_particle_interval(
                grid,
                receipt,
                effective_porosity=porosity,
                start_time=clock,
                time_unit_seconds=DAY,
            )
            receipts.append(receipt)
            intervals.append(packet)
            clock = packet.end_time
        transient_paths = _track(grid, intervals, positions, output / "transient_paths")

        dispersion_day = np.array(
            [
                [1.0e-4, 2.0e-5, -1.0e-5],
                [2.0e-5, 7.0e-5, 1.0e-5],
                [-1.0e-5, 1.0e-5, 4.0e-5],
            ]
        )
        transport = darcywarp_transport_interval(
            grid,
            steady,
            effective_porosity=porosity,
            start_time=0.0,
            time_unit_seconds=DAY,
            steady_duration=2.0 * DAY,
            dispersion=dispersion_day / DAY,
        )
        centre = np.array([4.2, 2.3, 7.8])
        release = np.broadcast_to(centre, (particle_count, 3)).copy()
        random_walk = RandomWalkTransportSolver(
            grid,
            backend="warp",
            device="cpu",
            seed=1729,
            maximum_time_step=0.1 * DAY,
        )
        random_walk.reset(
            release,
            np.full(particle_count, 1.0 / particle_count),
            water_volume=transport.water_volume_start,
        )
        random_result = random_walk.run([transport])
        random_result.save(output / "random_walk")
        snapshot = random_walk.snapshot()
        expected_mean = centre + 2.0 * exact_velocity_day
        expected_covariance = 4.0 * dispersion_day
        empirical_mean = np.mean(snapshot.positions, axis=0)
        empirical_covariance = np.cov(snapshot.positions, rowvar=False, ddof=0)
        standard_error = np.sqrt(np.diag(expected_covariance) / particle_count)
        statistics = {
            "particles": particle_count,
            "mean": empirical_mean.tolist(),
            "expected_mean": expected_mean.tolist(),
            "mean_standard_errors": (
                (empirical_mean - expected_mean) / standard_error
            ).tolist(),
            "covariance": empirical_covariance.tolist(),
            "expected_covariance": expected_covariance.tolist(),
            "relative_covariance_error": float(
                np.linalg.norm(empirical_covariance - expected_covariance)
                / np.linalg.norm(expected_covariance)
            ),
            "mass_error_kg": random_walk.last_budget.mass_error,
            "particle_mass_kg": float(np.sum(snapshot.masses)),
        }
        elastic_rejected = False
        try:
            darcywarp_transport_interval(
                grid,
                receipts[0],
                effective_porosity=porosity,
                start_time=0.0,
                time_unit_seconds=DAY,
            )
        except ValueError as error:
            if "hydraulic storage differs" not in str(error):
                raise
            elastic_rejected = True
        summary = {
            "native_source_revision": steady.source_revision,
            "flow_formulation": "mf6_6_6_2_npf",
            "native_time_unit": "days",
            "tracking_time_unit": "seconds",
            "steady_head_maximum_error_m": float(
                np.max(np.abs(steady_head - analytical_head))
            ),
            "steady_path_maximum_error_m": max(
                float(np.max(np.abs(value["final"].positions - exact_end)))
                for value in steady_paths.values()
            ),
            "native_transient_intervals": len(intervals),
            "maximum_transient_head_change_m": float(
                np.max(np.abs(heads - steady_head))
            ),
            "maximum_hydraulic_storage_volume_m3": max(
                float(np.max(np.abs(packet.hydraulic_storage_change)))
                for packet in intervals
            ),
            "mobile_water_change_m3": max(
                float(
                    np.max(np.abs(packet.water_volume_end - packet.water_volume_start))
                )
                for packet in intervals
            ),
            "maximum_native_water_residual_m3_day": max(
                float(np.max(np.abs(receipt.cell_residual_rate)))
                for receipt in [steady, *receipts]
            ),
            "steady_numpy_warp_difference_m": float(
                np.max(
                    np.abs(
                        steady_paths["numpy"]["final"].positions
                        - steady_paths["warp"]["final"].positions
                    )
                )
            ),
            "transient_numpy_warp_difference_m": float(
                np.max(
                    np.abs(
                        transient_paths["numpy"]["final"].positions
                        - transient_paths["warp"]["final"].positions
                    )
                )
            ),
            "steady_backward_errors_m": {
                name: value["round_trip_error"] for name, value in steady_paths.items()
            },
            "transient_backward_errors_m": {
                name: value["round_trip_error"]
                for name, value in transient_paths.items()
            },
            "transient_final_status": transient_paths["numpy"]["final"].status.tolist(),
            "elastic_storage_mass_transport_rejected": elastic_rejected,
            "random_walk": statistics,
        }
        np.savez_compressed(
            output / "native_water_history.npz",
            head_start=steady_head,
            head_end=heads,
            times=np.array([0.0, *[packet.end_time for packet in intervals]]),
            hydraulic_storage_change=np.stack(
                [packet.hydraulic_storage_change for packet in intervals]
            ),
            qx_volume=np.stack([packet.qx_volume for packet in intervals]),
            qy_volume=np.stack([packet.qy_volume for packet in intervals]),
            qz_volume=np.stack([packet.qz_volume for packet in intervals]),
            injection_volume=np.stack(
                [packet.injection_volume for packet in intervals]
            ),
            extraction_volume=np.stack(
                [packet.extraction_volume for packet in intervals]
            ),
        )
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        model.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
