"""Native unconfined DIS paths with pass-through cells, wells and SFR exchange."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE.transport import (
    ParticleStatus,
    ParticleTracker,
    darcywarp_capture_candidates,
    darcywarp_particle_interval,
    darcywarp_particle_positions,
    darcywarp_transport_grid,
)

DAY = 86400.0


def _model():
    from DARCY_WARP_PACKAGE import WarpDarcySolver3D
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    shape = (3, 2, 7)
    x = np.arange(shape[2], dtype=float)[None, None, :]
    interfaces = np.broadcast_to(
        np.array([12.0, 7.0, 4.0, 0.0])[:, None, None] + 0.08 * x,
        (4, shape[1], shape[2]),
    ).copy()
    passed = np.zeros(shape, dtype=bool)
    passed[1, 0, 2:5] = True
    active = ~passed
    fixed = np.zeros(shape, dtype=np.int32)
    fixed[:, :, [0, -1]] = 1
    initial = np.broadcast_to(9.6 - 0.12 * x, shape).copy()
    reaches = (
        Reach(1.0, 0.4, 8.2, 0.3, 0.03, 0.01, 0.03, cell=(0, 0, 3)),
        Reach(1.0, 0.4, 10.5, 0.3, 0.03, 0.01, 0.03, cell=(0, 0, 4)),
    )
    network = SFRNetwork(reaches, [(0, 1, 1.0)])
    package = SFRPackage(
        network=network,
        inflow=np.array([0.2, 0.0]),
        lateral=np.zeros(2),
        unit_conversion=DAY,
        depth_tolerance=1.0e-11,
    )
    model = WarpDarcySolver3D(
        nx=shape[2],
        ny=shape[1],
        nz=shape[0],
        dx=1.0,
        dy=1.0,
        device="cpu",
        implementation="fast",
        formulation="mf6_6_6_2_npf",
        solver="kcycle",
    )
    conductivity = np.full(shape, 0.2)
    model.build_from_layers(
        z_interfaces=interfaces,
        kx_field=conductivity,
        ky_field=conductivity,
        kz_field=conductivity * 0.2,
        active=active,
        pass_through=passed,
        bc_mask=fixed,
        bc_values=initial,
        initial_head=initial,
        reducing_wel_entries=[((0, 1, 3), 0.03, 12.24, 7.24)],
        sfr_packages=(package,),
    )
    model.enable_water_receipts()
    cell_type = np.zeros(shape, dtype=np.int32)
    cell_type[0] = 1
    return model, cell_type


def run(output_directory="outputs/native_darcywarp_layered_particles"):
    """Run actual accepted hydraulic steps and compare both tracking backends.

    :param output_directory: Destination for physical trajectories and the compact report.
    """
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    model, cell_type = _model()
    controls = dict(
        unconfined=True,
        npf_cell_type=cell_type,
        max_outer=80,
        max_cycles=180,
    )
    try:
        steady_head, steady_info = model.solve(**controls)
        if not steady_info["converged"]:
            raise RuntimeError(
                "The native unconfined layered steady field was not accepted."
            )
        steady = model.accepted_water_receipt(head=steady_head, info=steady_info)
        grid = darcywarp_transport_grid(steady)
        head_history, history = model.solve_transient_npf(
            dt=[0.5, 0.75, 0.5],
            head_prev=steady_head,
            ss=0.001,
            sy=0.2,
            wel_rates=[
                [((0, 1, 2), -0.08)],
                [((0, 1, 2), 0.06)],
                [((0, 1, 2), -0.04)],
            ],
            **controls,
        )
        if history["accepted_steps"] != 3:
            raise RuntimeError(
                "The native unconfined history did not accept all steps."
            )
        receipts = []
        intervals = []
        clock = 0.0
        for index in range(history["accepted_steps"]):
            receipt = model.accepted_water_receipt(
                head=head_history[index], info=history["periods"][index]
            )
            interval = darcywarp_particle_interval(
                grid,
                receipt,
                effective_porosity=0.25,
                start_time=clock,
                time_unit_seconds=DAY,
            )
            receipts.append(receipt)
            intervals.append(interval)
            clock = interval.end_time
        releases = darcywarp_particle_positions(
            receipts[0],
            [(0, 0, 2), (0, 1, 2), (2, 0, 3), (2, 1, 4)],
            local_coordinates=[
                (0.98, 0.4, 0.35),
                (0.4, 0.4, 0.7),
                (0.3, 0.5, 0.8),
                (0.5, 0.6, 0.3),
            ],
        )
        first = receipts[0]
        selected_link = int(np.argmax(np.abs(first.link_rate)))
        downward = first.link_rate[selected_link] > 0.0
        native_donor = (
            first.link_from_cell[selected_link]
            if downward
            else first.link_to_cell[selected_link]
        )
        donor_cell = np.unravel_index(native_donor, first.shape)
        vertical_release = darcywarp_particle_positions(
            first, [donor_cell], (0.5, 0.5, 1.0e-6 if downward else 1.0 - 1.0e-6)
        )
        releases = np.concatenate((releases, vertical_release))
        final_states = {}
        round_trip = {}
        split_error = {}
        for backend in ("numpy", "warp"):
            tracker = ParticleTracker(
                grid, backend=backend, device="cpu", sink_policy="pass"
            )
            tracker.reset(releases, start_time=0.0)
            result = tracker.run(intervals)
            result.save(destination / backend)
            final = result.final_snapshot
            if np.any(final.status != ParticleStatus.ACTIVE):
                raise RuntimeError(
                    "The selected interior releases should remain active."
                )
            final_states[backend] = final
            reverse = ParticleTracker(
                grid,
                backend=backend,
                device="cpu",
                sink_policy="pass",
                direction="backward",
            )
            reverse.reset(final.positions, cell_indices=final.cells, start_time=clock)
            reverse.run(intervals)
            round_trip[backend] = float(
                np.max(np.abs(reverse.snapshot().positions - releases))
            )
            split = ParticleTracker(
                grid, backend=backend, device="cpu", sink_policy="pass"
            )
            split.reset(releases, start_time=0.0)
            split.run(intervals, output_times=[0.2 * DAY, 0.9 * DAY, 1.4 * DAY])
            split_error[backend] = float(
                np.max(np.abs(split.snapshot().positions - final.positions))
            )

        # Capture and reverse release use real signed exchanges, including
        # a supply-limited losing reach and a head-dependent reducing well.
        capture_positions = darcywarp_particle_positions(
            steady, [(0, 0, 3), (0, 1, 3)], endpoint="end"
        )
        steady_interval = darcywarp_particle_interval(
            grid,
            steady,
            effective_porosity=0.25,
            start_time=0.0,
            time_unit_seconds=DAY,
            steady_duration=DAY,
        )
        capture = ParticleTracker(grid, sink_policy="stop")
        capture.reset(capture_positions, start_time=0.0)
        capture.advance(steady_interval)
        captured = capture.snapshot()
        candidates = darcywarp_capture_candidates(
            steady,
            captured.cells,
            time_unit_seconds=DAY,
        )
        backward_source = ParticleTracker(
            grid, direction="backward", sink_policy="stop"
        )
        backward_source.reset(
            darcywarp_particle_positions(steady, [(0, 0, 4)], endpoint="end"),
            start_time=DAY,
        )
        backward_source.advance(steady_interval)
        source = backward_source.snapshot()
        source_candidates = darcywarp_capture_candidates(
            steady,
            source.cells,
            time_unit_seconds=DAY,
            direction="backward",
        )
        report = {
            "kind": "actual_darcywarp_unconfined_layered_particle_validation",
            "native_source_revision": steady.source_revision,
            "receipt_api_version": steady.api_version,
            "native_time_unit": "day",
            "tracker_time_unit": "second",
            "shape": list(steady.shape),
            "accepted_transient_steps": len(intervals),
            "pass_through_connections": int(len(steady.link_rate)),
            "maximum_head_change_m": float(
                np.max(np.abs(head_history[-1] - steady_head))
            ),
            "maximum_saturated_thickness_change_m": float(
                max(
                    np.max(
                        np.abs(
                            receipt.saturated_thickness_end
                            - receipt.saturated_thickness_start
                        )
                    )
                    for receipt in receipts
                )
            ),
            "maximum_water_residual_m3_per_day": float(
                max(
                    np.max(np.abs(receipt.cell_residual_rate))
                    for receipt in [steady, *receipts]
                )
            ),
            "numpy_warp_position_difference_m": float(
                np.max(
                    np.abs(
                        final_states["numpy"].positions - final_states["warp"].positions
                    )
                )
            ),
            "round_trip_error_m": round_trip,
            "output_subdivision_error_m": split_error,
            "transient_face_crossings": int(
                np.sum(final_states["numpy"].crossing_counts)
            ),
            "pass_through_marker_crossings": int(
                final_states["numpy"].crossing_counts[-1]
            ),
            "captured_status": captured.status.tolist(),
            "capture_packages": [
                [entry.package for entry in group] for group in candidates
            ],
            "capture_identifiers": [
                [entry.identifier for entry in group] for group in candidates
            ],
            "backward_source_status": source.status.tolist(),
            "backward_source_packages": [
                [entry.package for entry in group] for group in source_candidates
            ],
            "sfr_applied_groundwater_rates_m3_per_day": steady.package_entries[
                "sfr"
            ].rates.tolist(),
            "reducing_well_applied_rates_m3_per_day": steady.package_entries[
                "reducing_wel"
            ].rates.tolist(),
        }
        (destination / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return report
    finally:
        model.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
