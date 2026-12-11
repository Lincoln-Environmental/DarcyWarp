"""Mass-carrying random walks through real transient layered DarcyWarp flow."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE.transport import (
    RandomWalkTransportSolver,
    darcywarp_particle_positions,
    darcywarp_random_walk_interval,
    darcywarp_transport_grid,
)
from examples.run_native_darcywarp_layered_particles import DAY, _model


def run(output_directory="outputs/native_darcywarp_layered_random_walk"):
    """Compare NumPy and Warp using accepted unconfined flow and full dispersion.

    :param output_directory: Destination for parcel outputs and the compact mass report.
    """
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    model, cell_type = _model()
    controls = dict(
        unconfined=True, npf_cell_type=cell_type, max_outer=80, max_cycles=180
    )
    try:
        initial_head, initial_info = model.solve(**controls)
        if not initial_info["converged"]:
            raise RuntimeError("Native steady initialisation did not converge.")
        steady = model.accepted_water_receipt(head=initial_head, info=initial_info)
        grid = darcywarp_transport_grid(steady)
        heads, history = model.solve_transient_npf(
            dt=[0.5, 0.75, 0.5],
            head_prev=initial_head,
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
                "Native transient history did not accept all requested steps."
            )
        tensor = 1e-7 * np.array(
            [[1.0, 0.15, 0.05], [0.15, 0.6, 0.04], [0.05, 0.04, 0.25]]
        )
        intervals = []
        receipts = []
        clock = 0.0
        for index in range(3):
            receipt = model.accepted_water_receipt(
                head=heads[index], info=history["periods"][index]
            )
            interval = darcywarp_random_walk_interval(
                grid,
                receipt,
                effective_porosity=0.25,
                storage_convention="mobile_pore_volume",
                start_time=clock,
                time_unit_seconds=DAY,
                dispersion=tensor,
                injection_concentration=0.02,
            )
            intervals.append(interval)
            receipts.append(receipt)
            clock = interval.end_time

        # Explicit native release cells retain their ownership even where
        # per-column DIS elevations overlap. One release crosses a real link.
        native_cells = np.repeat(
            np.array([(0, 0, 2), (0, 1, 3), (2, 0, 3), (2, 1, 4)]), 32, axis=0
        )
        generator = np.random.default_rng(20261211)
        fractions = generator.uniform(0.15, 0.85, size=(len(native_cells), 3))
        first = receipts[0]
        link = int(np.argmax(np.abs(first.link_rate)))
        downward = first.link_rate[link] > 0
        donor = first.link_from_cell[link] if downward else first.link_to_cell[link]
        native_cells = np.vstack((native_cells, np.unravel_index(donor, first.shape)))
        fractions = np.vstack((fractions, [0.5, 0.5, 1e-6 if downward else 1 - 1e-6]))
        releases = darcywarp_particle_positions(first, native_cells, fractions)
        cells = np.ravel_multi_index(
            (grid.nz - 1 - native_cells[:, 0], native_cells[:, 1], native_cells[:, 2]),
            grid.shape,
        )
        masses = np.full(len(releases), 1.0 / len(releases))
        results = {}
        replay_errors = {}
        for backend in ("numpy", "warp"):
            solver = RandomWalkTransportSolver(
                grid,
                backend=backend,
                device="cpu",
                maximum_time_step=DAY / 8,
                seed=73,
                particles_per_source=8,
            )
            solver.reset(
                releases,
                masses,
                water_volume=intervals[0].hydraulics.water_volume_start,
                geometry=intervals[0].hydraulics.geometry_start,
                cell_indices=cells,
            )
            checkpoint = solver.checkpoint()
            result = solver.run(intervals)
            result.save(destination / backend)
            results[backend] = result
            solver.restore(checkpoint)
            replay = solver.run(intervals, output_times=[0.5 * DAY])
            replay_errors[backend] = float(
                np.max(
                    np.abs(
                        replay.final_snapshot.positions
                        - result.final_snapshot.positions
                    )
                )
            )

        expected_injection = float(
            sum(
                np.sum(interval.hydraulics.injection_volume) * 0.02
                for interval in intervals
            )
        )
        numpy_state = results["numpy"].final_snapshot
        warp_state = results["warp"].final_snapshot
        report = {
            "kind": "actual_darcywarp_layered_mobile_pore_volume_random_walk",
            "storage_convention": "mobile_pore_volume",
            "native_source_revision": first.source_revision,
            "receipt_api_version": first.api_version,
            "accepted_hydraulic_steps": len(intervals),
            "stochastic_steps": results["numpy"].accepted_steps,
            "initial_parcels": len(releases),
            "final_parcels": len(numpy_state.masses),
            "pass_through_connections": len(first.link_rate),
            "pass_through_release_crossings": int(
                numpy_state.crossing_counts[len(releases) - 1]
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
            "maximum_hydraulic_mobile_storage_difference_m3": float(
                max(
                    np.max(
                        np.abs(
                            interval.hydraulics.hydraulic_storage_change
                            - interval.hydraulics.water_volume_end
                            + interval.hydraulics.water_volume_start
                        )
                    )
                    for interval in intervals
                )
            ),
            "maximum_water_residual_m3_per_day": float(
                max(np.max(np.abs(receipt.cell_residual_rate)) for receipt in receipts)
            ),
            "physical_dispersion_m2_per_s": tensor.tolist(),
            "numpy_warp_position_difference_m": float(
                np.max(np.abs(numpy_state.positions - warp_state.positions))
            ),
            "numpy_warp_mass_difference_kg": float(
                np.max(np.abs(numpy_state.masses - warp_state.masses))
            ),
            "numpy_warp_cells_equal": bool(
                np.array_equal(numpy_state.cells, warp_state.cells)
            ),
            "numpy_warp_status_equal": bool(
                np.array_equal(numpy_state.status, warp_state.status)
            ),
            "checkpoint_output_replay_error_m": replay_errors,
            "expected_injected_mass_kg": expected_injection,
            "budgets": {
                backend: asdict(result.budget) for backend, result in results.items()
            },
        }
        (destination / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return report
    finally:
        model.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
