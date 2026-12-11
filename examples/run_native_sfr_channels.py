"""Actual transient DarcyWarp SFR branches, diversion, merge and channel markers."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from DARCY_WARP_PACKAGE.channel_particles import (
    ChannelParticleStatus,
    ChannelParticleTracker,
    channel_exchange_candidates,
    darcywarp_channel_handoff_candidates,
)


def _native_model():
    from DARCY_WARP_PACKAGE import WarpDarcySolver3D
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    reaches = []
    for index in range(6):
        reaches.append(
            Reach(
                length=2.0,
                width=2.0,
                bed_top=-1.0 if index == 2 else 0.0,
                bed_thickness=0.1,
                bed_k=0.005 if index in (0, 2) else 0.0,
                slope=0.01,
                manning_n=0.03,
                cell=(0, 0, 0) if index in (0, 2) else None,
                cross_section=((0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (2.0, 1.0, 1.0))
                if index == 4
                else (),
            )
        )
    network = SFRNetwork(
        reaches,
        [(0, 1, 0.6), (0, 2, 0.4), (1, 4, 1.0), (2, 4, 1.0), (3, 4, 1.0)],
        diversions=[(0, 3, "FRACTION")],
    )
    package = SFRPackage(
        network=network,
        inflow=np.array([4.0, 0, 0, 0, 0, 7.0]),
        lateral=np.zeros(6),
        diversion_values=np.array([0.25]),
        reach_status=np.array([1, 1, 1, 1, -1, 0]),
        constant_stage=np.array([0.0, 0.0, -1.0, 0.0, 0.75, 0.0]),
        storage_weight=1.0,
        initial_stage=np.array([0.5, 0.5, -0.5, 0.5, 0.5, 0.0]),
        depth_tolerance=1e-10,
    )
    shape = (1, 1, 1)
    model = WarpDarcySolver3D(
        nx=1,
        ny=1,
        nz=1,
        dx=1.0,
        dy=1.0,
        device="cpu",
        implementation="fast",
        formulation="mf6_6_6_2_npf",
    )
    model.build_from_layers(
        z_interfaces=np.array([1.0, 0.0])[:, None, None],
        kx_field=np.ones(shape),
        ky_field=np.ones(shape),
        kz_field=np.ones(shape),
        active=np.ones(shape, dtype=np.int32),
        bc_mask=np.zeros(shape, dtype=np.int32),
        bc_values=np.zeros(shape),
        initial_head=np.full(shape, 0.5),
        ghb_conductance=10.0,
        ghb_head=0.5,
        sfr_packages=(package,),
    )
    model.enable_water_receipts()
    second = replace(package, inflow=np.array([6.0, 0, 0, 0, 0, 7.0]))
    return model, (package, second)


def run(output_directory="outputs/native_sfr_channels", *, particle_count=1024):
    """Trace actual accepted channel endpoints with NumPy and Warp CPU.

    :param output_directory: Destination for reach-distance paths and metrics.
    :param particle_count: Number of ordinary markers released near the first split.
    """
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    model, packages = _native_model()
    try:
        initial, steady_info = model.solve(unconfined=True)
        if not steady_info["converged"]:
            raise RuntimeError("The native SFR steady field was not accepted.")
        network = model.channel_network(head=initial, info=steady_info)
        heads, history = model.solve_transient_npf(
            unconfined=True,
            head_prev=initial,
            dt=[0.3, 0.3],
            ss=0.01,
            sy=0.2,
            sfr_forcing=[(packages[0],), (packages[1],)],
        )
        if history["accepted_steps"] != 2:
            raise RuntimeError(
                "Both native SFR transient routing steps must be accepted."
            )
        receipts = [
            model.accepted_water_receipt(
                head=heads[index], info=history["periods"][index]
            )
            for index in range(history["accepted_steps"])
        ]
        packets = []
        clock = 0.0
        for index in range(history["accepted_steps"]):
            packet = model.channel_interval(
                network,
                head=heads[index],
                info=history["periods"][index],
                start_time=clock,
                time_unit_seconds=1.0,
            )
            packets.append(packet)
            clock = packet.end_time
        count = int(particle_count)
        release_reaches = np.concatenate((np.zeros(count, dtype=np.int64), [1, 2, 3]))
        release_distances = np.full(count + 3, 1.98)
        final = {}
        subdivision = {}
        for backend in ("numpy", "warp"):
            tracker = ChannelParticleTracker(
                network, backend=backend, sink_policy="pass", seed=2026
            )
            tracker.reset(release_reaches, release_distances, 0.0)
            paths = tracker.run(packets, output_times=[0.1, 0.25, 0.4])
            paths.write(destination / backend)
            final[backend] = tracker.snapshot()
            tracker.reset(release_reaches, release_distances, 0.0)
            tracker.run(packets)
            subdivision[backend] = float(
                np.max(np.abs(tracker.snapshot().distances - final[backend].distances))
            )
            if not np.array_equal(
                tracker.snapshot().reach_indices, final[backend].reach_indices
            ):
                raise RuntimeError(
                    "Channel output subdivision changed the routing choices."
                )
        # Reaches 0 and 2 exchange with the same groundwater cell in opposite
        # directions. Return all eligible handoffs, with no invented contact.
        source_candidates = darcywarp_channel_handoff_candidates(
            receipts[0], [0], time_unit_seconds=1.0
        )[0]
        return_candidates = channel_exchange_candidates(packets[0], [0, 2])
        dry = ChannelParticleTracker(network)
        dry.reset([5], 0.5, 0.0)
        dry.advance(packets[0])
        record = receipts[0].package_entries["sfr"].metadata[4]
        actual = history["periods"][0]["sfr_results"][0]
        allocation_error = 0.0
        for reach, details in enumerate(receipts[0].package_entries["sfr"].metadata):
            incoming = sum(
                rate
                for edge, rate in enumerate(actual.connection_flows)
                if packages[0].network.connection_targets[edge] == reach
            )
            outgoing = sum(details["connection_rates"])
            allocation_error = max(
                allocation_error,
                abs(
                    details["upstream_rate"]
                    - details["external_inflow_rate"]
                    - incoming
                ),
                abs(details["downstream_rate"] - details["outlet_rate"] - outgoing),
            )
        summary = {
            "kind": "actual_darcywarp_transient_sfr_channel_marker_validation",
            "receipt_api_version": receipts[0].api_version,
            "channel_metadata_version": record["channel_tracking_metadata_version"],
            "accepted_transient_steps": len(receipts),
            "reaches": network.reach_count,
            "connections": len(network.edge_ids),
            "diversions": sum(
                kind.startswith("diversion:") for kind in network.edge_kinds
            ),
            "particle_count": count + 3,
            "split_marker_count": count,
            "merge_marker_final_reaches": final["numpy"].reach_indices[-3:].tolist(),
            "merge_marker_final_status": final["numpy"].status[-3:].tolist(),
            "maximum_allocation_residual_m3_per_s": allocation_error,
            "numpy_warp_distance_difference_m": float(
                np.max(np.abs(final["numpy"].distances - final["warp"].distances))
            ),
            "numpy_warp_reach_ids_equal": bool(
                np.array_equal(
                    final["numpy"].reach_indices, final["warp"].reach_indices
                )
            ),
            "output_subdivision_error_m": subdivision,
            "junction_crossings": int(np.sum(final["numpy"].crossing_counts)),
            "final_reach_counts": np.bincount(
                final["numpy"].reach_indices, minlength=network.reach_count
            ).tolist(),
            "sfr_external_inflow_first_reach": [
                float(packet.external_inflow_rate[0]) for packet in packets
            ],
            "actual_connection_rates_changed": bool(
                np.any(packets[0].edge_rate != packets[1].edge_rate)
            ),
            "numerical_channel_storage_nonzero": bool(
                any(
                    abs(details["channel_storage_rate"]) > 1e-12
                    for details in receipts[1].package_entries["sfr"].metadata
                )
            ),
            "tabular_wetted_area_m2": record["wetted_area"],
            "tabular_native_storage_volume_per_length_m2": record["storage_volume"]
            / record["length"],
            "groundwater_to_channel_candidates": [
                item.identifier for item in source_candidates
            ],
            "channel_to_groundwater_candidates": [
                [item.identifier for item in entries if item.kind == "groundwater"]
                for entries in return_candidates
            ],
            "inactive_reach_status": int(dry.snapshot().status[0]),
            "inactive_reach_is_dry": bool(
                dry.snapshot().status[0] == ChannelParticleStatus.DRY
            ),
        }
        (destination / "report.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )
        return summary
    finally:
        model.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
