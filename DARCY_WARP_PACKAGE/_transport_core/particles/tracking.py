"""Transactional tracking through chronological accepted water intervals."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..transport.flow import FlowInterval, PreparedFlowInterval, _PreparedFlowWindow
from .cpu_backend import NumpyParticleBackend
from .flow import ParticleFlowInterval, _PreparedParticleFlowInterval
from .geometry import LayeredParticleGrid, copy_particle_grid, particle_geometry
from .model import (
    ParticleAdvanceReport,
    ParticleResult,
    ParticleSegment,
    ParticleSnapshot,
    ParticleStatus,
    readonly,
)


def _geometry(grid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return particle_geometry(grid)


def _packet(
    interval,
) -> tuple[
    FlowInterval | ParticleFlowInterval,
    float,
    float,
    StructuredGrid3D | LayeredParticleGrid | None,
]:
    if isinstance(interval, (FlowInterval, ParticleFlowInterval)):
        return interval, interval.start_time, interval.end_time, None
    if isinstance(interval, (PreparedFlowInterval, _PreparedParticleFlowInterval)):
        return interval.interval, interval.start_time, interval.end_time, interval.grid
    if isinstance(interval, _PreparedFlowWindow):
        return (
            interval._parent.interval,
            interval.start_time,
            interval.end_time,
            interval.grid,
        )
    raise TypeError(
        "Particle tracking requires FlowInterval, ParticleFlowInterval, or a prepared flow interval."
    )


class ParticleTracker:
    """Passive advective markers on a physical orthogonal structured grid.

    Paths solve the packet's reconstructed constant face discharges and affine
    physical water volume exactly within each cell. They do not reconstruct an
    unknown native substep velocity history or model random-walk dispersion.
    Explicit moving-geometry packets instead use constant endpoint geometry
    and capacity, with reversible local-coordinate jumps at packet boundaries.
    Dry markers terminate. A marker reaching an outside face exactly at the
    requested endpoint remains active until subsequent motion establishes exit
    or inward reversal. ``stop`` terminates at distributed extraction forward
    and injection backward; ``pass`` ignores such capture. Neither policy
    estimates captured mass fractions. Evaporation alone is not a solute sink.

    :param grid: Physical Cartesian or layer-following geometry, copied on construction.
    :param backend: NumPy reference or Warp implementation.
    :param device: Warp device; NumPy supports cpu only.
    :param direction: Forward or backward physical-time tracking.
    :param sink_policy: Stop or pass distributed extraction/source cells.
    :param max_crossings: Face-crossing limit per particle per advance call.
    :param use_cuda_graphs: Enable reusable CUDA graph execution where supported.
    :param water_balance_atol: Absolute hydraulic balance tolerance, m3/s.
    :param water_balance_rtol: Relative hydraulic balance tolerance.
    """

    def __init__(
        self,
        grid: StructuredGrid3D | LayeredParticleGrid,
        *,
        backend: str = "numpy",
        device: str = "cpu",
        direction: str = "forward",
        sink_policy: str = "stop",
        max_crossings: int = 10000,
        use_cuda_graphs: bool = True,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
    ) -> None:
        if not isinstance(grid, (StructuredGrid3D, LayeredParticleGrid)):
            raise TypeError(
                "ParticleTracker requires StructuredGrid3D or LayeredParticleGrid geometry."
            )
        if backend not in ("numpy", "warp"):
            raise ValueError("Particle backend must be numpy or warp.")
        if direction not in ("forward", "backward"):
            raise ValueError("Particle direction must be forward or backward.")
        if sink_policy not in ("stop", "pass"):
            raise ValueError("sink_policy must be stop or pass.")
        if (
            isinstance(max_crossings, (bool, np.bool_))
            or int(max_crossings) != max_crossings
        ):
            raise ValueError("max_crossings must be a positive integer.")
        if max_crossings <= 0 or max_crossings > np.iinfo(np.int32).max:
            raise ValueError(
                "max_crossings must be a positive integer within the int32 range."
            )
        for value in (water_balance_atol, water_balance_rtol):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError("Hydraulic tolerances must be finite and nonnegative.")
        self.grid = copy_particle_grid(grid)
        self.backend = backend
        self.direction = direction
        self.sink_policy = sink_policy
        self.max_crossings = int(max_crossings)
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.water_balance_atol = float(water_balance_atol)
        self.water_balance_rtol = float(water_balance_rtol)
        self._sign = 1 if direction == "forward" else -1
        self._lower, self._width, self._neighbours = _geometry(self.grid)
        if backend == "numpy":
            if str(device) != "cpu":
                raise ValueError(
                    "The NumPy particle backend supports device='cpu' only."
                )
            self._backend = NumpyParticleBackend(self.grid)
        else:
            from .warp_backend import WarpParticleBackend

            self._backend = WarpParticleBackend(
                self.grid, device=device, use_cuda_graphs=self.use_cuda_graphs
            )
        self.device = str(self._backend.device)
        self.time: float | None = None
        self.accepted_steps = 0
        self.last_report: ParticleAdvanceReport | None = None
        self._water_reference: np.ndarray | None = None
        self._geometry_reference: tuple[np.ndarray, np.ndarray] | None = None
        self._identity = object()
        self._cached_packet: FlowInterval | ParticleFlowInterval | None = None
        self._cached_segment: ParticleSegment | None = None

    def reset(
        self,
        positions: Any,
        start_time: float,
        source_ids: Any | None = None,
        weights: Any | None = None,
        *,
        cell_indices: Any | None = None,
    ) -> None:
        """Release a batch at physical positions with one common release time.

        Markers placed exactly on an internal face initially belong to its
        higher-coordinate cell; the first nonzero flow resolves ownership
        without a coordinate displacement.
        Explicit cell_indices preserve ownership at a selected endpoint or
        disambiguate overlapping layered cells. For moving geometry, release
        coordinates at a packet start refer to its start bounds; releases
        strictly inside a packet use its accepted endpoint bounds.

        :param positions: Finite physical xyz positions, shape (n,3).
        :param start_time: Physical release time in seconds.
        :param source_ids: Optional integer provenance labels, shape (n,).
        :param weights: Optional positive statistical weights, shape (n,).
        :param cell_indices: Optional explicit flat active cell IDs, retaining exact face ownership.
        """
        points = np.asarray(positions, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or np.any(~np.isfinite(points)):
            raise ValueError("Particle positions must be a finite (n,3) xyz array.")
        clock = float(start_time)
        if not np.isfinite(clock):
            raise ValueError("Particle release time must be finite.")
        count = points.shape[0]
        cells = self._release_cells(points, cell_indices)
        if np.any(~self.grid.active.reshape(-1)[cells]):
            raise ValueError("Particle release positions must belong to active cells.")
        if source_ids is None:
            sources = np.zeros(count, dtype=np.int64)
        else:
            sources = np.asarray(source_ids)
            if sources.shape != (count,) or not np.issubdtype(
                sources.dtype, np.integer
            ):
                raise ValueError("source_ids must be an integer array of shape (n,).")
            if np.any(sources > np.iinfo(np.int64).max):
                raise ValueError("source_ids exceed int64 capacity.")
            sources = sources.astype(np.int64)
        statistical_weights = (
            np.ones(count, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        if (
            statistical_weights.shape != (count,)
            or np.any(~np.isfinite(statistical_weights))
            or np.any(statistical_weights <= 0.0)
        ):
            raise ValueError(
                "Particle weights must be finite positive values of shape (n,)."
            )
        state = {
            "positions": points,
            "cells": cells,
            "status": np.full(count, int(ParticleStatus.ACTIVE), dtype=np.int32),
            "times": np.full(count, clock, dtype=np.float64),
            "release_times": np.full(count, clock, dtype=np.float64),
            "source_ids": sources,
            "weights": statistical_weights,
            "crossing_counts": np.zeros(count, dtype=np.int64),
            "exit_faces": np.full(count, -1, dtype=np.int32),
        }
        previous = self.checkpoint() if self.time is not None else None
        try:
            self._backend.reset(state)
        except BaseException:
            if previous is not None:
                self.restore(previous)
            raise
        self.time = clock
        self.accepted_steps = 0
        self.last_report = None
        self._water_reference = None
        self._geometry_reference = None

    def _release_cells(self, points, cell_indices):
        if cell_indices is not None:
            cells = np.asarray(cell_indices)
            if (
                cells.shape != (len(points),)
                or not np.issubdtype(cells.dtype, np.integer)
                or np.any(cells < 0)
                or np.any(cells >= self.grid.size)
            ):
                raise ValueError(
                    "cell_indices must contain one valid integer cell ID per particle."
                )
            cells = cells.astype(np.int32)
            if np.any(points < self._lower[cells]) or np.any(
                points > self._lower[cells] + self._width[cells]
            ):
                raise ValueError(
                    "Explicit particle cell ownership does not contain its physical position."
                )
            return cells
        coordinates = []
        for axis, faces in enumerate((self.grid.x_faces, self.grid.y_faces)):
            if np.any(points[:, axis] < faces[0]) or np.any(
                points[:, axis] > faces[-1]
            ):
                raise ValueError(
                    "Particle release positions must lie inside the closed grid."
                )
            coordinate = np.searchsorted(faces, points[:, axis], side="right") - 1
            coordinate[coordinate == faces.size - 1] = faces.size - 2
            coordinates.append(coordinate)
        if isinstance(self.grid, LayeredParticleGrid):
            layers = np.empty(len(points), dtype=np.int32)
            for index, point in enumerate(points):
                row, column = coordinates[1][index], coordinates[0][index]
                matching = np.flatnonzero(
                    (self.grid.cell_bottom[:, row, column] <= point[2])
                    & (self.grid.cell_top[:, row, column] >= point[2])
                    & self.grid.active[:, row, column]
                )
                if matching.size == 0:
                    raise ValueError(
                        "Particle release elevation lies outside its layered column."
                    )
                interior = (self.grid.cell_bottom[matching, row, column] < point[2]) & (
                    self.grid.cell_top[matching, row, column] > point[2]
                )
                if matching.size > 1 and np.any(interior):
                    raise ValueError(
                        "Overlapping layered release geometry requires explicit cell_indices."
                    )
                layers[index] = matching[-1]
        else:
            faces = self.grid.z_faces
            if np.any(points[:, 2] < faces[0]) or np.any(points[:, 2] > faces[-1]):
                raise ValueError(
                    "Particle release positions must lie inside the closed grid."
                )
            layers = np.searchsorted(faces, points[:, 2], side="right") - 1
            layers[layers == faces.size - 1] = faces.size - 2
        return (
            (layers * self.grid.ny + coordinates[1]) * self.grid.nx + coordinates[0]
        ).astype(np.int32)

    def _segment(self, interval) -> tuple[ParticleSegment, float, float]:
        packet, start, end, source_grid = _packet(interval)
        if source_grid is not None:
            if source_grid.shape != self.grid.shape or type(source_grid) is not type(
                self.grid
            ):
                raise ValueError("Prepared hydraulic and particle grid shapes differ.")
            names = ("x_faces", "y_faces", "active")
            names += (
                ("cell_bottom", "cell_top", "pass_through")
                if isinstance(self.grid, LayeredParticleGrid)
                else ("z_faces",)
            )
            for name in names:
                if not np.array_equal(
                    getattr(source_grid, name), getattr(self.grid, name)
                ):
                    raise ValueError(
                        "Prepared hydraulic and particle physical geometry differ."
                    )
        if packet is self._cached_packet:
            return self._cached_segment, start, end
        # Path markers require hydraulics only; no solute concentration,
        # dispersion or mass-source field participates in their trajectory.
        if isinstance(packet, ParticleFlowInterval):
            # The independent hydraulic storage ledger validates flow only.
            # Segment mobile-water endpoints and their actual slope still set
            # q/theta velocities; storage is never a synthetic source/sink.
            sanitised = packet
        else:
            if isinstance(self.grid, LayeredParticleGrid):
                raise TypeError(
                    "LayeredParticleGrid requires a ParticleFlowInterval path packet."
                )
            sanitised = replace(
                packet,
                dispersion=0.0,
                inflow_concentrations={
                    "xmin": 0.0,
                    "xmax": 0.0,
                    "ymin": 0.0,
                    "ymax": 0.0,
                    "zmin": 0.0,
                    "zmax": 0.0,
                },
                dispersion_boundaries=None,
                injection_concentration=0.0,
                mass_loading=0.0,
            )
        prepared = sanitised.prepare(
            self.grid,
            water_balance_atol=self.water_balance_atol,
            water_balance_rtol=self.water_balance_rtol,
        )
        options = {}
        lower, width, neighbours = self._lower, self._width, self._neighbours
        water_start, water_end, water_rate = (
            prepared.water_start,
            prepared.water_end,
            prepared.water_rate,
        )
        if isinstance(prepared, _PreparedParticleFlowInterval):
            lower, width, neighbours = (
                prepared.cell_lower,
                prepared.cell_width,
                prepared.neighbours,
            )
            rates = prepared.face_rates
            options["layer_following"] = prepared.layer_following
            if prepared.geometry_start_lower is not None:
                options.update(
                    geometry_start_lower=prepared.geometry_start_lower,
                    geometry_start_width=prepared.geometry_start_width,
                    reference_water_start=prepared.water_start,
                    reference_water_end=prepared.water_end,
                )
                water_start = prepared.water_end
                water_rate = np.zeros(self.grid.size, dtype=np.float64)
        else:
            qx = prepared.qx_volume / prepared.duration
            qy = prepared.qy_volume / prepared.duration
            qz = prepared.qz_volume / prepared.duration
            rates = np.stack(
                (
                    qx[..., :-1],
                    qx[..., 1:],
                    qy[:, :-1, :],
                    qy[:, 1:, :],
                    qz[:-1, ...],
                    qz[1:, ...],
                ),
                axis=-1,
            ).reshape(-1, 6)
        segment = ParticleSegment(
            cell_lower=lower,
            cell_width=width,
            neighbours=neighbours,
            active=readonly(self.grid.active.reshape(-1)),
            face_rates=readonly(rates),
            water_start=readonly(water_start),
            water_end=readonly(water_end),
            water_rate=readonly(water_rate),
            start_time=prepared.start_time,
            end_time=prepared.end_time,
            injection=readonly(prepared.injection_volume > 0.0),
            extraction=readonly(prepared.extraction_volume > 0.0),
            **options,
        )
        self._cached_packet = packet
        self._cached_segment = segment
        return segment, start, end

    def snapshot(self) -> ParticleSnapshot:
        """Return a complete independent, read-only accepted particle snapshot."""
        if self.time is None:
            raise RuntimeError(
                "Release particles with reset() before requesting state."
            )
        return ParticleSnapshot(time=self.time, **self._backend.snapshot())

    def checkpoint(self) -> dict[str, Any]:
        """Copy all accepted state for restoration on this same tracker instance."""
        if self.time is None:
            raise RuntimeError("Release particles before taking a checkpoint.")
        return {
            "owner": self._identity,
            "state": self._backend.checkpoint(),
            "time": self.time,
            "water_reference": (
                None if self._water_reference is None else self._water_reference.copy()
            ),
            "geometry_reference": (
                None
                if self._geometry_reference is None
                else tuple(values.copy() for values in self._geometry_reference)
            ),
            "accepted_steps": self.accepted_steps,
            "last_report": self.last_report,
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore all accepted arrays, clock, continuity and report counters.

        :param checkpoint: A checkpoint produced by this tracker instance.
        """
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("owner") is not self._identity
        ):
            raise ValueError(
                "A particle checkpoint belongs to its originating tracker."
            )
        self._backend.restore(checkpoint["state"])
        self.time = checkpoint["time"]
        water = checkpoint["water_reference"]
        self._water_reference = None if water is None else water.copy()
        geometry = checkpoint["geometry_reference"]
        self._geometry_reference = (
            None if geometry is None else tuple(values.copy() for values in geometry)
        )
        self.accepted_steps = checkpoint["accepted_steps"]
        self.last_report = checkpoint["last_report"]

    def advance(
        self, interval, stop_time: float | None = None
    ) -> ParticleAdvanceReport:
        """Advance atomically through all or part of one accepted water packet.

        Successive packets must supply exactly continuous physical endpoint
        water volumes. Prepared observation windows reuse original affine
        rates. Terminal particles keep their own termination times.

        :param interval: Raw/prepared FlowInterval or ParticleFlowInterval in physical time.
        :param stop_time: Optional target inside the packet in the tracking direction.
        """
        if self.time is None:
            raise RuntimeError("Release particles with reset() before advancing.")
        segment, packet_start, packet_end = self._segment(interval)
        target = packet_end if self._sign == 1 else packet_start
        if stop_time is not None:
            target = float(stop_time)
        if (
            not np.isfinite(target)
            or self.time < packet_start
            or self.time > packet_end
            or target < packet_start
            or target > packet_end
            or self._sign * (target - self.time) <= 0.0
        ):
            raise ValueError(
                "Particle advance must move inside the packet in the chosen direction."
            )
        water = segment.reference_water_at(self.time)
        if self._water_reference is not None and not np.array_equal(
            water, self._water_reference
        ):
            raise ValueError(
                "Physical water storage is discontinuous between particle intervals."
            )
        moving = segment.geometry_start_lower is not None
        remap_before = moving and self._sign == 1 and self.time == segment.start_time
        remap_after = moving and self._sign == -1 and target == segment.start_time
        expected_geometry = (
            (segment.geometry_start_lower, segment.geometry_start_width)
            if remap_before
            else (segment.cell_lower, segment.cell_width)
        )
        if self._geometry_reference is not None:
            for actual, expected in zip(self._geometry_reference, expected_geometry):
                if not np.array_equal(actual, expected):
                    raise ValueError(
                        "Physical particle geometry is discontinuous between intervals."
                    )
        checkpoint = self.checkpoint()
        old_crossings = int(self._backend.statistics()[5])
        try:
            if remap_before:
                self._backend.remap_geometry(
                    segment.geometry_start_lower,
                    segment.geometry_start_width,
                    segment.cell_lower,
                    segment.cell_width,
                    self.time,
                    dry_cells=(segment.reference_water_start == 0)
                    | (segment.reference_water_end == 0),
                )
            self._backend.advance(
                segment,
                self.time,
                target,
                self._sign,
                self.sink_policy,
                self.max_crossings,
            )
            if remap_after:
                self._backend.remap_geometry(
                    segment.cell_lower,
                    segment.cell_width,
                    segment.geometry_start_lower,
                    segment.geometry_start_width,
                    target,
                    dry_cells=segment.reference_water_start == 0,
                )
            counts = self._backend.statistics()
            report = ParticleAdvanceReport(
                start_time=self.time,
                end_time=target,
                active=int(counts[ParticleStatus.ACTIVE]),
                exited=int(counts[ParticleStatus.EXITED]),
                dry=int(counts[ParticleStatus.DRY]),
                sinks=int(counts[ParticleStatus.SINK]),
                sources=int(counts[ParticleStatus.SOURCE]),
                crossings=int(counts[5]) - old_crossings,
            )
            self.time = target
            self._water_reference = segment.reference_water_at(target)
            accepted_geometry = (
                (segment.geometry_start_lower, segment.geometry_start_width)
                if remap_after
                else (segment.cell_lower, segment.cell_width)
            )
            self._geometry_reference = tuple(
                values.copy() for values in accepted_geometry
            )
            self.accepted_steps += 1
            self.last_report = report
            return report
        except BaseException:
            self.restore(checkpoint)
            raise

    def run(self, intervals, *, output_times: Any = ()) -> ParticleResult:
        """Track an ascending chronological history, reversing traversal when requested.

        Includes the initial snapshot, requested physical times, and final
        snapshot. Returned snapshots follow tracking order. A failure preserves
        complete earlier accepted windows and rolls back the failing window.

        :param intervals: Contiguous flow history in ascending physical-time order.
        :param output_times: Additional physical snapshot times, in any order.
        """
        if self.time is None:
            raise RuntimeError(
                "Release particles with reset() before running a history."
            )
        history = list(intervals)
        if not history:
            raise ValueError("A particle run requires at least one hydraulic interval.")
        bounds = [_packet(interval)[1:3] for interval in history]
        for index in range(1, len(bounds)):
            if bounds[index - 1][1] != bounds[index][0]:
                raise ValueError(
                    "Particle histories must be contiguous and chronological."
                )
        if self.time < bounds[0][0] or self.time > bounds[-1][1]:
            raise ValueError(
                "Particle release time lies outside the supplied flow history."
            )
        final_time = bounds[-1][1] if self._sign == 1 else bounds[0][0]
        requested = np.asarray(output_times, dtype=np.float64)
        if requested.ndim != 1 or np.any(~np.isfinite(requested)):
            raise ValueError(
                "Particle output_times must be a finite one-dimensional array."
            )
        if np.any(self._sign * (requested - self.time) < 0.0) or np.any(
            self._sign * (final_time - requested) < 0.0
        ):
            raise ValueError(
                "Particle output times must lie within the requested tracking run."
            )
        targets = sorted(
            set(requested.tolist() + [self.time, final_time]), reverse=self._sign < 0
        )
        snapshots = [self.snapshot()]
        target_index = 1
        ordered = history if self._sign == 1 else history[::-1]
        for interval in ordered:
            _, start, end, _ = _packet(interval)
            endpoint = end if self._sign == 1 else start
            if self._sign * (endpoint - self.time) <= 0.0:
                continue
            while (
                target_index < len(targets)
                and self._sign * (endpoint - targets[target_index]) >= 0
            ):
                self.advance(interval, stop_time=targets[target_index])
                snapshots.append(self.snapshot())
                target_index += 1
            if self._sign * (endpoint - self.time) > 0.0:
                self.advance(interval)
        reconstruction = "constant face rates; affine physical water storage"
        if any(
            isinstance(_packet(interval)[0], ParticleFlowInterval)
            and _packet(interval)[0].geometry_start is not None
            for interval in history
        ):
            reconstruction = (
                "packet-defined affine water or constant endpoint-BE saturated geometry/capacity; "
                "reversible fractional-coordinate geometry jumps"
            )
        elif isinstance(self.grid, LayeredParticleGrid):
            reconstruction += "; layer-following cell coordinates"
        return ParticleResult(
            times=readonly(
                np.array([snapshot.time for snapshot in snapshots], dtype=np.float64)
            ),
            snapshots=snapshots,
            backend=self.backend,
            device=self.device,
            direction=self.direction,
            sink_policy=self.sink_policy,
            accepted_steps=self.accepted_steps,
            flow_reconstruction=reconstruction,
        )
