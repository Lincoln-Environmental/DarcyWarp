"""Physical path-marker state and selected particle trajectory output."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import json
from pathlib import Path

import numpy as np


class ParticleStatus(IntEnum):
    """Accepted path-marker status; stationary wet markers remain active."""

    ACTIVE = 0
    EXITED = 1
    DRY = 2
    SINK = 3
    SOURCE = 4


STATE_FIELDS = (
    "positions",
    "cells",
    "status",
    "times",
    "release_times",
    "source_ids",
    "weights",
    "crossing_counts",
    "exit_faces",
)


def readonly(values: np.ndarray) -> np.ndarray:
    """Return an independent immutable array."""
    copied = np.asarray(values).copy()
    copied.flags.writeable = False
    return copied


@dataclass(frozen=True, slots=True)
class ParticleSegment:
    """Validated constant face rates and affine physical water inventory.

    Face order is xmin, xmax, ymin, ymax, zmin, zmax. Every face rate retains
    its physical increasing-axis sign. Geometry arrays are independent copies.
    The time bounds refer to the original hydraulic packet, even for shorter
    observation windows. Moving-geometry packets freeze their endpoint water
    for traversal and retain actual endpoints in reference_water_start/end.
    """

    cell_lower: np.ndarray
    cell_width: np.ndarray
    neighbours: np.ndarray
    active: np.ndarray
    face_rates: np.ndarray
    water_start: np.ndarray
    water_end: np.ndarray
    water_rate: np.ndarray
    start_time: float
    end_time: float
    injection: np.ndarray
    extraction: np.ndarray
    layer_following: bool = False
    geometry_start_lower: np.ndarray | None = None
    geometry_start_width: np.ndarray | None = None
    reference_water_start: np.ndarray | None = None
    reference_water_end: np.ndarray | None = None

    def water_at(self, time: float) -> np.ndarray:
        """Evaluate original affine water endpoints without rate redifferencing.

        :param time: Physical time inside the original closed packet.
        """
        if time == self.start_time:
            return self.water_start.copy()
        if time == self.end_time:
            return self.water_end.copy()
        fraction = (time - self.start_time) / (self.end_time - self.start_time)
        return (1.0 - fraction) * self.water_start + fraction * self.water_end

    def reference_water_at(self, time: float) -> np.ndarray:
        """Return actual mobile water for accepted hydraulic-history continuity.

        Moving-geometry BE packets trace with constant endpoint capacity but
        retain their independently supplied physical water endpoints here.

        :param time: Physical time inside the original closed packet.
        """
        if self.reference_water_start is None:
            return self.water_at(time)
        if time == self.start_time:
            return self.reference_water_start.copy()
        if time == self.end_time:
            return self.reference_water_end.copy()
        fraction = (time - self.start_time) / (self.end_time - self.start_time)
        return (
            1.0 - fraction
        ) * self.reference_water_start + fraction * self.reference_water_end


@dataclass(frozen=True, slots=True)
class ParticleSnapshot:
    """Independent selected particle state at one common tracker clock.

    ``times`` preserves each terminal particle's physical termination time;
    active particles have ``times == time``. Weights are statistical metadata,
    not solute-mass parcels. Exit faces use xmin/xmax/ymin/ymax/zmin/zmax as 0..5
    and -1 for markers that have not exited.
    """

    time: float
    positions: np.ndarray
    cells: np.ndarray
    status: np.ndarray
    times: np.ndarray
    release_times: np.ndarray
    source_ids: np.ndarray
    weights: np.ndarray
    crossing_counts: np.ndarray
    exit_faces: np.ndarray

    def __post_init__(self) -> None:
        for name in STATE_FIELDS:
            object.__setattr__(self, name, readonly(getattr(self, name)))

    @property
    def travel_times(self) -> np.ndarray:
        """Return nonnegative elapsed travel seconds, retaining terminal ages."""
        return readonly(np.abs(self.times - self.release_times))


@dataclass(frozen=True, slots=True)
class ParticleAdvanceReport:
    """Counts after one completely accepted interval or observation window."""

    start_time: float
    end_time: float
    active: int
    exited: int
    dry: int
    sinks: int
    sources: int
    crossings: int


@dataclass(frozen=True, slots=True)
class ParticleResult:
    """Selected physical path-marker snapshots and execution metadata."""

    times: np.ndarray
    snapshots: list[ParticleSnapshot]
    backend: str
    device: str
    direction: str
    sink_policy: str
    accepted_steps: int
    flow_reconstruction: str = "constant face rates; affine physical water storage"

    @property
    def final_snapshot(self) -> ParticleSnapshot:
        """Return the last selected accepted snapshot."""
        return self.snapshots[-1]

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Write selected trajectories and a concise JSON description.

        The NPZ contains numeric arrays only and is an output archive, not a
        portable hydraulic restart. Statistical weights do not claim mass
        conservation. ``times`` is the observation clock; ``particle_times``
        preserves individual termination times.

        :param directory: Destination directory, created when absent.
        """
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        archive = destination / "particles.npz"
        summary = destination / "particle_summary.json"
        values = {"times": np.asarray(self.times, dtype=np.float64)}
        for name in STATE_FIELDS:
            target = "particle_times" if name == "times" else name
            values[target] = np.stack(
                [getattr(snapshot, name) for snapshot in self.snapshots]
            )
        values["travel_times"] = np.stack(
            [snapshot.travel_times for snapshot in self.snapshots]
        )
        with archive.open("wb") as stream:
            np.savez_compressed(stream, **values)
        final = self.final_snapshot
        counts = {}
        for status in ParticleStatus:
            counts[status.name.lower()] = int(
                np.count_nonzero(final.status == int(status))
            )
        payload = {
            "kind": "passive_advective_path_markers",
            "backend": self.backend,
            "device": self.device,
            "direction": self.direction,
            "sink_policy": self.sink_policy,
            "accepted_steps": self.accepted_steps,
            "particle_count": int(final.cells.size),
            "snapshot_count": len(self.snapshots),
            "start_time": float(self.times[0]),
            "end_time": float(self.times[-1]),
            "status_counts": counts,
            "coordinate_units": "m",
            "time_units": "s",
            "weights": "statistical metadata; not conserved solute mass",
            "flow_reconstruction": self.flow_reconstruction,
        }
        summary.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        return archive, summary
