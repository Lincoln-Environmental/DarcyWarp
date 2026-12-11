"""Physical mass-parcel state for forward random-walk transport."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import json
from pathlib import Path

import numpy as np

from ..particles.model import ParticleSegment, readonly
from ..transport.result import TransportBudget


class RandomWalkStatus(IntEnum):
    """Mobile, exported, or retained in a dry cell."""

    MOBILE = 0
    EXITED = 1
    RETAINED = 2


STATE_FIELDS = (
    "positions",
    "logical_positions",
    "masses",
    "extracted_mass",
    "times",
    "release_times",
    "activation_times",
    "cells",
    "status",
    "exit_faces",
    "particle_ids",
    "source_ids",
    "crossing_counts",
    "diffusion_attempts",
    "diffusion_rejections",
)
INT32_FIELDS = ("cells", "status", "exit_faces")
INT64_FIELDS = (
    "particle_ids",
    "source_ids",
    "crossing_counts",
    "diffusion_attempts",
    "diffusion_rejections",
)


@dataclass(frozen=True, slots=True)
class WalkPacket:
    """Immutable hydraulic and Metropolis diffusion coefficients."""

    hydraulics: ParticleSegment
    cell_volumes: np.ndarray
    extraction_rate: np.ndarray
    factor: np.ndarray
    inverse: np.ndarray
    logdet: np.ndarray
    rank: np.ndarray
    boundary_modes: np.ndarray
    physical_lower: np.ndarray
    physical_width: np.ndarray
    logical_map: bool = False


@dataclass(frozen=True, slots=True)
class RandomWalkSnapshot:
    """Independent physical particle state and conservative cell histograms.

    positions contains physical xyz metres, including frozen exported points.
    logical_positions retains the fixed tracing coordinates and therefore the
    fractional height of dry parcels. Layered grids use unit logical layers;
    ordinary structured grids retain their original coordinate axes.
    """

    time: float
    positions: np.ndarray
    logical_positions: np.ndarray
    masses: np.ndarray
    extracted_mass: np.ndarray
    times: np.ndarray
    release_times: np.ndarray
    activation_times: np.ndarray
    cells: np.ndarray
    status: np.ndarray
    exit_faces: np.ndarray
    particle_ids: np.ndarray
    source_ids: np.ndarray
    crossing_counts: np.ndarray
    diffusion_attempts: np.ndarray
    diffusion_rejections: np.ndarray
    water_volume: np.ndarray
    mobile_mass: np.ndarray
    retained_mass: np.ndarray
    concentration: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            *STATE_FIELDS,
            "water_volume",
            "mobile_mass",
            "retained_mass",
            "concentration",
        ):
            object.__setattr__(self, name, readonly(getattr(self, name)))


@dataclass(frozen=True, slots=True)
class RandomWalkAdvanceReport:
    """Accepted interval statistics and cumulative physical mass budget."""

    start_time: float
    end_time: float
    accepted_steps: int
    particles: int
    mobile: int
    retained: int
    exited: int
    diffusion_attempts: int
    diffusion_rejections: int
    budget: TransportBudget


@dataclass(frozen=True, slots=True)
class RandomWalkResult:
    """Selected accepted interval endpoints; particle count may grow with sources."""

    snapshots: list[RandomWalkSnapshot]
    budget: TransportBudget
    backend: str
    device: str
    seed: int
    accepted_steps: int

    @property
    def times(self) -> np.ndarray:
        """Return accepted physical snapshot times."""
        return np.asarray([snapshot.time for snapshot in self.snapshots])

    @property
    def final_snapshot(self) -> RandomWalkSnapshot:
        """Return the final accepted snapshot."""
        return self.snapshots[-1]

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Save variable-size parcel outputs and a complete mass account.

        :param directory: Destination directory, created if absent.
        """
        from dataclasses import asdict

        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        archive = destination / "random_walk.npz"
        summary = destination / "random_walk_budget.json"
        arrays = {"times": self.times}
        for index, snapshot in enumerate(self.snapshots):
            for name in (
                *STATE_FIELDS,
                "water_volume",
                "mobile_mass",
                "retained_mass",
                "concentration",
            ):
                arrays[f"snapshot_{index:05d}_{name}"] = getattr(snapshot, name)
        with archive.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        summary.write_text(
            json.dumps(
                dict(
                    kind="forward_mass_carrying_random_walk",
                    backend=self.backend,
                    device=self.device,
                    seed=self.seed,
                    accepted_steps=self.accepted_steps,
                    snapshots=len(self.snapshots),
                    particles=len(self.final_snapshot.masses),
                    budget=asdict(self.budget),
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return archive, summary
