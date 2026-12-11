"""Transport results and explicit, integrated solute mass accounts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TransportBudget:
    """Cumulative physical solute mass balance, in the caller's mass units.

    :param initial_mass: Solute inventory at the beginning of the run.
    :param final_mass: Independently summed final solute inventory.
    :param boundary_in: Integrated incoming boundary solute mass.
    :param boundary_out: Integrated outgoing boundary solute mass.
    :param injection: Mass carried by injected water.
    :param extraction: Mass removed by extracted water.
    :param loading: Direct external solute mass loading.
    :param mass_error: Final minus initial inventory minus signed transfers.
    :param relative_mass_error: Signed error divided by inventory/gross-transfer scale.
    """

    initial_mass: float
    final_mass: float
    boundary_in: float = 0.0
    boundary_out: float = 0.0
    injection: float = 0.0
    extraction: float = 0.0
    loading: float = 0.0
    mass_error: float = 0.0
    relative_mass_error: float = 0.0


@dataclass
class TransportResult:
    """Selected concentration snapshots, breakthrough histories and mass budget.

    :param times: Times of the requested full-field snapshots.
    :param states: Independent concentration snapshots at ``times``.
    :param step_times: Times of accepted states, including the initial state.
    :param mass_history: Independently summed inventory at each accepted state.
    :param observation_history: Accepted concentrations at the observation cells.
    :param observation_indices: Flat indices of those observation cells.
    :param accepted_steps: Number of committed steps.
    :param rejected_steps: Number of discarded trial steps.
    :param budget: Integrated solute mass account.
    :param backend: Execution backend name.
    :param device: Actual execution device.
    :param method: Time integration method.
    :param advection: Spatial advection method.
    :param precision: Concentration storage dtype.
    :param linear_iterations: Total iterations in accepted linear solves.
    :param limited_faces: Total donor-limited face events in accepted steps.
    :param tolerances: Recorded acceptance settings.
    """

    times: np.ndarray
    states: list[np.ndarray]
    step_times: np.ndarray
    mass_history: np.ndarray
    observation_history: np.ndarray
    observation_indices: np.ndarray
    accepted_steps: int
    rejected_steps: int
    budget: TransportBudget
    backend: str
    device: str
    method: str
    advection: str
    precision: str
    linear_iterations: int = 0
    limited_faces: int = 0
    tolerances: dict[str, Any] = field(default_factory=dict)

    @property
    def final_concentration(self) -> np.ndarray:
        """Return the final requested concentration snapshot."""
        return self.states[-1]

    @property
    def final_state(self) -> np.ndarray:
        """Return the final concentration, matching the time-integrator API."""
        return self.final_concentration

    def write_npz(self, path: str | Path) -> Path:
        """Save selected fields and histories without pickled Python objects.

        This is a result archive, not an adaptive restart checkpoint.

        :param path: Destination NPZ filename.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                times=self.times,
                concentrations=np.stack(self.states),
                step_times=self.step_times,
                mass_history=self.mass_history,
                observation_history=self.observation_history,
                observation_indices=self.observation_indices,
                accepted_steps=np.int64(self.accepted_steps),
                rejected_steps=np.int64(self.rejected_steps),
            )
        return destination

    def write_budget_json(self, path: str | Path) -> Path:
        """Save the budget and numerical execution settings as JSON.

        :param path: Destination JSON filename.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "budget": asdict(self.budget),
            "backend": self.backend,
            "device": self.device,
            "method": self.method,
            "advection": self.advection,
            "storage_precision": self.precision,
            "mass_reduction_precision": "float64",
            "accepted_steps": self.accepted_steps,
            "rejected_steps": self.rejected_steps,
            "linear_iterations": self.linear_iterations,
            "limited_faces": self.limited_faces,
            "tolerances": self.tolerances,
        }
        destination.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return destination
