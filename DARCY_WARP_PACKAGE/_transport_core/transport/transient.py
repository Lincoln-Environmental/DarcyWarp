"""Accepted-water-interval transport with conservative wet/dry inventory."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..backend.precision import PrecisionPolicy
from ..mesh.structured3d import StructuredGrid3D
from .cpu_transient import NumpyTransientTransportBackend
from .flow import FlowInterval
from .model import TransportProblem
from .result import TransportBudget, TransportResult
from .solver import _CompensatedSum, _make_budget


@dataclass
class TransientAdvanceReport:
    """Small accepted-step records from one atomic hydrology interval.

    :param step_times: Accepted times, including the interval's starting state.
    :param mass_history: Total wet-plus-retained mass at those times.
    :param observation_history: Requested concentrations at accepted times.
    :param accepted_steps: Accepted substeps within this interval.
    :param rejected_steps: Discarded trial substeps within this interval.
    :param dry_event_steps: Implicit upwind steps resolving wet/dry transitions.
    :param budget: Cumulative mass account since the session was reset.
    """

    step_times: np.ndarray
    mass_history: np.ndarray
    observation_history: np.ndarray
    accepted_steps: int
    rejected_steps: int
    dry_event_steps: int
    budget: TransportBudget


@dataclass
class TransientTransportResult(TransportResult):
    """Transport snapshots including the authoritative water and solute masses.

    :param water_volumes: Physical aqueous cell volumes at snapshot times.
    :param solute_masses: Authoritative total cell inventories at snapshot times.
    :param retained_masses: Portion retained in exactly dry active cells.
    :param dry_event_steps: Number of implicit wet/dry transition steps.
    """

    water_volumes: list[np.ndarray] | None = None
    solute_masses: list[np.ndarray] | None = None
    retained_masses: list[np.ndarray] | None = None
    dry_event_steps: int = 0

    def write_npz(self, path: str | Path) -> Path:
        """Write physical inventories alongside concentrations and histories.

        :param path: Output filename. This is a result, not a restart checkpoint.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as stream:
            np.savez_compressed(
                stream,
                times=self.times,
                concentrations=np.stack(self.states),
                water_volumes=np.stack(self.water_volumes),
                solute_masses=np.stack(self.solute_masses),
                retained_masses=np.stack(self.retained_masses),
                step_times=self.step_times,
                mass_history=self.mass_history,
                observation_history=self.observation_history,
                observation_indices=self.observation_indices,
                accepted_steps=np.int64(self.accepted_steps),
                rejected_steps=np.int64(self.rejected_steps),
                dry_event_steps=np.int64(self.dry_event_steps),
            )
        return destination

    def write_budget_json(self, path: str | Path) -> Path:
        """Write the total mass account, wet/dry convention and execution settings.

        :param path: Output JSON filename.
        """
        destination = super().write_budget_json(path)
        payload = json.loads(destination.read_text(encoding="utf-8"))
        payload.update(
            dry_event_steps=self.dry_event_steps,
            dry_event_method="backward_euler/upwind",
            water_volume_initial=float(np.sum(self.water_volumes[0])),
            water_volume_final=float(np.sum(self.water_volumes[-1])),
            retained_mass_final=float(np.sum(self.retained_masses[-1])),
            inventory_convention="FP64 total cell mass; dry residue fully redissolves on rewetting",
        )
        destination.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return destination


class TransientTransportSolver:
    """Advance solute through chronological, accepted hydraulic intervals.

    Each ``advance`` is an atomic transaction over its entire supplied interval.
    A failure restores accepted solute, water, time and cumulative ledgers. The
    offline ``run`` convenience API retains only requested full-field outputs.

    :param grid: Fixed orthogonal 3D geometry and geometric active mask.
    :param precision_policy: FP32/FP64 concentration with FP64 inventory/reductions.
    :param backend: ``numpy`` or ``warp``.
    :param device: Warp device name; NumPy requires ``cpu``.
    :param method: ``ssprk2`` or ``backward_euler`` for ordinary wet steps.
    :param advection: ``muscl`` or ``upwind``; backward Euler requires upwind.
    :param cfl: Explicit start/end-stage stability fraction in (0, 1].
    :param maximum_time_step: Upper bound on each transport substep.
    :param minimum_time_step: Minimum failed-trial retry, never an acceptance override.
    :param mass_absolute_tolerance: Absolute step/cumulative mass acceptance bound.
    :param mass_relative_tolerance: Relative inventory/gross-transfer bound. The
        default includes linear tolerance because dry events can be implicit.
    :param linear_relative_tolerance: Relative initial true-residual tolerance.
    :param linear_absolute_tolerance: Absolute integrated linear-residual tolerance.
    :param linear_maximum_iterations: Maximum implicit Krylov iterations.
    :param linear_restart: Restart length of the implicit Krylov method.
    :param use_cuda_graphs: Enable eligible explicit CUDA graph replay.
    :param water_balance_atol: Absolute hydraulic balance tolerance in volume/time.
    :param water_balance_rtol: Relative hydraulic balance tolerance.
    """

    def __init__(
        self,
        grid: StructuredGrid3D,
        *,
        precision_policy: PrecisionPolicy | None = None,
        backend: str = "numpy",
        device: str = "cpu",
        method: str = "ssprk2",
        advection: str = "muscl",
        cfl: float = 0.8,
        maximum_time_step: float = np.inf,
        minimum_time_step: float = 1.0e-12,
        mass_absolute_tolerance: float = 1.0e-12,
        mass_relative_tolerance: float | None = None,
        linear_relative_tolerance: float = 1.0e-10,
        linear_absolute_tolerance: float = 1.0e-12,
        linear_maximum_iterations: int = 300,
        linear_restart: int = 30,
        use_cuda_graphs: bool = True,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
    ) -> None:
        if not isinstance(grid, StructuredGrid3D):
            raise TypeError("grid must be a StructuredGrid3D.")
        self.grid = grid
        self.precision_policy = precision_policy or PrecisionPolicy()
        if self.precision_policy.reduction_dtype != np.dtype(np.float64):
            raise ValueError("Transient transport requires FP64 inventory reductions.")
        if backend not in ("numpy", "warp") or (backend == "numpy" and device != "cpu"):
            raise ValueError("Choose numpy/cpu or warp with an available Warp device.")
        if method not in ("ssprk2", "backward_euler") or advection not in (
            "muscl",
            "upwind",
        ):
            raise ValueError("Unsupported transport integration or advection method.")
        if method == "backward_euler" and advection != "upwind":
            raise ValueError("backward_euler requires advection='upwind'.")
        if not np.isfinite(cfl) or not 0.0 < cfl <= 1.0:
            raise ValueError("cfl must lie in (0, 1].")
        if np.isnan(maximum_time_step) or maximum_time_step <= 0.0:
            raise ValueError("maximum_time_step must be positive.")
        if not np.isfinite(minimum_time_step) or minimum_time_step <= 0.0:
            raise ValueError("minimum_time_step must be finite and positive.")
        if maximum_time_step < minimum_time_step:
            raise ValueError("maximum_time_step must not be below minimum_time_step.")
        if linear_maximum_iterations < 1 or linear_restart < 2:
            raise ValueError("Require positive linear iterations and restart >= 2.")
        for name, value in (
            ("mass_absolute_tolerance", mass_absolute_tolerance),
            ("linear_relative_tolerance", linear_relative_tolerance),
            ("linear_absolute_tolerance", linear_absolute_tolerance),
            ("water_balance_atol", water_balance_atol),
            ("water_balance_rtol", water_balance_rtol),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if mass_relative_tolerance is None:
            mass_relative_tolerance = max(
                128.0 * np.finfo(self.precision_policy.storage_dtype).eps,
                10.0 * linear_relative_tolerance,
            )
        if not np.isfinite(mass_relative_tolerance) or mass_relative_tolerance < 0.0:
            raise ValueError("mass_relative_tolerance must be finite and nonnegative.")
        self.backend_name = backend
        self.device = device
        self.method = method
        self.advection = advection
        self.cfl = float(cfl)
        self.maximum_time_step = float(maximum_time_step)
        self.minimum_time_step = float(minimum_time_step)
        self.mass_absolute_tolerance = float(mass_absolute_tolerance)
        self.mass_relative_tolerance = float(mass_relative_tolerance)
        self.linear_options = dict(
            relative_tolerance=float(linear_relative_tolerance),
            absolute_tolerance=float(linear_absolute_tolerance),
            maximum_iterations=int(linear_maximum_iterations),
            restart=int(linear_restart),
        )
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.water_balance_atol = float(water_balance_atol)
        self.water_balance_rtol = float(water_balance_rtol)
        self.backend = None
        self.current_time = 0.0
        self.last_budget = None
        self._water = np.zeros(grid.size)
        self._initial_mass = 0.0
        self._concentration_scale = 0.0
        self._ledger = {}
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.dry_event_steps = 0
        self.linear_iterations = 0
        self.limited_faces = 0

    @property
    def water_volume(self) -> np.ndarray:
        """Return a copy of the prescribed, accepted physical water volume."""
        return self._water.reshape(self.grid.shape).copy()

    def reset(
        self,
        initial_concentration: Any,
        *,
        water_volume: Any,
        start_time: float = 0.0,
        retained_mass: Any = 0.0,
    ) -> None:
        """Start a new live transport session.

        :param initial_concentration: Nonnegative scalar or cell concentration.
        :param water_volume: Initial physical cell water volume, including dry zeros.
        :param start_time: Finite initial clock time.
        :param retained_mass: Explicit nonnegative mass in initially dry cells.
        """
        if not np.isfinite(start_time):
            raise ValueError("start_time must be finite.")
        problem = TransportProblem(
            self.grid,
            water_volume,
            0.0,
            0.0,
            0.0,
            allow_dry=True,
            precision_policy=self.precision_policy,
        )
        if self.backend_name == "numpy":
            backend = NumpyTransientTransportBackend(problem)
        else:
            from .warp_transient import WarpTransientTransportBackend

            backend = WarpTransientTransportBackend(
                problem, device=self.device, use_cuda_graphs=self.use_cuda_graphs
            )
        backend.reset(initial_concentration, retained_mass=retained_mass)
        initial = (
            np.broadcast_to(
                np.asarray(
                    initial_concentration, dtype=self.precision_policy.storage_dtype
                ),
                self.grid.shape,
            )
            .copy()
            .reshape(-1)
        )
        initial[~problem.active] = 0.0
        retained = np.broadcast_to(np.asarray(retained_mass), self.grid.shape).reshape(
            -1
        )
        mass = problem.water_volume * initial.astype(np.float64) + retained
        initial_mass = float(np.sum(mass, dtype=np.float64))
        if not np.isfinite(initial_mass):
            raise ValueError("Initial total solute inventory is not finite.")
        self.backend = backend
        self._water = problem.water_volume.copy()
        self.current_time = float(start_time)
        self._initial_mass = initial_mass
        self._concentration_scale = max(float(np.max(initial)), np.finfo(float).tiny)
        self._ledger = {
            key: _CompensatedSum()
            for key in (
                "boundary_in",
                "boundary_out",
                "injection",
                "extraction",
                "loading",
            )
        }
        self.last_budget = _make_budget(
            initial_mass, initial_mass, {key: 0.0 for key in self._ledger}
        )
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.dry_event_steps = 0
        self.linear_iterations = 0
        self.limited_faces = 0

    def _require_state(self) -> None:
        if self.backend is None:
            raise RuntimeError("reset or run must initialise the transport session.")

    def snapshot(self) -> dict[str, np.ndarray]:
        """Explicitly download/copy the accepted physical state."""
        self._require_state()
        return self.backend.snapshot()

    def checkpoint(self) -> dict[str, Any]:
        """Capture a same-session coupled rollback point, without host field transfer."""
        self._require_state()
        return {
            "owner": id(self),
            "backend_owner": id(self.backend),
            "backend": self.backend.checkpoint(),
            "water": self._water.copy(),
            "time": self.current_time,
            "budget": self.last_budget,
            "scale": self._concentration_scale,
            "ledger": {
                key: (value.total, value.compensation)
                for key, value in self._ledger.items()
            },
            "counts": (
                self.accepted_steps,
                self.rejected_steps,
                self.dry_event_steps,
                self.linear_iterations,
                self.limited_faces,
            ),
        }

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Restore a checkpoint from this live session.

        :param checkpoint: In-memory checkpoint from this solver since its last reset.
        """
        self._require_state()
        if checkpoint["owner"] != id(self) or checkpoint["backend_owner"] != id(
            self.backend
        ):
            raise ValueError("Checkpoint belongs to a different transport session.")
        self.backend.restore(checkpoint["backend"])
        self._water = checkpoint["water"].copy()
        self.current_time = checkpoint["time"]
        self.last_budget = checkpoint["budget"]
        self._concentration_scale = checkpoint["scale"]
        for key, (total, compensation) in checkpoint["ledger"].items():
            self._ledger[key].total = total
            self._ledger[key].compensation = compensation
        (
            self.accepted_steps,
            self.rejected_steps,
            self.dry_event_steps,
            self.linear_iterations,
            self.limited_faces,
        ) = checkpoint["counts"]

    def _observations(self, cells: Any | None) -> np.ndarray:
        if cells is None or np.asarray(cells).size == 0:
            return np.empty(0, dtype=np.int64)
        array = np.asarray(cells)
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("Observation cells must be integer indices.")
        if array.ndim == 2 and array.shape[1] == 3:
            indices = np.ravel_multi_index(tuple(array.T), self.grid.shape)
        elif array.ndim == 1:
            indices = array.astype(np.int64)
        else:
            raise ValueError("Use flat observation indices or (z,y,x) triplets.")
        if np.any(indices < 0) or np.any(indices >= self.grid.size):
            raise ValueError("Observation index outside the grid.")
        if np.any(~self.grid.active.reshape(-1)[indices]):
            raise ValueError("Observation cells must be geometrically active.")
        return indices

    def _prepare_interval(self, interval: FlowInterval) -> Any:
        if not isinstance(interval, FlowInterval):
            raise TypeError("Transient forcing must be supplied as a FlowInterval.")
        return interval.prepare(
            self.grid,
            precision_policy=self.precision_policy,
            water_balance_atol=self.water_balance_atol,
            water_balance_rtol=self.water_balance_rtol,
        )

    def _trial_reason(self, metrics: dict[str, Any], end_water: np.ndarray) -> str:
        keys = (
            "mass_before",
            "mass_after",
            "minimum",
            "maximum",
            "minimum_mass",
            "dry_mass_after",
            "water_before",
            "water_after",
            *self._ledger,
        )
        if not metrics["finite"] or any(not np.isfinite(metrics[key]) for key in keys):
            return "non-finite concentration, inventory or mass account"
        if not metrics["linear_converged"]:
            return f"linear solve did not converge (residual {metrics['linear_residual']:.6g})"
        epsilon = np.finfo(self.precision_policy.storage_dtype).eps
        scale_c = max(self._concentration_scale, abs(float(metrics["maximum"])))
        if metrics["minimum"] < -64.0 * epsilon * scale_c:
            return f"negative concentration {metrics['minimum']:.6g}"
        scale_m = max(scale_c * float(np.max(end_water)), np.finfo(float).tiny)
        if metrics["minimum_mass"] < -64.0 * epsilon * scale_m:
            return f"negative solute inventory {metrics['minimum_mass']:.6g}"
        transfers = {
            key: math.fsum((accumulator.total, float(metrics[key])))
            for key, accumulator in self._ledger.items()
        }
        cumulative = _make_budget(
            self._initial_mass, float(metrics["mass_after"]), transfers
        )
        step = _make_budget(
            float(metrics["mass_before"]),
            float(metrics["mass_after"]),
            {key: float(metrics[key]) for key in self._ledger},
        )
        for label, budget, volumes in (
            ("step", step, {key: float(metrics[key]) for key in self._ledger}),
            ("cumulative", cumulative, transfers),
        ):
            scale = max(
                abs(budget.initial_mass),
                abs(budget.final_mass),
                math.fsum(abs(value) for value in volumes.values()),
            )
            tolerance = (
                self.mass_absolute_tolerance + self.mass_relative_tolerance * scale
            )
            if abs(budget.mass_error) > tolerance:
                return f"{label} mass defect {budget.mass_error:.6g} exceeds {tolerance:.6g}"
        return ""

    def advance(
        self, interval: FlowInterval, *, observation_cells: Any | None = None
    ) -> TransientAdvanceReport:
        """Atomically advance one accepted hydrology interval, with optional substeps.

        :param interval: Chronological water-volume and transfer packet.
        :param observation_cells: Requested flat cell indices or (z,y,x) triplets.
        """
        self._require_state()
        prepared = self._prepare_interval(interval)
        return self._advance_prepared(prepared, observation_cells=observation_cells)

    def _advance_prepared(
        self, prepared: Any, *, observation_cells: Any | None = None
    ) -> TransientAdvanceReport:
        # Output windows share the original validated water/source rates.
        # Redifferencing rounded intermediate W values can manufacture a water
        # defect when a small transient sits on a large existing inventory.
        if prepared.start_time != self.current_time:
            raise ValueError("Flow interval must start at the accepted transport time.")
        if not np.array_equal(prepared.water_start, self._water):
            raise ValueError(
                "Flow interval start water differs from the accepted water volume."
            )
        observations = self._observations(observation_cells)
        saved = self.checkpoint()
        counts_before = (self.accepted_steps, self.rejected_steps, self.dry_event_steps)
        times = [self.current_time]
        masses = [self.last_budget.final_mass]
        observed = [self.backend.sample(observations)]
        next_step = self.maximum_time_step
        try:
            while self.current_time < prepared.end_time:
                remaining = prepared.end_time - self.current_time
                dt = min(next_step, self.maximum_time_step, remaining)
                start_problem = prepared.problem_at(self.current_time)
                while True:
                    end_time = (
                        prepared.end_time if dt >= remaining else self.current_time + dt
                    )
                    if end_time <= self.current_time:
                        raise RuntimeError(
                            "Transport timestep cannot advance the floating-point clock."
                        )
                    dt = end_time - self.current_time
                    end_problem = prepared.problem_at(end_time)
                    dry_event = bool(
                        np.any(
                            (
                                (start_problem.water_volume == 0.0)
                                != (end_problem.water_volume == 0.0)
                            )
                            & start_problem.active
                        )
                    )
                    effective_method = "backward_euler" if dry_event else self.method
                    effective_advection = "upwind" if dry_event else self.advection
                    if effective_method != "ssprk2":
                        break
                    rate = max(
                        float(np.max(start_problem.explicit_rate)),
                        float(np.max(end_problem.explicit_rate)),
                    )
                    bound = self.cfl / rate if rate > 0.0 else np.inf
                    if dt <= bound * (1.0 + 8.0 * np.finfo(float).eps):
                        break
                    if not np.isfinite(bound) or bound <= 0.0:
                        raise RuntimeError(
                            "No positive explicit timestep for the prescribed water path."
                        )
                    shortened = bound
                    if self.current_time + shortened >= end_time:
                        # A smaller real dt can round to the same clock value.
                        # Require actual progress in the CFL retry loop.
                        shortened = 0.5 * dt
                    if self.current_time + shortened <= self.current_time:
                        raise RuntimeError(
                            "The CFL timestep is below floating-point time resolution."
                        )
                    dt = shortened
                self._concentration_scale = max(
                    self._concentration_scale,
                    float(np.max(start_problem.inflow)),
                    float(np.max(start_problem.injection_concentration)),
                )
                self.backend.prepare_step(start_problem, end_problem)
                metrics = self.backend.trial_step(
                    dt,
                    method=effective_method,
                    advection=effective_advection,
                    **self.linear_options,
                )
                reason = self._trial_reason(metrics, end_problem.water_volume)
                if reason:
                    self.rejected_steps += 1
                    retry = 0.5 * dt
                    if (
                        retry < self.minimum_time_step
                        or self.current_time + retry <= self.current_time
                    ):
                        raise RuntimeError(
                            f"Transient trial failed at time {self.current_time:.16g}: {reason}; "
                            "cannot retry above minimum_time_step. The entire flow interval was rolled back."
                        )
                    next_step = retry
                    continue
                self.backend.accept()
                self._water = end_problem.water_volume.copy()
                self.current_time = end_time
                for key, accumulator in self._ledger.items():
                    accumulator.add(float(metrics[key]))
                self.last_budget = _make_budget(
                    self._initial_mass,
                    float(metrics["mass_after"]),
                    {
                        key: accumulator.total
                        for key, accumulator in self._ledger.items()
                    },
                )
                self.accepted_steps += 1
                self.dry_event_steps += int(dry_event)
                self.linear_iterations += int(metrics["linear_iterations"])
                self.limited_faces += int(metrics["limited_faces"])
                times.append(self.current_time)
                masses.append(float(metrics["mass_after"]))
                observed.append(self.backend.sample(observations))
                next_step = min(self.maximum_time_step, 2.0 * dt)
                remaining = prepared.end_time - self.current_time
                terminal_event = np.any(
                    ((self._water == 0.0) != (prepared.water_end == 0.0))
                    & start_problem.active
                )
                if terminal_event and 0.0 < remaining <= self.maximum_time_step:
                    # Low explicit CFL values otherwise approach W=0
                    # geometrically forever. Schedule the declared implicit
                    # endpoint event once it fits the user's maximum step.
                    next_step = remaining
        except BaseException:
            self.restore(saved)
            raise
        return TransientAdvanceReport(
            np.asarray(times),
            np.asarray(masses),
            np.asarray(observed).reshape(len(times), len(observations)),
            self.accepted_steps - counts_before[0],
            self.rejected_steps - counts_before[1],
            self.dry_event_steps - counts_before[2],
            self.last_budget,
        )

    def run(
        self,
        initial_concentration: Any,
        intervals: Any,
        *,
        output_times: Any | None = None,
        observation_cells: Any | None = None,
        retained_mass: Any = 0.0,
    ) -> TransientTransportResult:
        """Run a finite sequence of hydraulic packets and retain requested outputs.

        :param initial_concentration: Initial dissolved concentration.
        :param intervals: Nonempty chronological sequence of FlowInterval packets.
        :param output_times: Requested snapshot times; initial/final are always included.
        :param observation_cells: Cells sampled after accepted transport substeps.
        :param retained_mass: Initial inventory in exactly dry active cells.
        """
        packets = list(intervals)
        if not packets:
            raise ValueError("At least one flow interval is required.")
        first = self._prepare_interval(packets[0])
        beginning = first.start_time
        finish = packets[-1].end_time
        supplied = np.asarray(
            [] if output_times is None else output_times, dtype=np.float64
        )
        if supplied.ndim != 1 or np.any(~np.isfinite(supplied)):
            raise ValueError("output_times must be a one-dimensional finite sequence.")
        if np.any(supplied < beginning) or np.any(supplied > finish):
            raise ValueError("Requested output lies outside the flow sequence.")
        requested = np.unique(np.concatenate(([beginning], supplied, [finish])))
        observations = self._observations(observation_cells)
        self.reset(
            initial_concentration,
            water_volume=first.water_start.reshape(self.grid.shape),
            start_time=beginning,
            retained_mass=retained_mass,
        )
        snapshots = [self.snapshot()]
        snapshot_times = [beginning]
        step_times = [beginning]
        masses = [self.last_budget.final_mass]
        observed = [self.backend.sample(observations)]
        for packet in packets:
            prepared = self._prepare_interval(packet)
            if prepared.start_time != self.current_time:
                raise ValueError("Flow intervals must be contiguous and chronological.")
            targets = np.unique(
                np.concatenate(
                    (
                        requested[
                            (requested > prepared.start_time)
                            & (requested <= prepared.end_time)
                        ],
                        [prepared.end_time],
                    )
                )
            )
            for target in targets:
                part = prepared.slice(self.current_time, float(target))
                report = self._advance_prepared(part, observation_cells=observations)
                step_times.extend(report.step_times[1:])
                masses.extend(report.mass_history[1:])
                observed.extend(report.observation_history[1:])
                if target in requested:
                    snapshot_times.append(float(target))
                    snapshots.append(self.snapshot())
        return TransientTransportResult(
            times=np.asarray(snapshot_times),
            states=[snapshot["concentration"] for snapshot in snapshots],
            step_times=np.asarray(step_times),
            mass_history=np.asarray(masses),
            observation_history=np.asarray(observed).reshape(
                len(step_times), len(observations)
            ),
            observation_indices=observations,
            accepted_steps=self.accepted_steps,
            rejected_steps=self.rejected_steps,
            budget=self.last_budget,
            backend=self.backend.name,
            device=self.backend.device,
            method=self.method,
            advection=self.advection,
            precision=str(self.precision_policy.storage_dtype),
            linear_iterations=self.linear_iterations,
            limited_faces=self.limited_faces,
            tolerances={
                "mass_absolute": self.mass_absolute_tolerance,
                "mass_relative": self.mass_relative_tolerance,
                "water_balance_absolute_rate": self.water_balance_atol,
                "water_balance_relative": self.water_balance_rtol,
                "concentration_roundoff_multiplier": 64.0,
                "cfl": self.cfl,
                "linear": dict(self.linear_options),
            },
            water_volumes=[snapshot["water_volume"] for snapshot in snapshots],
            solute_masses=[snapshot["solute_mass"] for snapshot in snapshots],
            retained_masses=[snapshot["retained_mass"] for snapshot in snapshots],
            dry_event_steps=self.dry_event_steps,
        )
