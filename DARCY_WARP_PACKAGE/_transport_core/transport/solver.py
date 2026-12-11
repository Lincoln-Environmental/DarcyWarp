"""Transactional time integration of conservative passive solute transport."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .cpu_backend import NumpyTransportBackend
from .result import TransportBudget, TransportResult


class _CompensatedSum:
    """Accumulate accepted transfers without accumulating rejected work."""

    def __init__(self) -> None:
        self.total = 0.0
        self.compensation = 0.0

    def add(self, value: float) -> None:
        corrected = value - self.compensation
        updated = self.total + corrected
        self.compensation = (updated - self.total) - corrected
        self.total = updated


def _make_budget(
    initial: float, final: float, transfers: dict[str, float]
) -> TransportBudget:
    error = math.fsum(
        (
            final,
            -initial,
            -transfers["boundary_in"],
            transfers["boundary_out"],
            -transfers["injection"],
            transfers["extraction"],
            -transfers["loading"],
        )
    )
    scale = max(
        abs(initial), abs(final), math.fsum(abs(value) for value in transfers.values())
    )
    relative = error / scale if scale > 0.0 else 0.0
    return TransportBudget(
        initial, final, **transfers, mass_error=error, relative_mass_error=relative
    )


class TransportSolver:
    """Prepared CPU or Warp solver for one passive solute in steady water flow.

    Full fields remain in the selected backend. Only requested snapshots and
    observation values are downloaded; each accepted step records scalar mass
    accounts. A rejected trial changes neither the accepted state nor its ledger.

    :param problem: Prepared three-dimensional :class:`TransportProblem`.
    :param backend: ``numpy`` or ``warp``.
    :param device: Warp device identifier; NumPy requires ``cpu``.
    :param method: ``ssprk2`` or ``backward_euler``.
    :param advection: ``muscl`` or ``upwind``. Backward Euler requires upwind.
    :param cfl: Fraction of the explicit advection/dispersion stability bound.
    :param maximum_time_step: Maximum permitted trial duration.
    :param minimum_time_step: Smallest retry step; never overrides acceptance.
    :param mass_absolute_tolerance: Absolute mass-balance acceptance tolerance.
    :param mass_relative_tolerance: Relative inventory/gross-transfer tolerance.
        Defaults to a precision-aware bound, also accounting for the linear
        tolerance when backward Euler is selected.
    :param linear_relative_tolerance: Relative initial-residual tolerance.
    :param linear_absolute_tolerance: Absolute integrated linear-residual tolerance.
    :param linear_maximum_iterations: Maximum iterations per implicit solve.
    :param linear_restart: Krylov restart length.
    :param use_cuda_graphs: Reuse eligible CUDA graphs in the Warp backend.
    """

    def __init__(
        self,
        problem: Any,
        *,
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
    ) -> None:
        if np.any(problem.water_volume[problem.active] <= 0.0) or np.any(
            getattr(problem, "water_volume_rate", 0.0) != 0.0
        ):
            raise ValueError(
                "Changing or dry water storage requires TransientTransportSolver."
            )
        if method not in ("ssprk2", "backward_euler"):
            raise ValueError("method must be ssprk2 or backward_euler.")
        if advection not in ("upwind", "muscl"):
            raise ValueError("advection must be upwind or muscl.")
        if method == "backward_euler" and advection != "upwind":
            raise ValueError("backward_euler requires advection='upwind'.")
        if not np.isfinite(cfl) or not 0.0 < cfl <= 1.0:
            raise ValueError("cfl must lie in (0, 1].")
        if np.isnan(maximum_time_step) or maximum_time_step <= 0.0:
            raise ValueError("maximum_time_step must be positive.")
        if not np.isfinite(minimum_time_step) or minimum_time_step <= 0.0:
            raise ValueError("minimum_time_step must be finite and positive.")
        if maximum_time_step < minimum_time_step:
            raise ValueError(
                "maximum_time_step must not be smaller than minimum_time_step."
            )
        for value, name in (
            (mass_absolute_tolerance, "mass_absolute_tolerance"),
            (linear_relative_tolerance, "linear_relative_tolerance"),
            (linear_absolute_tolerance, "linear_absolute_tolerance"),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if linear_maximum_iterations < 1 or linear_restart < 2:
            raise ValueError(
                "linear_maximum_iterations must be positive and linear_restart >= 2."
            )
        epsilon = np.finfo(problem.storage_dtype).eps
        if mass_relative_tolerance is None:
            mass_relative_tolerance = 128.0 * epsilon
            if method == "backward_euler":
                mass_relative_tolerance = max(
                    mass_relative_tolerance, 10.0 * linear_relative_tolerance
                )
        if not np.isfinite(mass_relative_tolerance) or mass_relative_tolerance < 0.0:
            raise ValueError("mass_relative_tolerance must be finite and nonnegative.")
        self.problem = problem
        self.method = method
        self.advection = advection
        self.cfl = float(cfl)
        self.maximum_time_step = float(maximum_time_step)
        self.minimum_time_step = float(minimum_time_step)
        self.mass_absolute_tolerance = float(mass_absolute_tolerance)
        self.mass_relative_tolerance = float(mass_relative_tolerance)
        self.linear_options = {
            "relative_tolerance": float(linear_relative_tolerance),
            "absolute_tolerance": float(linear_absolute_tolerance),
            "maximum_iterations": int(linear_maximum_iterations),
            "restart": int(linear_restart),
        }
        if backend == "numpy":
            if device != "cpu":
                raise ValueError("the numpy backend requires device='cpu'.")
            self.backend = NumpyTransportBackend(problem)
        elif backend == "warp":
            from .warp_backend import WarpTransportBackend

            self.backend = WarpTransportBackend(
                problem, device=device, use_cuda_graphs=use_cuda_graphs
            )
        else:
            raise ValueError("backend must be numpy or warp.")
        self.current_time = 0.0
        self.last_budget: TransportBudget | None = None

    def _observations(self, cells: Any | None) -> np.ndarray:
        if cells is None:
            return np.empty(0, dtype=np.int64)
        raw = np.asarray(cells)
        if raw.size == 0:
            return np.empty(0, dtype=np.int64)
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("observation cells must be integer indices.")
        if raw.ndim == 2 and raw.shape[1] == 3:
            indices = np.ravel_multi_index(tuple(raw.T), self.problem.shape)
        elif raw.ndim == 1:
            indices = raw.astype(np.int64)
        else:
            raise ValueError(
                "observation cells must be flat indices or (z,y,x) triplets."
            )
        if np.any(indices < 0) or np.any(indices >= self.problem.size):
            raise ValueError("an observation index is outside the transport grid.")
        if np.any(~self.problem.active[indices]):
            raise ValueError("observation cells must be active.")
        return indices

    def run(
        self,
        initial_concentration: Any,
        *,
        stop_time: float,
        start_time: float = 0.0,
        output_times: Any | None = None,
        observation_cells: Any | None = None,
    ) -> TransportResult:
        """Run transport, committing only physically accepted trial steps.

        :param initial_concentration: Scalar or grid-shaped initial concentration.
        :param stop_time: Finite final time, not before ``start_time``.
        :param start_time: Finite starting time.
        :param output_times: Optional requested snapshot times; initial and final
            states are always included. Intermediate full states are otherwise omitted.
        :param observation_cells: Flat cell indices or ``(z,y,x)`` triplets sampled
            after every accepted step.
        """
        if (
            not np.isfinite(start_time)
            or not np.isfinite(stop_time)
            or stop_time < start_time
        ):
            raise ValueError(
                "start/stop times must be finite with stop_time >= start_time."
            )
        if output_times is None:
            requested = np.array([start_time, stop_time], dtype=np.float64)
        else:
            supplied = np.asarray(output_times, dtype=np.float64)
            if supplied.ndim != 1 or np.any(~np.isfinite(supplied)):
                raise ValueError(
                    "output_times must be a one-dimensional finite sequence."
                )
            if np.any(supplied < start_time) or np.any(supplied > stop_time):
                raise ValueError(
                    "output times must lie inside the integration interval."
                )
            requested = np.concatenate(([start_time], supplied, [stop_time]))
        requested = np.unique(requested)
        observations = self._observations(observation_cells)
        self.backend.reset(initial_concentration)
        initial = np.asarray(initial_concentration, dtype=self.problem.storage_dtype)
        if initial.ndim == 0:
            initial = np.full(self.problem.shape, initial.item(), dtype=initial.dtype)
        initial = initial.copy()
        initial.reshape(-1)[~self.problem.active] = 0.0
        initial_mass = float(
            np.dot(self.problem.water_volume, initial.reshape(-1).astype(np.float64))
        )
        concentration_scale = max(
            float(np.max(initial)),
            float(np.max(self.problem.inflow)),
            float(np.max(self.problem.injection_concentration)),
            np.finfo(float).tiny,
        )
        ledger = {
            key: _CompensatedSum()
            for key in (
                "boundary_in",
                "boundary_out",
                "injection",
                "extraction",
                "loading",
            )
        }
        empty_transfers = {key: 0.0 for key in ledger}
        self.current_time = float(start_time)
        self.last_budget = _make_budget(initial_mass, initial_mass, empty_transfers)
        snapshots = [initial]
        snapshot_times = [float(start_time)]
        step_times = [float(start_time)]
        masses = [initial_mass]
        observed = [self.backend.sample(observations)]
        accepted = 0
        rejected = 0
        linear_iterations = 0
        limited_faces = 0
        maximum_rate = float(np.max(self.problem.explicit_rate))
        bound = self.cfl / maximum_rate if maximum_rate > 0.0 else np.inf
        if self.method == "backward_euler":
            bound = np.inf
        step_limit = min(self.maximum_time_step, bound)
        next_step = step_limit
        for target in requested[1:]:
            while self.current_time < target:
                step = min(next_step, step_limit, float(target) - self.current_time)
                if self.current_time + step <= self.current_time:
                    raise RuntimeError(
                        "Transport timestep cannot advance the floating-point clock."
                    )
                metrics = self.backend.trial_step(
                    step,
                    method=self.method,
                    advection=self.advection,
                    **self.linear_options,
                )
                trial_transfers = {
                    key: math.fsum((value.total, float(metrics[key])))
                    for key, value in ledger.items()
                }
                trial_budget = _make_budget(
                    initial_mass, float(metrics["mass_after"]), trial_transfers
                )
                gross_step = math.fsum(abs(float(metrics[key])) for key in ledger)
                scale_step = max(
                    abs(float(metrics["mass_before"])),
                    abs(float(metrics["mass_after"])),
                    gross_step,
                )
                step_error = math.fsum(
                    (
                        float(metrics["mass_after"]),
                        -float(metrics["mass_before"]),
                        -float(metrics["boundary_in"]),
                        float(metrics["boundary_out"]),
                        -float(metrics["injection"]),
                        float(metrics["extraction"]),
                        -float(metrics["loading"]),
                    )
                )
                cumulative_scale = max(
                    initial_mass,
                    abs(trial_budget.final_mass),
                    math.fsum(abs(value) for value in trial_transfers.values()),
                )
                step_tolerance = (
                    self.mass_absolute_tolerance
                    + self.mass_relative_tolerance * scale_step
                )
                cumulative_tolerance = (
                    self.mass_absolute_tolerance
                    + self.mass_relative_tolerance * cumulative_scale
                )
                minimum_tolerance = (
                    64.0
                    * np.finfo(self.problem.storage_dtype).eps
                    * max(concentration_scale, abs(float(metrics["maximum"])))
                )
                finite = bool(metrics["finite"]) and all(
                    np.isfinite(metrics[key])
                    for key in (
                        "mass_before",
                        "mass_after",
                        "minimum",
                        "maximum",
                        *ledger,
                    )
                )
                reason = ""
                if not finite:
                    reason = "non-finite concentration or mass account"
                elif not metrics["linear_converged"]:
                    reason = f"linear solve did not converge (residual {metrics['linear_residual']:.6g})"
                elif metrics["minimum"] < -minimum_tolerance:
                    reason = f"negative concentration {metrics['minimum']:.6g}"
                elif abs(step_error) > step_tolerance:
                    reason = f"step mass defect {step_error:.6g} exceeds {step_tolerance:.6g}"
                elif abs(trial_budget.mass_error) > cumulative_tolerance:
                    reason = f"cumulative mass defect {trial_budget.mass_error:.6g} exceeds {cumulative_tolerance:.6g}"
                if reason:
                    rejected += 1
                    reduced = 0.5 * step
                    if (
                        reduced < self.minimum_time_step
                        or self.current_time + reduced <= self.current_time
                    ):
                        raise RuntimeError(
                            f"Transport trial failed at time {self.current_time:.16g}: {reason}; "
                            "cannot retry above minimum_time_step. Accepted state and budget are unchanged."
                        )
                    next_step = reduced
                    continue
                self.backend.accept()
                for key, value in ledger.items():
                    value.add(float(metrics[key]))
                self.current_time += step
                self.last_budget = _make_budget(
                    initial_mass,
                    float(metrics["mass_after"]),
                    {key: value.total for key, value in ledger.items()},
                )
                accepted += 1
                linear_iterations += int(metrics["linear_iterations"])
                limited_faces += int(metrics["limited_faces"])
                step_times.append(self.current_time)
                masses.append(float(metrics["mass_after"]))
                observed.append(self.backend.sample(observations))
                next_step = min(step_limit, 2.0 * step)
            snapshot_times.append(float(target))
            snapshots.append(self.backend.to_numpy())
        return TransportResult(
            times=np.asarray(snapshot_times),
            states=snapshots,
            step_times=np.asarray(step_times),
            mass_history=np.asarray(masses),
            observation_history=np.asarray(observed).reshape(
                len(observed), len(observations)
            ),
            observation_indices=observations,
            accepted_steps=accepted,
            rejected_steps=rejected,
            budget=self.last_budget,
            backend=self.backend.name,
            device=self.backend.device,
            method=self.method,
            advection=self.advection,
            precision=str(self.problem.storage_dtype),
            linear_iterations=linear_iterations,
            limited_faces=limited_faces,
            tolerances={
                "mass_absolute": self.mass_absolute_tolerance,
                "mass_relative": self.mass_relative_tolerance,
                "concentration_roundoff_multiplier": 64.0,
                "cfl": self.cfl,
                "linear": dict(self.linear_options),
            },
        )
