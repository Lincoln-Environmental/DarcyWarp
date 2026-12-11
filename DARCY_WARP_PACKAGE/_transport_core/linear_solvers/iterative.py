"""CPU reference implementations of the first stationary and Krylov solvers."""

from __future__ import annotations


from dataclasses import dataclass


import time


from typing import Any


import numpy as np


class _SolverHealth:
    """Optional deterministic residual-health checks shared by CPU solvers."""

    def __init__(
        self,
        *,
        stagnation_window: int | None,
        minimum_relative_improvement: float,
        divergence_factor: float | None,
    ) -> None:
        if stagnation_window is not None and stagnation_window <= 0:
            raise ValueError("stagnation_window must be positive when provided.")
        if minimum_relative_improvement < 0.0 or minimum_relative_improvement >= 1.0:
            raise ValueError("minimum_relative_improvement must be in [0, 1).")
        if divergence_factor is not None and divergence_factor <= 1.0:
            raise ValueError("divergence_factor must exceed 1 when provided.")
        if stagnation_window is None and minimum_relative_improvement != 0.0:
            raise ValueError("minimum_relative_improvement requires stagnation_window.")
        self.stagnation_window = stagnation_window
        self.minimum_relative_improvement = float(minimum_relative_improvement)
        self.divergence_factor = divergence_factor

    def termination_reason(self, history: list[float]) -> str | None:
        """Return a stable failure reason after a non-converged iteration.

        :param history: Residual norms including the latest iteration.
        """
        current = history[-1]
        prior = history[:-1]
        if self.divergence_factor is not None and prior:
            reference = max(min(prior), np.finfo(float).tiny)
            if current > self.divergence_factor * reference:
                return "residual divergence detected"
        if self.stagnation_window is not None and len(history) > self.stagnation_window:
            reference = history[-self.stagnation_window - 1]
            improvement = (reference - current) / max(
                abs(reference), np.finfo(float).tiny
            )
            if improvement < self.minimum_relative_improvement:
                return "stagnation detected"
        return None


@dataclass(slots=True)
class SolveResult:
    """Complete, independently checked outcome of an iterative solve.

    :param solution: Full-grid solution array.
    :param converged: Whether the independent residual check passed.
    :param iterations: Number of completed solver iterations.
    :param initial_residual: Initial residual norm.
    :param final_residual: Independently evaluated final residual norm.
    :param relative_residual: Final-to-initial residual ratio.
    :param absolute_residual: Alias of the final absolute residual norm.
    :param tolerance: Effective convergence tolerance.
    :param termination_reason: Stable human-readable termination reason.
    :param residual_history: Residual norm sequence.
    :param runtime_seconds: Total solve-call duration.
    :param precision: Full-field storage precision.
    :param breakdown: Whether an algebraic or non-finite breakdown occurred.
    :param reduction_precision: Scalar reduction precision.
    """

    solution: np.ndarray
    converged: bool
    iterations: int
    initial_residual: float
    final_residual: float
    relative_residual: float
    absolute_residual: float
    tolerance: float
    termination_reason: str
    residual_history: tuple[float, ...]
    runtime_seconds: float
    precision: str
    breakdown: bool = False
    reduction_precision: str | None = None

    @property
    def storage_precision(self) -> str:
        """Return the storage precision under its explicit modern name."""
        return self.precision

    @property
    def iteration_count(self) -> int:
        """Alias useful for reporting APIs."""
        return self.iterations

    @property
    def status(self) -> str:
        """Return ``converged`` or the stable diagnostic status."""
        return "converged" if self.converged else self.termination_reason


def _as_array(operator: Any, values: Any, name: str) -> np.ndarray:
    array = values.values if hasattr(values, "values") else np.asarray(values)
    dtype = getattr(getattr(operator, "diffusivity", None), "dtype", np.float64)
    array = np.asarray(array, dtype=dtype)
    if array.ndim == 0:
        array = np.full(operator.shape, array.item(), dtype=dtype)
    if array.shape != operator.shape:
        raise ValueError(f"{name} must have shape {operator.shape}; got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return array.copy()


def _prepare_initial(operator: Any, initial_guess: Any | None) -> np.ndarray:
    if initial_guess is None:
        dtype = getattr(getattr(operator, "diffusivity", None), "dtype", np.float64)
        return np.zeros(operator.shape, dtype=dtype)
    return _as_array(operator, initial_guess, "initial_guess")


def _dot(
    operator: Any, left: np.ndarray, right: np.ndarray, active: np.ndarray
) -> float:
    if hasattr(operator, "dot"):
        return float(operator.dot(left, right))
    return float(np.dot(left[active], right[active]))


def _norm(operator: Any, values: np.ndarray, active: np.ndarray) -> float:
    if hasattr(operator, "norm"):
        return float(operator.norm(values))
    return float(np.linalg.norm(values[active]))


def _result(
    operator: Any,
    source: np.ndarray,
    solution: np.ndarray,
    history: list[float],
    iterations: int,
    converged: bool,
    tolerance: float,
    reason: str,
    started: float,
    breakdown: bool,
) -> SolveResult:
    # Recalculate from the physical affine operator after the iteration loop.
    residual = np.asarray(operator.residual(solution, source), dtype=np.float64)
    active = np.asarray(operator.mesh.active, dtype=bool)
    final_norm = _norm(operator, residual, active)
    initial_norm = float(history[0]) if history else final_norm
    relative = 0.0 if initial_norm == 0.0 else final_norm / initial_norm
    verified_converged = bool(
        np.isfinite(final_norm) and final_norm <= tolerance and not breakdown
    )
    if verified_converged:
        converged = True
        if reason in ("maximum iterations reached", "initial residual is non-finite"):
            reason = "residual tolerance reached"
    elif converged:
        converged = False
        reason = "independent residual check failed"
    elif not np.isfinite(final_norm):
        reason = "independent residual is non-finite"
    return SolveResult(
        solution=solution,
        converged=bool(converged),
        iterations=int(iterations),
        initial_residual=initial_norm,
        final_residual=final_norm,
        relative_residual=relative,
        absolute_residual=final_norm,
        tolerance=float(tolerance),
        termination_reason=reason,
        residual_history=tuple(float(item) for item in history),
        runtime_seconds=time.perf_counter() - started,
        precision=str(solution.dtype),
        breakdown=bool(breakdown),
        reduction_precision=str(
            getattr(
                getattr(operator, "precision_policy", None),
                "reduction_dtype",
                solution.dtype,
            )
        ),
    )
