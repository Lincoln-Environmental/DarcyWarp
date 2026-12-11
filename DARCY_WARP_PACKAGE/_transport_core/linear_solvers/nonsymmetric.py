"""CPU reference Krylov solvers for nonsymmetric linear operators."""

from __future__ import annotations


import time


from typing import Any


import numpy as np


from .iterative import (
    SolveResult,
    _SolverHealth,
    _as_array,
    _dot,
    _norm,
    _prepare_initial,
    _result,
)


class GMRESSolver:
    """Restarted right-preconditioned GMRES for general linear operators.

    :param relative_tolerance: Relative physical-residual tolerance.
    :param absolute_tolerance: Absolute physical-residual tolerance.
    :param maximum_iterations: Maximum Arnoldi iterations over all restarts.
    :param restart: Number of Arnoldi vectors retained per restart.
    :param use_diagonal_preconditioner: Use the operator diagonal as a right
        preconditioner when available.
    :param stagnation_window: Residual-history window used to detect stagnation.
    :param minimum_relative_improvement: Required improvement over a stagnation window.
    :param divergence_factor: Stop if the residual exceeds this multiple of its best value.
    """

    def __init__(
        self,
        *,
        relative_tolerance: float = 1.0e-8,
        absolute_tolerance: float = 1.0e-12,
        maximum_iterations: int = 1_000,
        restart: int = 30,
        use_diagonal_preconditioner: bool = True,
        stagnation_window: int | None = None,
        minimum_relative_improvement: float = 0.0,
        divergence_factor: float | None = None,
    ) -> None:
        if (
            relative_tolerance < 0.0
            or absolute_tolerance < 0.0
            or maximum_iterations < 0
        ):
            raise ValueError(
                "tolerances must be non-negative and maximum_iterations must not be negative."
            )
        if restart <= 0:
            raise ValueError("restart must be positive.")
        self.relative_tolerance = float(relative_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)
        self.maximum_iterations = int(maximum_iterations)
        self.restart = int(restart)
        self.use_diagonal_preconditioner = bool(use_diagonal_preconditioner)
        self._health = _SolverHealth(
            stagnation_window=stagnation_window,
            minimum_relative_improvement=minimum_relative_improvement,
            divergence_factor=divergence_factor,
        )

    def _precondition(self, operator: Any, values: np.ndarray) -> np.ndarray:
        if not self.use_diagonal_preconditioner:
            return values.copy()
        return operator.diagonal_preconditioner() * values

    def solve(
        self, operator: Any, source: Any, initial_guess: Any | None = None
    ) -> SolveResult:
        """Solve with restarted Arnoldi iterations and an independent final check.

        :param operator: Nonsymmetric linear operator.
        :param source: Scalar or full-grid physical source.
        :param initial_guess: Optional scalar or full-grid initial state.
        """
        started = time.perf_counter()
        source_array = _as_array(operator, source, "source")
        if hasattr(operator, "ensure_well_posed"):
            operator.ensure_well_posed(source_array)
        solution = _prepare_initial(operator, initial_guess)
        if getattr(operator, "gauge", None) is not None:
            solution = operator.project_solution(solution)
        rhs = operator.effective_rhs(source_array)
        active = np.asarray(operator.mesh.active, dtype=bool)
        residual = rhs - operator.apply_linear(solution)
        if getattr(operator, "gauge", None) is not None:
            residual = operator.project_residual(residual)
        initial = _norm(operator, residual, active)
        tolerance = max(self.absolute_tolerance, self.relative_tolerance * initial)
        history = [initial]
        if not np.isfinite(initial):
            return _result(
                operator,
                source_array,
                solution,
                history,
                0,
                False,
                tolerance,
                "non-finite residual",
                started,
                True,
            )
        if initial <= tolerance:
            return _result(
                operator,
                source_array,
                solution,
                history,
                0,
                True,
                tolerance,
                "initial residual below tolerance",
                started,
                False,
            )
        iterations = 0
        converged = False
        reason = "maximum iterations reached"
        breakdown = False
        reduction_dtype = np.dtype(
            getattr(
                getattr(operator, "precision_policy", None),
                "reduction_dtype",
                np.float64,
            )
        )
        breakdown_epsilon = np.finfo(reduction_dtype).eps
        while iterations < self.maximum_iterations:
            residual = rhs - operator.apply_linear(solution)
            if getattr(operator, "gauge", None) is not None:
                residual = operator.project_residual(residual)
            beta = _norm(operator, residual, active)
            if not np.isfinite(beta):
                reason = "non-finite residual"
                breakdown = True
                break
            if beta <= tolerance:
                converged = True
                reason = "residual tolerance reached"
                break
            basis = [residual / beta]
            preconditioned_basis: list[np.ndarray] = []
            hessenberg = np.zeros(
                (self.restart + 1, self.restart), dtype=reduction_dtype
            )
            reduced_rhs = np.zeros(self.restart + 1, dtype=reduction_dtype)
            reduced_rhs[0] = beta
            cycle_solution = solution.copy()
            cycle_length = min(self.restart, self.maximum_iterations - iterations)
            for column in range(cycle_length):
                z = self._precondition(operator, basis[column])
                preconditioned_basis.append(z)
                candidate = operator.apply_linear(z)
                candidate_norm = _norm(operator, candidate, active)
                if not np.isfinite(candidate_norm):
                    reason = "non-finite Arnoldi vector"
                    breakdown = True
                    break
                candidate_scale = max(candidate_norm, 1.0)
                for row, vector in enumerate(basis):
                    coefficient = _dot(operator, vector, candidate, active)
                    hessenberg[row, column] = coefficient
                    candidate[active] -= coefficient * vector[active]
                hessenberg[column + 1, column] = _norm(operator, candidate, active)
                arnoldi_breakdown = bool(
                    hessenberg[column + 1, column]
                    <= breakdown_epsilon * candidate_scale
                )
                if not arnoldi_breakdown:
                    basis.append(candidate / hessenberg[column + 1, column])
                least_squares, _, _, _ = np.linalg.lstsq(
                    hessenberg[: column + 2, : column + 1],
                    reduced_rhs[: column + 2],
                    rcond=None,
                )
                cycle_solution = solution.copy()
                for index, vector in enumerate(preconditioned_basis):
                    cycle_solution[active] += least_squares[index] * vector[active]
                trial_residual = rhs - operator.apply_linear(cycle_solution)
                if getattr(operator, "gauge", None) is not None:
                    trial_residual = operator.project_residual(trial_residual)
                trial_norm = _norm(operator, trial_residual, active)
                history.append(trial_norm)
                iterations += 1
                if not np.isfinite(trial_norm):
                    reason = "non-finite residual"
                    solution = cycle_solution
                    return _result(
                        operator,
                        source_array,
                        solution,
                        history,
                        iterations,
                        False,
                        tolerance,
                        reason,
                        started,
                        True,
                    )
                if trial_norm <= tolerance:
                    solution = cycle_solution
                    converged = True
                    reason = "residual tolerance reached"
                    break
                health_reason = self._health.termination_reason(history)
                if health_reason is not None:
                    solution = cycle_solution
                    reason = health_reason
                    break
                if arnoldi_breakdown:
                    solution = cycle_solution
                    reason = "Arnoldi breakdown"
                    breakdown = True
                    break
                if iterations >= self.maximum_iterations:
                    break
            solution = cycle_solution
            if converged:
                break
            if breakdown or reason in (
                "stagnation detected",
                "residual divergence detected",
            ):
                break
        return _result(
            operator,
            source_array,
            solution,
            history,
            iterations,
            converged,
            tolerance,
            reason,
            started,
            breakdown,
        )
