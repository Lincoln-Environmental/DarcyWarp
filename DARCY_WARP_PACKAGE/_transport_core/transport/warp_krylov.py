# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent matrix-free Warp FGMRES for the transport equation.

The workspace ownership, flexible right-preconditioned Arnoldi iteration and
true-residual restart structure adapt DarcyWarp's ``solvers/fgmres.py`` at
9e7b6286a89c31ca140fb7ccb716d1df13c6ee71 (AGPL-3.0-or-later). Groundwater
physics is excluded. Full vectors retain the transport storage precision;
reductions and the small host Hessenberg problem use FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..backend.warp_backend import require_warp
from ..backend.warp_vector import WarpVectorOps

wp = require_warp()


@dataclass(slots=True)
class WarpKrylovResult:
    """Outcome of a solve whose full solution remains in its workspace."""

    converged: bool
    iterations: int
    residual: float


class WarpFGMRESWorkspace:
    """Own reusable vectors for a fixed-size flexible GMRES solve.

    :param size: Number of flattened cells in the three-dimensional grid.
    :param dtype: Concentration storage dtype, FP32 or FP64.
    :param active: Persistent device array containing the active-cell mask.
    :param device: Warp execution device.
    :param restart: Maximum Arnoldi vectors per restart.
    """

    def __init__(
        self, *, size: int, dtype: Any, active: Any, device: Any, restart: int
    ) -> None:
        if int(restart) < 1:
            raise ValueError("restart must be positive.")
        self.size = int(size)
        self.dtype = np.dtype(dtype)
        self.device = wp.get_device(device)
        self.restart = int(restart)
        self.active = active
        self.vectors = WarpVectorOps(
            device=self.device,
            dtype=self.dtype,
            size=self.size,
            reduction_dtype=np.float64,
        )
        self.weights = wp.array(
            np.ones(self.size, dtype=np.float64), dtype=wp.float64, device=self.device
        )
        self.basis = [self.vectors.zeros() for _ in range(self.restart + 1)]
        self.preconditioned = [self.vectors.zeros() for _ in range(self.restart)]
        self.solution = self.vectors.zeros()
        self.residual = self.vectors.zeros()
        self.work = self.vectors.zeros()
        self.applied = self.vectors.zeros()

    def _dot(self, left: Any, right: Any) -> float:
        return self.vectors.dot(left, right, self.weights, self.active)

    def _norm(self, values: Any) -> float:
        squared = self._dot(values, values)
        if not np.isfinite(squared) or squared < 0.0:
            return float("nan")
        return float(np.sqrt(squared))

    def _true_residual(
        self, rhs: Any, apply_operator: Callable[[Any, Any], None]
    ) -> float:
        apply_operator(self.solution, self.applied)
        self.vectors.linear_combination(rhs, 1.0, self.applied, -1.0, self.residual)
        return self._norm(self.residual)

    def solve(
        self,
        *,
        rhs: Any,
        initial: Any,
        apply_operator: Callable[[Any, Any], None],
        apply_preconditioner: Callable[[Any, Any], None],
        relative_tolerance: float,
        absolute_tolerance: float,
        maximum_iterations: int,
    ) -> WarpKrylovResult:
        """Solve with device vectors and an independently recomputed residual.

        Relative tolerance is measured against the initial true residual,
        matching the package's NumPy Krylov convention. Only reduction scalars
        and the restart-sized Hessenberg problem reach the host.

        :param rhs: Device right-hand side.
        :param initial: Device initial guess, copied without changing the input.
        :param apply_operator: Callback writing the linear action to its output.
        :param apply_preconditioner: Callback writing a right-preconditioned vector.
        :param relative_tolerance: Relative true-residual threshold.
        :param absolute_tolerance: Absolute true-residual threshold.
        :param maximum_iterations: Total permitted Arnoldi iterations.
        """
        if (
            not np.isfinite(relative_tolerance)
            or not np.isfinite(absolute_tolerance)
            or relative_tolerance < 0.0
            or absolute_tolerance < 0.0
            or int(maximum_iterations) < 0
        ):
            raise ValueError(
                "Linear tolerances must be finite/nonnegative and iterations nonnegative."
            )
        self.vectors.copy(initial, self.solution)
        beta = self._true_residual(rhs, apply_operator)
        tolerance = max(float(absolute_tolerance), float(relative_tolerance) * beta)
        if not np.isfinite(beta):
            return WarpKrylovResult(False, 0, beta)
        if beta <= tolerance:
            return WarpKrylovResult(True, 0, beta)
        iterations = 0
        maximum = int(maximum_iterations)
        machine_epsilon = float(np.finfo(self.dtype).eps)
        while iterations < maximum:
            self.vectors.copy(self.residual, self.basis[0])
            self.vectors.scale(self.basis[0], 1.0 / beta)
            hessenberg = np.zeros((self.restart + 1, self.restart), dtype=np.float64)
            cosine = np.zeros(self.restart, dtype=np.float64)
            sine = np.zeros(self.restart, dtype=np.float64)
            transformed_rhs = np.zeros(self.restart + 1, dtype=np.float64)
            transformed_rhs[0] = beta
            used = 0
            arnoldi_breakdown = False
            for column in range(min(self.restart, maximum - iterations)):
                apply_preconditioner(self.basis[column], self.preconditioned[column])
                apply_operator(self.preconditioned[column], self.work)
                original_norm = self._norm(self.work)
                if not np.isfinite(original_norm):
                    return WarpKrylovResult(False, iterations, float("nan"))
                # Two modified Gram--Schmidt passes make the small restarted
                # basis more robust for heterogeneous, nonsymmetric transport.
                for _ in range(2):
                    for row in range(column + 1):
                        coefficient = self._dot(self.work, self.basis[row])
                        if not np.isfinite(coefficient):
                            return WarpKrylovResult(False, iterations, float("nan"))
                        hessenberg[row, column] += coefficient
                        self.vectors.axpy(self.basis[row], -coefficient, self.work)
                next_norm = self._norm(self.work)
                if not np.isfinite(next_norm):
                    return WarpKrylovResult(False, iterations, float("nan"))
                hessenberg[column + 1, column] = next_norm
                threshold = machine_epsilon * max(original_norm, np.finfo(float).tiny)
                arnoldi_breakdown = next_norm <= threshold
                if not arnoldi_breakdown:
                    self.vectors.copy(self.work, self.basis[column + 1])
                    self.vectors.scale(self.basis[column + 1], 1.0 / next_norm)
                for row in range(column):
                    first = hessenberg[row, column]
                    second = hessenberg[row + 1, column]
                    hessenberg[row, column] = cosine[row] * first + sine[row] * second
                    hessenberg[row + 1, column] = (
                        -sine[row] * first + cosine[row] * second
                    )
                denominator = float(
                    np.hypot(hessenberg[column, column], hessenberg[column + 1, column])
                )
                if not np.isfinite(denominator) or denominator == 0.0:
                    arnoldi_breakdown = True
                    break
                cosine[column] = hessenberg[column, column] / denominator
                sine[column] = hessenberg[column + 1, column] / denominator
                hessenberg[column, column] = denominator
                hessenberg[column + 1, column] = 0.0
                transformed_rhs[column + 1] = -sine[column] * transformed_rhs[column]
                transformed_rhs[column] *= cosine[column]
                used = column + 1
                iterations += 1
                if abs(transformed_rhs[column + 1]) <= tolerance or arnoldi_breakdown:
                    break
            if used == 0:
                return WarpKrylovResult(False, iterations, beta)
            try:
                coefficients = np.linalg.solve(
                    hessenberg[:used, :used], transformed_rhs[:used]
                )
            except np.linalg.LinAlgError:
                return WarpKrylovResult(False, iterations, beta)
            for column in range(used):
                self.vectors.axpy(
                    self.preconditioned[column],
                    float(coefficients[column]),
                    self.solution,
                )
            beta = self._true_residual(rhs, apply_operator)
            if not np.isfinite(beta):
                return WarpKrylovResult(False, iterations, beta)
            if beta <= tolerance:
                return WarpKrylovResult(True, iterations, beta)
            if arnoldi_breakdown:
                return WarpKrylovResult(False, iterations, beta)
        return WarpKrylovResult(False, iterations, beta)
