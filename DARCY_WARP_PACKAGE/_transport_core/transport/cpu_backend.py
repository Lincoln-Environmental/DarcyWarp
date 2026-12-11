"""NumPy reference execution of conservative three-dimensional solute transport.

Face ownership and donor budgeting follow the conservative pattern used in
FloodWarp. The implementation here uses solute inventory and prescribed water
discharges; shallow-water pressure, momentum and wetting rules are absent.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from ..linear_solvers import GMRESSolver


class _ImplicitTransportOperator:
    """Integrated backward-Euler matrix for the existing nonsymmetric solver."""

    def __init__(self, backend: "NumpyTransportBackend", step: float) -> None:
        self.backend = backend
        self.problem = backend.problem
        self.step = step
        self.shape = (self.problem.size,)
        self.mesh = SimpleNamespace(active=self.problem.active, shape=self.shape)
        self.precision_policy = self.problem.precision_policy
        self.storage_dtype = self.problem.storage_dtype
        self.reduction_dtype = np.dtype(np.float64)
        self.diffusivity = np.ones(self.shape, dtype=self.storage_dtype)
        self.boundary_offset = np.zeros(self.shape, dtype=self.storage_dtype)
        self.diagonal = self.problem.water_volume + step * self.problem.linear_diagonal

    def _normalise_field(self, values: Any, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=self.storage_dtype)
        if array.shape != self.shape:
            raise ValueError(f"{name} must have shape {self.shape}.")
        return array

    def apply_linear(self, values: Any) -> np.ndarray:
        field = self._normalise_field(values, "values")
        action = self.backend._linear_action(field)
        result = self.problem.water_volume * field + self.step * action
        result[~self.problem.active] = field[~self.problem.active]
        return result.astype(self.storage_dtype)

    def effective_rhs(self, source: Any) -> np.ndarray:
        return self._normalise_field(source, "source")

    def residual(self, values: Any, source: Any) -> np.ndarray:
        return self.apply_linear(values) - self.effective_rhs(source)

    def diagonal_preconditioner(self) -> np.ndarray:
        inverse = np.zeros(self.shape, dtype=self.storage_dtype)
        valid = self.problem.active & (np.abs(self.diagonal) > np.finfo(float).tiny)
        inverse[valid] = 1.0 / self.diagonal[valid]
        return inverse

    def dot(self, left: Any, right: Any) -> float:
        active = self.problem.active
        first = np.asarray(left, dtype=np.float64)[active]
        second = np.asarray(right, dtype=np.float64)[active]
        return float(np.dot(first, second))

    def norm(self, values: Any) -> float:
        return float(np.sqrt(max(self.dot(values, values), 0.0)))


class NumpyTransportBackend:
    """Prepared CPU transport buffers and conservative trial steps.

    :param problem: Prepared :class:`TransportProblem` with steady water fluxes.
    """

    name = "numpy"
    device = "cpu"

    def __init__(self, problem: Any) -> None:
        self.problem = problem
        self.state = np.zeros(problem.size, dtype=problem.storage_dtype)
        self.candidate = np.zeros_like(self.state)
        self._rows = np.repeat(
            np.arange(problem.n_faces), np.diff(problem.dispersion_indptr)
        )
        self._signs = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        self._source = (
            problem.injection_rate * problem.injection_concentration
            + problem.mass_loading_rate
        )
        self._boundary_sign = np.zeros(problem.n_faces)
        self._boundary_sign[problem.left < 0] = -1.0
        self._boundary_sign[problem.right < 0] = 1.0
        self._offset_flux = self._face_flux(np.zeros(problem.size), "upwind")

    def reset(self, initial: Any) -> None:
        """Set an initial concentration, clearing any previous trial.

        :param initial: Nonnegative finite scalar or grid-shaped concentration.
        """
        values = np.asarray(initial, dtype=self.problem.storage_dtype)
        if values.ndim == 0:
            values = np.full(self.problem.shape, values.item(), dtype=values.dtype)
        if values.shape != self.problem.shape:
            raise ValueError(
                f"initial concentration must have shape {self.problem.shape}."
            )
        values = values.reshape(-1)
        active = self.problem.active
        if np.any(~np.isfinite(values[active])) or np.any(values[active] < 0.0):
            raise ValueError("initial concentration must be finite and nonnegative.")
        self.state[:] = 0.0
        self.state[active] = values[active]
        self.candidate[:] = self.state

    def to_numpy(self) -> np.ndarray:
        """Return an independent copy of the accepted concentration."""
        return self.state.reshape(self.problem.shape).copy()

    def sample(self, indices: Any) -> np.ndarray:
        """Return only requested accepted cell concentrations.

        :param indices: Flat cell indices.
        """
        return self.state[np.asarray(indices, dtype=np.int64)].astype(np.float64)

    def accept(self) -> None:
        """Commit the last candidate after the common acceptance checks."""
        self.state[:] = self.candidate

    def _slopes(self, concentration: np.ndarray) -> np.ndarray:
        problem = self.problem
        slopes = np.zeros((problem.size, 3), dtype=np.float64)
        values = concentration.astype(np.float64)
        for axis in range(3):
            minus = problem.neighbours[:, 2 * axis]
            plus = problem.neighbours[:, 2 * axis + 1]
            valid = problem.active & (minus >= 0) & (plus >= 0)
            cells = np.flatnonzero(valid)
            lower = minus[valid]
            upper = plus[valid]
            coordinate = problem.centres[:, axis]
            backward = (values[cells] - values[lower]) / (
                coordinate[cells] - coordinate[lower]
            )
            forward = (values[upper] - values[cells]) / (
                coordinate[upper] - coordinate[cells]
            )
            central = (values[upper] - values[lower]) / (
                coordinate[upper] - coordinate[lower]
            )
            same_sign = backward * forward > 0.0
            # Bound the traces at this cell's physical faces. Centre-to-centre
            # slope caps alone can overshoot on strongly graded cell widths.
            width = problem.cell_widths[cells, axis]
            backward_bound = 2.0 * np.abs(values[cells] - values[lower]) / width
            forward_bound = 2.0 * np.abs(values[upper] - values[cells]) / width
            magnitude = np.minimum(
                np.minimum(backward_bound, forward_bound),
                np.abs(central),
            )
            positivity_bound = 2.0 * np.maximum(values[cells], 0.0) / width
            limited = np.sign(backward) * np.minimum(magnitude, positivity_bound)
            slopes[cells, axis] = np.where(same_sign, limited, 0.0)
        return slopes

    def _dispersion_flux(self, concentration: np.ndarray) -> np.ndarray:
        problem = self.problem
        products = problem.dispersion_data * concentration[problem.dispersion_indices]
        return np.bincount(self._rows, weights=products, minlength=problem.n_faces)

    def _face_flux(
        self, concentration: np.ndarray, advection: str, *, affine: bool = True
    ) -> np.ndarray:
        problem = self.problem
        donor = np.where(problem.face_flow >= 0.0, problem.left, problem.right)
        inside = donor >= 0
        upwind = np.zeros(problem.n_faces, dtype=np.float64)
        upwind[inside] = concentration[donor[inside]]
        if affine:
            upwind[~inside] = problem.inflow[~inside]
        if advection == "muscl":
            slopes = self._slopes(concentration)
            cells = donor[inside]
            axes = problem.axis[inside]
            direction = np.where(problem.face_flow[inside] >= 0.0, 1.0, -1.0)
            upwind[inside] += (
                0.5 * direction * problem.cell_widths[cells, axes] * slopes[cells, axes]
            )
        flux = problem.face_flow * upwind + self._dispersion_flux(concentration)
        if affine:
            flux += problem.dispersion_offset
        return flux

    def _divergence(self, flux: np.ndarray) -> np.ndarray:
        result = np.sum(flux[self.problem.cell_faces] * self._signs, axis=1)
        result[~self.problem.active] = 0.0
        return result

    def _linear_action(self, concentration: np.ndarray) -> np.ndarray:
        flux = self._face_flux(concentration, "upwind", affine=False)
        return self._divergence(flux) + self.problem.extraction_rate * concentration

    def _flux_budget(
        self, flux: np.ndarray, extraction: np.ndarray, step: float
    ) -> dict[str, float]:
        outward = self._boundary_sign * flux
        problem = self.problem
        return {
            "boundary_in": step * float(np.sum(np.maximum(-outward, 0.0))),
            "boundary_out": step * float(np.sum(np.maximum(outward, 0.0))),
            "injection": step
            * float(np.sum(problem.injection_rate * problem.injection_concentration)),
            "extraction": step * float(np.sum(extraction)),
            "loading": step * float(np.sum(problem.mass_loading_rate)),
        }

    def _euler_stage(
        self, concentration: np.ndarray, step: float, advection: str
    ) -> tuple[np.ndarray, dict[str, float], int]:
        problem = self.problem
        flux = self._face_flux(concentration, advection)
        extraction = problem.extraction_rate * concentration
        outgoing = (
            np.sum(np.maximum(flux[problem.cell_faces] * self._signs, 0.0), axis=1)
            + extraction
        )
        available = np.maximum(
            problem.water_volume * concentration + step * self._source, 0.0
        )
        factor = np.ones(problem.size, dtype=np.float64)
        limiting = problem.active & (step * outgoing > available)
        margin = 1.0 - 4.0 * np.finfo(problem.storage_dtype).eps
        factor[limiting] = margin * available[limiting] / (step * outgoing[limiting])
        donor = np.where(flux >= 0.0, problem.left, problem.right)
        internal_donor = donor >= 0
        face_factor = np.ones(problem.n_faces)
        face_factor[internal_donor] = factor[donor[internal_donor]]
        flux *= face_factor
        extraction *= factor
        mass = problem.water_volume * concentration + step * (
            self._source - extraction - self._divergence(flux)
        )
        result = np.zeros(problem.size, dtype=problem.storage_dtype)
        active = problem.active
        result[active] = mass[active] / problem.water_volume[active]
        return (
            result,
            self._flux_budget(flux, extraction, step),
            int(np.count_nonzero(face_factor < 1.0)),
        )

    def _metrics(self, budget: dict[str, float], **extra: Any) -> dict[str, Any]:
        active = self.problem.active
        values = self.candidate[active]
        result = {
            "finite": bool(np.all(np.isfinite(values))),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "mass_before": float(
                np.dot(self.problem.water_volume, self.state.astype(np.float64))
            ),
            "mass_after": float(
                np.dot(self.problem.water_volume, self.candidate.astype(np.float64))
            ),
        }
        result.update(budget)
        result.update(extra)
        return result

    def trial_step(
        self,
        dt: float,
        *,
        method: str,
        advection: str,
        relative_tolerance: float = 1.0e-10,
        absolute_tolerance: float = 1.0e-12,
        maximum_iterations: int = 300,
        restart: int = 30,
    ) -> dict[str, Any]:
        """Prepare a candidate and independently evaluate its mass transfers.

        :param dt: Positive trial duration.
        :param method: ``ssprk2`` or ``backward_euler``.
        :param advection: ``upwind`` or ``muscl``; implicit stepping uses upwind.
        :param relative_tolerance: Relative initial linear-residual tolerance.
        :param absolute_tolerance: Absolute integrated linear-residual tolerance.
        :param maximum_iterations: Maximum Krylov iterations.
        :param restart: Restarted Krylov basis length.
        """
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if advection not in ("upwind", "muscl"):
            raise ValueError("advection must be upwind or muscl.")
        if method == "ssprk2":
            first, first_budget, first_limited = self._euler_stage(
                self.state, dt, advection
            )
            second, second_budget, second_limited = self._euler_stage(
                first, dt, advection
            )
            self.candidate[:] = 0.5 * (self.state + second)
            budget = {}
            for key in first_budget:
                budget[key] = 0.5 * (first_budget[key] + second_budget[key])
            return self._metrics(
                budget,
                linear_converged=True,
                linear_iterations=0,
                linear_residual=0.0,
                limited_faces=first_limited + second_limited,
            )
        if method != "backward_euler":
            raise ValueError("method must be ssprk2 or backward_euler.")
        if advection != "upwind":
            raise ValueError("backward_euler currently requires upwind advection.")
        operator = _ImplicitTransportOperator(self, dt)
        rhs = self.problem.water_volume * self.state + dt * (
            self._source - self._divergence(self._offset_flux)
        )
        rhs[~self.problem.active] = 0.0
        solver = GMRESSolver(
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
            maximum_iterations=maximum_iterations,
            restart=restart,
        )
        result = solver.solve(
            operator, rhs.astype(self.problem.storage_dtype), self.state.copy()
        )
        self.candidate[:] = result.solution
        flux = self._face_flux(self.candidate, "upwind")
        extraction = self.problem.extraction_rate * self.candidate
        return self._metrics(
            self._flux_budget(flux, extraction, dt),
            linear_converged=bool(result.converged),
            linear_iterations=int(result.iterations),
            linear_residual=float(result.final_residual),
            limited_faces=0,
        )
