"""NumPy inventory transport with changing physical water volumes."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..linear_solvers import GMRESSolver
from .cpu_backend import NumpyTransportBackend, _ImplicitTransportOperator


class _TransientImplicitOperator(_ImplicitTransportOperator):
    """End-capacity matrix with explicit equations for isolated dry residue."""

    def __init__(self, backend: "NumpyTransientTransportBackend", step: float) -> None:
        super().__init__(backend, step)
        self.reservoir = (
            self.problem.active
            & (self.problem.water_volume == 0.0)
            & (self.problem.linear_diagonal == 0.0)
        )
        self.diagonal[self.reservoir] = 1.0

    def apply_linear(self, values: Any) -> np.ndarray:
        result = super().apply_linear(values)
        result[self.reservoir] = np.asarray(values)[self.reservoir]
        return result


class NumpyTransientTransportBackend(NumpyTransportBackend):
    """Conservative mass state and staged transient hydrology on NumPy.

    :param problem: Initial prepared model, allowing zero water in active cells.
    """

    def __init__(self, problem: Any) -> None:
        super().__init__(problem)
        self.water_volume = problem.water_volume.copy()
        self.mass = np.zeros(problem.size, dtype=np.float64)
        self.candidate_mass = np.zeros_like(self.mass)
        self.candidate_water = self.water_volume.copy()
        self._prepared = False
        self._pending = False
        self._start_problem = problem
        self._end_problem = problem

    def reset(self, initial: Any, retained_mass: Any = 0.0) -> None:
        """Set physical inventory, including explicitly retained dry mass.

        :param initial: Initial dissolved concentration, scalar or grid-shaped.
        :param retained_mass: Nonnegative inventory in initially dry cells only.
        """
        super().reset(initial)
        retained = np.broadcast_to(
            np.asarray(retained_mass, dtype=np.float64), self.problem.shape
        ).reshape(-1)
        if np.any(~np.isfinite(retained)) or np.any(retained < 0.0):
            raise ValueError("retained_mass must be finite and nonnegative.")
        permitted = self.problem.active & (self.water_volume == 0.0)
        if np.any(retained[~permitted] != 0.0):
            raise ValueError(
                "retained_mass is allowed only in active, initially dry cells."
            )
        self.mass[:] = self.water_volume * self.state.astype(np.float64) + retained
        self.state[self.water_volume == 0.0] = 0.0
        self.candidate[:] = self.state
        self.candidate_mass[:] = self.mass
        self.candidate_water[:] = self.water_volume
        self._prepared = False
        self._pending = False

    def _use_problem(self, problem: Any) -> None:
        self.problem = problem
        self._rows = np.repeat(
            np.arange(problem.n_faces), np.diff(problem.dispersion_indptr)
        )
        self._source = (
            problem.injection_rate * problem.injection_concentration
            + problem.mass_loading_rate
        )
        self._offset_flux = self._face_flux(np.zeros(problem.size), "upwind")

    def prepare_step(self, start_problem: Any, end_problem: Any) -> None:
        """Stage start/end coefficients without changing the accepted inventory.

        :param start_problem: Water and flux coefficients at the step start.
        :param end_problem: Water and flux coefficients at the step end.
        """
        if (
            start_problem.shape != self.problem.shape
            or end_problem.shape != self.problem.shape
        ):
            raise ValueError("Transient preparation cannot change grid shape.")
        if not np.array_equal(start_problem.water_volume, self.water_volume):
            raise ValueError(
                "Trial start water differs from the accepted water volume."
            )
        self._start_problem = start_problem
        self._end_problem = end_problem
        self.candidate_water[:] = end_problem.water_volume
        self._prepared = True
        self._pending = False

    def checkpoint(self) -> dict[str, np.ndarray]:
        """Copy the accepted state for a coupled interval transaction."""
        return {
            "concentration": self.state.copy(),
            "water_volume": self.water_volume.copy(),
            "solute_mass": self.mass.copy(),
        }

    def restore(self, checkpoint: dict[str, np.ndarray]) -> None:
        """Restore accepted buffers in place and discard the pending trial.

        :param checkpoint: Opaque checkpoint returned by this backend.
        """
        self.state[:] = checkpoint["concentration"]
        self.water_volume[:] = checkpoint["water_volume"]
        self.mass[:] = checkpoint["solute_mass"]
        self._prepared = False
        self._pending = False

    def snapshot(self) -> dict[str, np.ndarray]:
        """Explicitly copy concentration, physical water and wet/dry inventories."""
        shape = self.problem.shape
        retained = np.where(self.water_volume == 0.0, self.mass, 0.0)
        return {
            "concentration": self.state.reshape(shape).copy(),
            "water_volume": self.water_volume.reshape(shape).copy(),
            "solute_mass": self.mass.reshape(shape).copy(),
            "retained_mass": retained.reshape(shape),
        }

    def accept(self) -> None:
        """Commit the checked mass, water and derived concentration together."""
        if not self._pending:
            raise RuntimeError("No transient trial is pending acceptance.")
        self.state[:] = self.candidate
        self.water_volume[:] = self.candidate_water
        self.mass[:] = self.candidate_mass
        self._prepared = False
        self._pending = False

    def _concentration(self, mass: np.ndarray, water: np.ndarray) -> np.ndarray:
        values = np.zeros(self.problem.size, dtype=self.problem.storage_dtype)
        wet = self.problem.active & (water > 0.0)
        values[wet] = mass[wet] / water[wet]
        return values

    def _mass_euler(
        self, mass: np.ndarray, concentration: np.ndarray, dt: float, advection: str
    ) -> tuple[np.ndarray, dict[str, float], int]:
        problem = self.problem
        flux = self._face_flux(concentration, advection)
        extraction = problem.extraction_rate * concentration
        outgoing = (
            np.sum(np.maximum(flux[problem.cell_faces] * self._signs, 0.0), axis=1)
            + extraction
        )
        available = np.maximum(mass + dt * self._source, 0.0)
        factors = np.ones(problem.size)
        limiting = problem.active & (dt * outgoing > available)
        margin = 1.0 - 4.0 * np.finfo(problem.storage_dtype).eps
        factors[limiting] = margin * available[limiting] / (dt * outgoing[limiting])
        donors = np.where(flux >= 0.0, problem.left, problem.right)
        face_factors = np.ones(problem.n_faces)
        interior = donors >= 0
        face_factors[interior] = factors[donors[interior]]
        flux *= face_factors
        extraction *= factors
        updated = mass + dt * (self._source - extraction - self._divergence(flux))
        updated[~problem.active] = 0.0
        return (
            updated,
            self._flux_budget(flux, extraction, dt),
            int(np.count_nonzero(face_factors < 1.0)),
        )

    def _transient_metrics(
        self,
        budget: dict[str, float],
        *,
        auxiliary: np.ndarray | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        active = self.problem.active
        concentration = self.candidate[active]
        mass = self.candidate_mass[active]
        minimum = float(np.min(concentration))
        finite = bool(np.all(np.isfinite(concentration)) and np.all(np.isfinite(mass)))
        if auxiliary is not None:
            minimum = min(minimum, float(np.min(auxiliary[active])))
            finite = finite and bool(np.all(np.isfinite(auxiliary[active])))
        result = {
            "finite": finite,
            "minimum": minimum,
            "maximum": float(np.max(concentration)),
            "minimum_mass": float(np.min(mass)),
            "mass_before": float(np.sum(self.mass, dtype=np.float64)),
            "mass_after": float(np.sum(self.candidate_mass, dtype=np.float64)),
            "dry_mass_after": float(
                np.sum(
                    self.candidate_mass[self.candidate_water == 0.0], dtype=np.float64
                )
            ),
            "water_before": float(np.sum(self.water_volume, dtype=np.float64)),
            "water_after": float(np.sum(self.candidate_water, dtype=np.float64)),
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
        """Integrate inventory with supplied start/end water and coefficients.

        :param dt: Finite positive duration.
        :param method: ``ssprk2`` or ``backward_euler``.
        :param advection: ``muscl`` or ``upwind``; implicit stepping uses upwind.
        :param relative_tolerance: Initial-residual relative linear tolerance.
        :param absolute_tolerance: Absolute integrated linear tolerance.
        :param maximum_iterations: Maximum linear iterations.
        :param restart: Krylov restart length.
        """
        if not self._prepared:
            raise RuntimeError("prepare_step must precede a transient trial.")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if method == "ssprk2":
            changed = (self.water_volume == 0.0) != (self.candidate_water == 0.0)
            if np.any(changed & self.problem.active):
                raise ValueError("Wet/dry transitions require the implicit event step.")
            self._use_problem(self._start_problem)
            stage_mass, first_budget, first_limited = self._mass_euler(
                self.mass, self.state, dt, advection
            )
            stage_concentration = self._concentration(stage_mass, self.candidate_water)
            self._use_problem(self._end_problem)
            second_mass, second_budget, second_limited = self._mass_euler(
                stage_mass, stage_concentration, dt, advection
            )
            self.candidate_mass[:] = 0.5 * self.mass + 0.5 * second_mass
            self.candidate[:] = self._concentration(
                self.candidate_mass, self.candidate_water
            )
            budget = {
                key: 0.5 * first_budget[key] + 0.5 * second_budget[key]
                for key in first_budget
            }
            self._pending = True
            return self._transient_metrics(
                budget,
                linear_converged=True,
                linear_iterations=0,
                linear_residual=0.0,
                limited_faces=first_limited + second_limited,
            )
        if method != "backward_euler" or advection != "upwind":
            raise ValueError(
                "Implicit transient stepping requires backward_euler/upwind."
            )
        self._use_problem(self._end_problem)
        operator = _TransientImplicitOperator(self, dt)
        rhs = self.mass + dt * (self._source - self._divergence(self._offset_flux))
        rhs[~self.problem.active | operator.reservoir] = 0.0
        solver = GMRESSolver(
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
            maximum_iterations=maximum_iterations,
            restart=restart,
        )
        result = solver.solve(
            operator, rhs.astype(self.problem.storage_dtype), self.state.copy()
        )
        auxiliary = result.solution
        flux = self._face_flux(auxiliary, "upwind")
        extraction = self.problem.extraction_rate * auxiliary
        self.candidate_mass[:] = self.candidate_water * auxiliary.astype(np.float64)
        residual_mass = self.mass + dt * (
            self._source - extraction - self._divergence(flux)
        )
        self.candidate_mass[operator.reservoir] = residual_mass[operator.reservoir]
        self.candidate[:] = self._concentration(
            self.candidate_mass, self.candidate_water
        )
        self._pending = True
        return self._transient_metrics(
            self._flux_budget(flux, extraction, dt),
            auxiliary=auxiliary,
            linear_converged=bool(result.converged),
            linear_iterations=int(result.iterations),
            linear_residual=float(result.final_residual),
            limited_faces=0,
        )
