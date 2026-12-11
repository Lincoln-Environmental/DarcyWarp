"""Conservative solute exchange between independently discretised domains.

One backward-Euler system contains the local transport operators and every
surface/subsurface exchange link. A link has one donor concentration and one
mass flux, used with opposite signs in its two cells. Hydraulic transfers are
prescribed accepted volumes; this module does not solve the hydraulic coupling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..backend.precision import PrecisionPolicy
from ..interchange import (
    import_exchange_links,
    import_flow_interval,
    import_transport_grid,
)
from ..linear_solvers import GMRESSolver
from ..mesh.structured3d import StructuredGrid3D
from .flow import FlowInterval, _readonly
from .model import TransportProblem, _field
from .result import TransportBudget
from .solver import _CompensatedSum, _make_budget


@dataclass(frozen=True, slots=True)
class ExchangeLinks:
    """Signed accepted water volumes connecting cells in two named domains.

    Positive volumes go from ``first_domain`` to ``second_domain``. Cell indices
    are flattened in each domain's own ``(z,y,x)`` order. Many fine cells may
    connect to one coarse cell. Preserve separate chronological intervals when
    a link reverses; an optional absolute-volume receipt detects hidden reversal.

    :param first_domain: Name of the first configured domain.
    :param first_cells: Flat integer cells in the first domain.
    :param second_domain: Name of the second configured domain.
    :param second_cells: Matching flat integer cells in the second domain.
    :param volumes: Signed water volumes in m3, positive first to second.
    :param absolute_volumes: Optional actual gross volume for each link.
    :param label: Optional human-readable receipt label.
    """

    first_domain: str
    first_cells: Any
    second_domain: str
    second_cells: Any
    volumes: Any
    absolute_volumes: Any = None
    label: str | None = None

    def __post_init__(self) -> None:
        for name in ("first_domain", "second_domain"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError("Exchange domains must be nonempty names.")
        if self.first_domain == self.second_domain:
            raise ValueError("Exchange links must connect different domains.")
        for name in ("first_cells", "second_cells"):
            values = np.asarray(getattr(self, name))
            if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(
                    "Exchange cell indices must be one-dimensional integers."
                )
            if np.any(values < 0) or np.any(values >= np.iinfo(np.int32).max):
                raise ValueError(
                    "Exchange cell indices must be nonnegative int32 indices."
                )
            values = values.astype(np.int32, copy=True)
            values.flags.writeable = False
            object.__setattr__(self, name, values)
        volumes = _readonly(self.volumes)
        if volumes.ndim != 1 or volumes.shape != self.first_cells.shape:
            raise ValueError(
                "Exchange volumes and cell indices must have matching shapes."
            )
        if self.second_cells.shape != volumes.shape or np.any(~np.isfinite(volumes)):
            raise ValueError(
                "Exchange volumes must be finite and match both cell arrays."
            )
        object.__setattr__(self, "volumes", volumes)
        if self.absolute_volumes is not None:
            absolute = _readonly(self.absolute_volumes)
            if absolute.shape != volumes.shape or np.any(~np.isfinite(absolute)):
                raise ValueError(
                    "Absolute exchange volumes must be finite and match volumes."
                )
            if np.any(absolute < 0.0):
                raise ValueError("Absolute exchange volumes must be nonnegative.")
            object.__setattr__(self, "absolute_volumes", absolute)

    def transport_payload(self) -> dict[str, Any]:
        """Return independent versioned data for native package interchange."""
        from ..interchange import export_transport_payload

        return export_transport_payload(self, "exchange_links")


@dataclass(frozen=True, slots=True)
class CoupledAdvanceReport:
    """Whole-packet outcome; optional link masses follow the input link order."""

    budget: TransportBudget
    accepted_steps: int
    linear_iterations: int
    exchange_forward: float
    exchange_reverse: float
    exchange_masses: tuple[np.ndarray, ...] | None


def _csr(rows: np.ndarray, columns: np.ndarray, values: np.ndarray, size: int) -> tuple:
    """Group sparse entries by row, retaining duplicate coefficients exactly."""
    if values.size >= np.iinfo(np.int32).max:
        raise ValueError("Coupled stencil exceeds the supported int32 range.")
    order = np.argsort(rows, kind="stable")
    counts = np.bincount(rows, minlength=size)
    pointers = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return pointers, columns[order].astype(np.int32), values[order].astype(np.float64)


def _csr_action(
    pointers: np.ndarray, indices: np.ndarray, data: np.ndarray, values: np.ndarray
) -> np.ndarray:
    rows = np.repeat(np.arange(pointers.size - 1), np.diff(pointers))
    return np.bincount(
        rows, weights=data * values[indices], minlength=pointers.size - 1
    )


class AssembledCoupledStep(SimpleNamespace):
    """Integrated shared-face coefficients and the corresponding BE matrix."""

    def divergence(self, flux: np.ndarray) -> np.ndarray:
        return _csr_action(
            self.divergence_indptr, self.divergence_faces, self.divergence_signs, flux
        )


class _CoupledOperator:
    def __init__(self, step: AssembledCoupledStep, policy: PrecisionPolicy) -> None:
        self.step = step
        self.shape = (step.size,)
        self.mesh = SimpleNamespace(active=step.active, shape=self.shape)
        self.precision_policy = policy
        self.storage_dtype = policy.storage_dtype
        self.reduction_dtype = np.dtype(np.float64)
        self.diffusivity = np.ones(self.shape, dtype=self.storage_dtype)
        self.boundary_offset = np.zeros(self.shape, dtype=self.storage_dtype)

    def apply_linear(self, values: np.ndarray) -> np.ndarray:
        return _csr_action(
            self.step.matrix_indptr,
            self.step.matrix_indices,
            self.step.matrix_data,
            values,
        ).astype(self.storage_dtype)

    def effective_rhs(self, source: Any) -> np.ndarray:
        return np.asarray(source, dtype=self.storage_dtype)

    def residual(self, values: Any, source: Any) -> np.ndarray:
        return self.apply_linear(values) - self.effective_rhs(source)

    def diagonal_preconditioner(self) -> np.ndarray:
        inverse = np.zeros(self.shape, dtype=self.storage_dtype)
        valid = self.step.active & (np.abs(self.step.diagonal) > np.finfo(float).tiny)
        inverse[valid] = 1.0 / self.step.diagonal[valid]
        return inverse

    def dot(self, left: Any, right: Any) -> float:
        active = self.step.active
        return float(
            np.dot(
                np.asarray(left, dtype=np.float64)[active],
                np.asarray(right, dtype=np.float64)[active],
            )
        )

    def norm(self, values: Any) -> float:
        return float(np.sqrt(max(self.dot(values, values), 0.0)))


class NumpyCoupledBackend:
    """NumPy reference for the shared-face, multiple-domain implicit solve."""

    def __init__(
        self, size: int, active: np.ndarray, precision_policy: PrecisionPolicy
    ) -> None:
        self.policy = precision_policy
        self.active = active.copy()
        self.state = np.zeros(size, dtype=precision_policy.storage_dtype)
        self.water = np.zeros(size, dtype=np.float64)
        self.mass = np.zeros(size, dtype=np.float64)
        self._pending = False

    def reset(
        self, concentration: np.ndarray, water: np.ndarray, mass: np.ndarray
    ) -> None:
        self.state[:] = concentration
        self.water[:] = water
        self.mass[:] = mass
        self._pending = False

    def checkpoint(self) -> dict[str, np.ndarray]:
        return {
            "concentration": self.state.copy(),
            "water_volume": self.water.copy(),
            "solute_mass": self.mass.copy(),
        }

    def restore(self, checkpoint: dict[str, np.ndarray]) -> None:
        self.reset(
            checkpoint["concentration"],
            checkpoint["water_volume"],
            checkpoint["solute_mass"],
        )

    def snapshot(self) -> dict[str, np.ndarray]:
        result = self.checkpoint()
        result["retained_mass"] = np.where(self.water == 0.0, self.mass, 0.0)
        return result

    def trial(self, step: AssembledCoupledStep, linear_options: dict) -> dict[str, Any]:
        self._pending = False
        rhs = self.mass + step.source_mass - step.divergence(step.face_offset)
        rhs[~step.active | step.reservoir] = 0.0
        operator = _CoupledOperator(step, self.policy)
        result = GMRESSolver(**linear_options).solve(operator, rhs, self.state.copy())
        auxiliary = result.solution
        self.flux = (
            _csr_action(step.face_indptr, step.face_indices, step.face_data, auxiliary)
            + step.face_offset
        )
        extraction = step.extraction_volume * auxiliary
        self.candidate_mass = step.water_end * auxiliary.astype(np.float64)
        residue = self.mass + step.source_mass - extraction - step.divergence(self.flux)
        self.candidate_mass[step.reservoir] = residue[step.reservoir]
        self.candidate = np.zeros_like(self.state)
        wet = step.active & (step.water_end > 0.0)
        self.candidate[wet] = self.candidate_mass[wet] / step.water_end[wet]
        self.candidate_water = step.water_end
        outward = step.boundary_sign * self.flux
        exchange = self.flux[step.exchange_faces] * step.exchange_signs
        active = step.active
        self._pending = True
        return {
            "finite": bool(
                np.all(np.isfinite(auxiliary[active]))
                and np.all(np.isfinite(self.candidate_mass[active]))
            ),
            "minimum": float(
                min(np.min(auxiliary[active]), np.min(self.candidate[active]))
            ),
            "maximum": float(np.max(self.candidate[active])),
            "minimum_mass": float(np.min(self.candidate_mass[active])),
            "mass_before": float(np.sum(self.mass)),
            "mass_after": float(np.sum(self.candidate_mass)),
            "boundary_in": float(np.sum(np.maximum(-outward, 0.0))),
            "boundary_out": float(np.sum(np.maximum(outward, 0.0))),
            "injection": float(np.sum(step.injection_mass)),
            "extraction": float(np.sum(extraction)),
            "loading": float(np.sum(step.loading_mass)),
            "exchange_forward": float(np.sum(np.maximum(exchange, 0.0))),
            "exchange_reverse": float(np.sum(np.maximum(-exchange, 0.0))),
            "linear_converged": bool(result.converged),
            "linear_iterations": int(result.iterations),
            "linear_residual": float(result.final_residual),
        }

    def sample_flux(self, indices: np.ndarray) -> np.ndarray:
        if not self._pending:
            raise RuntimeError(
                "A pending trial is required to sample its exchange mass."
            )
        return self.flux[indices].copy()

    def accept(self) -> None:
        if not self._pending:
            raise RuntimeError("No coupled trial is pending acceptance.")
        self.state[:] = self.candidate
        self.water[:] = self.candidate_water
        self.mass[:] = self.candidate_mass
        self._pending = False


class CoupledTransportSolver:
    """Atomic BE/upwind transport across named orthogonal grids and shared links.

    Local flow packets contain external sources and face transfers only. Their
    storage endpoints include inter-domain exchange. The shared link volumes
    close each domain's hydraulic balance and enter the solute matrix once.
    Every supplied interval is a transaction, including any requested substeps.

    :param grids: Domain names mapped to physical orthogonal grids.
    :param backend: ``numpy`` or ``warp``.
    :param device: Warp device; NumPy uses ``cpu``.
    :param precision_policy: Concentration precision with FP64 reductions.
    :param maximum_time_step: Optional upper bound on transport substep seconds.
    :param linear_relative_tolerance: Initial-residual relative solve tolerance.
    :param linear_absolute_tolerance: Absolute integrated residual tolerance.
    :param linear_maximum_iterations: Maximum Krylov iterations per substep.
    :param linear_restart: Arnoldi restart dimension.
    :param mass_absolute_tolerance: Absolute solute-budget acceptance tolerance.
    :param mass_relative_tolerance: Relative budget tolerance, precision-aware by default.
    :param water_balance_atol: Absolute hydraulic rate defect tolerance, m3/s.
    :param water_balance_rtol: Relative hydraulic defect against gross throughput.
    :param use_cuda_graphs: Capture eligible Warp matvec graphs by default.
    """

    def __init__(
        self,
        grids: Mapping[str, StructuredGrid3D],
        *,
        backend: str = "numpy",
        device: str = "cpu",
        precision_policy: PrecisionPolicy | None = None,
        maximum_time_step: float = np.inf,
        linear_relative_tolerance: float = 1.0e-10,
        linear_absolute_tolerance: float = 1.0e-12,
        linear_maximum_iterations: int = 300,
        linear_restart: int = 30,
        mass_absolute_tolerance: float = 1.0e-12,
        mass_relative_tolerance: float | None = None,
        water_balance_atol: float = 1.0e-12,
        water_balance_rtol: float = 1.0e-10,
        use_cuda_graphs: bool = True,
    ) -> None:
        if not isinstance(grids, Mapping) or not grids:
            raise ValueError("grids must map nonempty domain names to physical grids.")
        self.grids = {name: import_transport_grid(grid) for name, grid in grids.items()}
        self.slices = {}
        size = 0
        for name, grid in self.grids.items():
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(grid, StructuredGrid3D)
            ):
                raise ValueError("Each named domain requires a StructuredGrid3D.")
            if grid.n_active == 0:
                raise ValueError("Each coupled domain requires an active cell.")
            self.slices[name] = slice(size, size + grid.size)
            size += grid.size
        if size >= np.iinfo(np.int32).max:
            raise ValueError("Combined domains exceed the supported int32 range.")
        if backend not in ("numpy", "warp") or (backend == "numpy" and device != "cpu"):
            raise ValueError("Use NumPy on cpu or a supported Warp device.")
        if np.isnan(maximum_time_step) or maximum_time_step <= 0.0:
            raise ValueError("maximum_time_step must be positive.")
        if linear_maximum_iterations < 1 or linear_restart < 2:
            raise ValueError("Require positive iterations and restart >= 2.")
        self.policy = precision_policy or PrecisionPolicy()
        if self.policy.reduction_dtype != np.dtype(np.float64):
            raise ValueError("Coupled inventory transport requires FP64 reductions.")
        if mass_relative_tolerance is None:
            mass_relative_tolerance = max(
                128.0 * np.finfo(self.policy.storage_dtype).eps,
                10.0 * linear_relative_tolerance,
            )
        for name, value in (
            ("linear_relative_tolerance", linear_relative_tolerance),
            ("linear_absolute_tolerance", linear_absolute_tolerance),
            ("mass_absolute_tolerance", mass_absolute_tolerance),
            ("mass_relative_tolerance", mass_relative_tolerance),
            ("water_balance_atol", water_balance_atol),
            ("water_balance_rtol", water_balance_rtol),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
            setattr(self, name, float(value))
        self.size = size
        self.active = np.concatenate(
            [grid.active.reshape(-1) for grid in self.grids.values()]
        )
        self.backend_name = backend
        self.device = device
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.maximum_time_step = float(maximum_time_step)
        self.linear_options = dict(
            relative_tolerance=float(linear_relative_tolerance),
            absolute_tolerance=float(linear_absolute_tolerance),
            maximum_iterations=int(linear_maximum_iterations),
            restart=int(linear_restart),
        )
        self.backend = None
        self.current_time = 0.0
        self.accepted_steps = 0
        self.linear_iterations = 0
        self.last_budget = None
        self.last_report = None

    def _mapping(self, values: Mapping, name: str) -> None:
        if not isinstance(values, Mapping) or set(values) != set(self.grids):
            raise ValueError(
                f"{name} must contain exactly the configured domain names."
            )

    def reset(
        self,
        concentrations: Mapping,
        *,
        water_volumes: Mapping,
        retained_masses: Mapping | None = None,
        start_time: float = 0.0,
    ) -> None:
        """Set physical water and solute inventories for every domain.

        :param concentrations: Initial dissolved concentrations by domain.
        :param water_volumes: Initial physical water volumes in m3 by domain.
        :param retained_masses: Optional solute in initially dry cells by domain.
        :param start_time: Initial finite physical clock time in seconds.
        """
        self._mapping(concentrations, "concentrations")
        self._mapping(water_volumes, "water_volumes")
        if retained_masses is None:
            retained_masses = dict.fromkeys(self.grids, 0.0)
        self._mapping(retained_masses, "retained_masses")
        if not np.isfinite(start_time):
            raise ValueError("start_time must be finite.")
        waters, masses, fields = [], [], []
        for name, grid in self.grids.items():
            problem = TransportProblem(
                grid,
                water_volumes[name],
                0.0,
                0.0,
                0.0,
                allow_dry=True,
                precision_policy=self.policy,
            )
            field = _field(concentrations[name], grid.shape, "concentration").reshape(
                -1
            )
            field = field.astype(self.policy.storage_dtype)
            if np.any(~np.isfinite(field)):
                raise ValueError(
                    "Concentration overflows the selected storage precision."
                )
            retained = _field(
                retained_masses[name], grid.shape, "retained_mass"
            ).reshape(-1)
            permitted = problem.active & (problem.water_volume == 0.0)
            if np.any(retained[~permitted] != 0.0):
                raise ValueError(
                    "Retained mass is allowed only in active initially dry cells."
                )
            field[~problem.active] = 0.0
            mass = problem.water_volume * field.astype(np.float64) + retained
            field[problem.water_volume == 0.0] = 0.0
            waters.append(problem.water_volume)
            masses.append(mass)
            fields.append(field)
        water, mass, concentration = (
            np.concatenate(waters),
            np.concatenate(masses),
            np.concatenate(fields),
        )
        if np.any(~np.isfinite(mass)) or not np.isfinite(np.sum(mass)):
            raise ValueError("Initial solute inventory must be finite.")
        if self.backend_name == "numpy":
            backend = NumpyCoupledBackend(self.size, self.active, self.policy)
        else:
            from .warp_coupled import WarpCoupledBackend

            backend = WarpCoupledBackend(
                self.size, self.active, self.policy, self.device, self.use_cuda_graphs
            )
        backend.reset(concentration, water, mass)
        self.backend = backend
        self._water = water.copy()
        self._initial_mass = float(np.sum(mass))
        self._scale = max(float(np.max(concentration)), np.finfo(float).tiny)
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
            self._initial_mass, self._initial_mass, dict.fromkeys(self._ledger, 0.0)
        )
        self.current_time = float(start_time)
        self.accepted_steps = 0
        self.linear_iterations = 0
        self.last_report = None

    def _require_state(self) -> None:
        if self.backend is None:
            raise RuntimeError("reset must initialise the coupled transport session.")

    @property
    def water_volumes(self) -> dict[str, np.ndarray]:
        """Return the accepted physical water volumes by domain."""
        self._require_state()
        return {
            name: self._water[self.slices[name]].reshape(grid.shape).copy()
            for name, grid in self.grids.items()
        }

    def snapshot(self) -> dict[str, dict[str, np.ndarray]]:
        """Explicitly copy all domain fields to the host."""
        self._require_state()
        fields = self.backend.snapshot()
        return {
            name: {
                key: value[self.slices[name]].reshape(grid.shape).copy()
                for key, value in fields.items()
            }
            for name, grid in self.grids.items()
        }

    def checkpoint(self) -> dict:
        """Capture the entire coupled transaction, including its cumulative ledger."""
        self._require_state()
        return dict(
            owner=id(self),
            backend_owner=id(self.backend),
            backend=self.backend.checkpoint(),
            water=self._water.copy(),
            time=self.current_time,
            scale=self._scale,
            counts=(self.accepted_steps, self.linear_iterations),
            budget=self.last_budget,
            report=self.last_report,
            ledger={
                key: (value.total, value.compensation)
                for key, value in self._ledger.items()
            },
        )

    def restore(self, checkpoint: dict) -> None:
        """Restore one checkpoint from this same session without reconstructing mass.

        :param checkpoint: Opaque result of this session's ``checkpoint()``.
        """
        self._require_state()
        if checkpoint["owner"] != id(self) or checkpoint["backend_owner"] != id(
            self.backend
        ):
            raise ValueError("Checkpoint belongs to a different coupled session.")
        self.backend.restore(checkpoint["backend"])
        self._water = checkpoint["water"].copy()
        self.current_time = checkpoint["time"]
        self._scale = checkpoint["scale"]
        self.accepted_steps, self.linear_iterations = checkpoint["counts"]
        self.last_budget = checkpoint["budget"]
        self.last_report = checkpoint["report"]
        for key, (total, compensation) in checkpoint["ledger"].items():
            self._ledger[key].total, self._ledger[key].compensation = (
                total,
                compensation,
            )

    def _prepare(self, intervals: Mapping, exchanges: Sequence[ExchangeLinks]) -> tuple:
        self._mapping(intervals, "intervals")
        first = next(iter(intervals.values()))
        if not isinstance(first, FlowInterval):
            raise TypeError("Each domain requires a FlowInterval.")
        start, end = first.start_time, first.end_time
        if start != self.current_time:
            raise ValueError("Coupled interval must start at the accepted time.")
        incoming, outgoing = np.zeros(self.size), np.zeros(self.size)
        donors, receivers, volumes, signs = [], [], [], []
        seen = {}
        for links in exchanges:
            if not isinstance(links, ExchangeLinks):
                raise TypeError("exchanges must contain ExchangeLinks.")
            if (
                links.first_domain not in self.grids
                or links.second_domain not in self.grids
            ):
                raise ValueError("Exchange names an unknown domain.")
            for name, cells in (
                (links.first_domain, links.first_cells),
                (links.second_domain, links.second_cells),
            ):
                grid = self.grids[name]
                if np.any(cells >= grid.size) or np.any(
                    ~grid.active.reshape(-1)[cells]
                ):
                    raise ValueError(
                        "Exchange cells must be active and within their grid."
                    )
            if links.absolute_volumes is not None:
                tolerance = self.water_balance_atol * (
                    end - start
                ) + self.water_balance_rtol * np.maximum(
                    links.absolute_volumes, np.abs(links.volumes)
                )
                if np.any(
                    np.abs(links.absolute_volumes - np.abs(links.volumes)) > tolerance
                ):
                    raise ValueError(
                        "Unresolved exchange reversal: provide chronological intervals."
                    )
            a = links.first_cells + self.slices[links.first_domain].start
            b = links.second_cells + self.slices[links.second_domain].start
            donor = np.where(links.volumes >= 0.0, a, b)
            receiver = np.where(links.volumes >= 0.0, b, a)
            for left, right, volume in zip(donor, receiver, links.volumes):
                if volume == 0.0:
                    continue
                pair = (min(int(left), int(right)), max(int(left), int(right)))
                direction = int(left) == pair[0]
                if pair in seen and seen[pair] != direction:
                    raise ValueError(
                        "Opposite transfers on one link require chronological intervals."
                    )
                seen[pair] = direction
            magnitude = np.abs(links.volumes)
            np.add.at(outgoing, donor, magnitude)
            np.add.at(incoming, receiver, magnitude)
            donors.append(donor)
            receivers.append(receiver)
            volumes.append(magnitude)
            signs.append(np.where(links.volumes >= 0.0, 1.0, -1.0))
        prepared, external = {}, {}
        for name, grid in self.grids.items():
            packet = intervals[name]
            if not isinstance(packet, FlowInterval):
                raise TypeError("Each domain requires a FlowInterval.")
            if packet.start_time != start or packet.end_time != end:
                raise ValueError(
                    "All coupled intervals must share their start and end times."
                )
            fields = {
                key: _field(getattr(packet, key), grid.shape, key).reshape(-1)
                for key in (
                    "injection_volume",
                    "injection_concentration",
                    "extraction_volume",
                    "mass_loading",
                )
            }
            selection = self.slices[name]
            augmented = replace(
                packet,
                injection_volume=(
                    fields["injection_volume"] + incoming[selection]
                ).reshape(grid.shape),
                extraction_volume=(
                    fields["extraction_volume"] + outgoing[selection]
                ).reshape(grid.shape),
            )
            prepared[name] = augmented.prepare(
                grid, self.policy, self.water_balance_atol, self.water_balance_rtol
            )
            if not np.array_equal(prepared[name].water_start, self._water[selection]):
                raise ValueError(
                    "Interval start water differs from accepted physical water."
                )
            external[name] = fields
        empty_i, empty_f = np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
        connection = (
            np.concatenate(donors).astype(np.int32) if donors else empty_i,
            np.concatenate(receivers).astype(np.int32) if receivers else empty_i,
            np.concatenate(volumes) if volumes else empty_f,
            np.concatenate(signs) if signs else empty_f,
        )
        return prepared, external, connection, end

    def _assemble(
        self,
        prepared: dict,
        external: dict,
        connections: tuple,
        start: float,
        end: float,
    ) -> AssembledCoupledStep:
        face_rows, face_columns, face_values = [], [], []
        lefts, rights, offsets, waters, injections, extractions, loadings = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        count = 0
        for name in self.grids:
            packet = prepared[name]
            problem = packet.problem_at(end)
            cell_offset = self.slices[name].start
            duration = end - start
            fraction = duration / packet.duration
            local_rows = np.repeat(
                np.arange(problem.n_faces), np.diff(problem.dispersion_indptr)
            )
            donor = np.where(problem.face_flow >= 0.0, problem.left, problem.right)
            internal = donor >= 0
            face_rows.extend((local_rows + count, np.flatnonzero(internal) + count))
            face_columns.extend(
                (
                    problem.dispersion_indices + cell_offset,
                    donor[internal] + cell_offset,
                )
            )
            face_values.extend(
                (
                    duration * problem.dispersion_data,
                    duration * problem.face_flow[internal],
                )
            )
            affine = duration * problem.dispersion_offset.copy()
            affine[~internal] += (
                duration * problem.face_flow[~internal] * problem.inflow[~internal]
            )
            offsets.append(affine)
            lefts.append(np.where(problem.left >= 0, problem.left + cell_offset, -1))
            rights.append(np.where(problem.right >= 0, problem.right + cell_offset, -1))
            waters.append(problem.water_volume)
            fields = external[name]
            injections.append(
                fraction
                * fields["injection_volume"]
                * fields["injection_concentration"]
            )
            extractions.append(fraction * fields["extraction_volume"])
            loadings.append(fraction * fields["mass_loading"])
            count += problem.n_faces
        donor, receiver, volume, exchange_signs = connections
        packet = next(iter(prepared.values()))
        exchange_faces = np.arange(count, count + volume.size, dtype=np.int32)
        face_rows.append(exchange_faces)
        face_columns.append(donor)
        face_values.append(volume * ((end - start) / packet.duration))
        lefts.append(donor)
        rights.append(receiver)
        offsets.append(np.zeros(volume.size))
        count += volume.size
        if count >= np.iinfo(np.int32).max:
            raise ValueError("Combined faces exceed the supported int32 range.")
        rows, columns, values = (
            np.concatenate(face_rows),
            np.concatenate(face_columns),
            np.concatenate(face_values),
        )
        nonzero = values != 0.0
        pointers, columns, values = _csr(
            rows[nonzero], columns[nonzero], values[nonzero], count
        )
        rows = np.repeat(np.arange(count), np.diff(pointers))
        left, right = (
            np.concatenate(lefts).astype(np.int32),
            np.concatenate(rights).astype(np.int32),
        )
        incident_cells = np.concatenate((left[left >= 0], right[right >= 0]))
        incident_faces = np.concatenate(
            (np.flatnonzero(left >= 0), np.flatnonzero(right >= 0))
        )
        incident_signs = np.concatenate(
            (
                np.ones(np.count_nonzero(left >= 0)),
                -np.ones(np.count_nonzero(right >= 0)),
            )
        )
        divptr, divfaces, divsigns = _csr(
            incident_cells, incident_faces, incident_signs, self.size
        )
        boundary = np.zeros(count)
        boundary[left < 0] = -1.0
        boundary[right < 0] = 1.0
        water, extraction = np.concatenate(waters), np.concatenate(extractions)
        valid_l, valid_r = left[rows] >= 0, right[rows] >= 0
        matrix_rows = np.concatenate(
            (left[rows[valid_l]], right[rows[valid_r]], np.arange(self.size))
        )
        matrix_columns = np.concatenate(
            (columns[valid_l], columns[valid_r], np.arange(self.size))
        )
        matrix_values = np.concatenate(
            (values[valid_l], -values[valid_r], water + extraction)
        )
        same = matrix_rows == matrix_columns
        diagonal = np.bincount(
            matrix_rows[same], weights=matrix_values[same], minlength=self.size
        )
        reservoir = self.active & (water == 0.0) & (diagonal == 0.0)
        fixed = ~self.active | reservoir
        keep = ~fixed[matrix_rows] & (matrix_values != 0.0)
        matrix_rows = np.concatenate((matrix_rows[keep], np.flatnonzero(fixed)))
        matrix_columns = np.concatenate((matrix_columns[keep], np.flatnonzero(fixed)))
        matrix_values = np.concatenate(
            (matrix_values[keep], np.ones(np.count_nonzero(fixed)))
        )
        diagonal[fixed] = 1.0
        matptr, matindices, matdata = _csr(
            matrix_rows, matrix_columns, matrix_values, self.size
        )
        injection, loading = np.concatenate(injections), np.concatenate(loadings)
        return AssembledCoupledStep(
            size=self.size,
            active=self.active,
            water_end=water,
            source_mass=injection + loading,
            extraction_volume=extraction,
            injection_mass=injection,
            loading_mass=loading,
            matrix_indptr=matptr,
            matrix_indices=matindices,
            matrix_data=matdata,
            diagonal=diagonal,
            reservoir=reservoir,
            face_indptr=pointers,
            face_indices=columns,
            face_data=values,
            face_offset=np.concatenate(offsets),
            left=left,
            right=right,
            boundary_sign=boundary,
            divergence_indptr=divptr,
            divergence_faces=divfaces,
            divergence_signs=divsigns,
            exchange_faces=exchange_faces,
            exchange_signs=exchange_signs,
        )

    def _check_trial(self, metrics: dict, water: np.ndarray) -> None:
        scalars = (
            "minimum",
            "maximum",
            "minimum_mass",
            "mass_before",
            "mass_after",
            "exchange_forward",
            "exchange_reverse",
            *self._ledger,
        )
        if not metrics["finite"] or any(
            not np.isfinite(metrics[key]) for key in scalars
        ):
            raise RuntimeError(
                "Coupled trial has non-finite concentration or mass accounts."
            )
        if not metrics["linear_converged"]:
            raise RuntimeError(
                f"Coupled linear solve did not converge: residual {metrics['linear_residual']:.6g}."
            )
        epsilon = np.finfo(self.policy.storage_dtype).eps
        scale_c = max(self._scale, abs(metrics["maximum"]))
        if metrics["minimum"] < -64.0 * epsilon * scale_c:
            raise RuntimeError("Coupled trial produced negative concentration.")
        if metrics["minimum_mass"] < -64.0 * epsilon * max(
            scale_c * np.max(water), np.finfo(float).tiny
        ):
            raise RuntimeError("Coupled trial produced negative solute inventory.")
        local = {key: float(metrics[key]) for key in self._ledger}
        cumulative = {
            key: math.fsum((value.total, local[key]))
            for key, value in self._ledger.items()
        }
        for initial, transfers in (
            (metrics["mass_before"], local),
            (self._initial_mass, cumulative),
        ):
            budget = _make_budget(initial, metrics["mass_after"], transfers)
            scale = max(
                abs(initial),
                abs(metrics["mass_after"]),
                math.fsum(abs(v) for v in transfers.values()),
            )
            if (
                abs(budget.mass_error)
                > self.mass_absolute_tolerance + self.mass_relative_tolerance * scale
            ):
                raise RuntimeError(
                    f"Coupled mass defect {budget.mass_error:.6g} exceeds acceptance tolerance."
                )

    def advance(
        self,
        intervals: Mapping[str, FlowInterval],
        exchanges: Sequence[ExchangeLinks] = (),
        *,
        record_exchange: bool = False,
    ) -> CoupledAdvanceReport:
        """Advance one chronological coupled interval, restoring all state on failure.

        ``record_exchange=True`` explicitly copies signed per-link mass receipts.
        Otherwise only scalar diagnostics leave a Warp execution device.

        :param intervals: External-only flow packets for every domain.
        :param exchanges: Chronological inter-domain water-volume links.
        :param record_exchange: Return explicit signed mass receipts per link.
        """
        self._require_state()
        self._mapping(intervals, "intervals")
        intervals = {
            name: import_flow_interval(packet) for name, packet in intervals.items()
        }
        exchanges = tuple(import_exchange_links(links) for links in exchanges)
        prepared, external, connections, final_time = self._prepare(
            intervals, exchanges
        )
        checkpoint = self.checkpoint()
        initial_count, initial_iterations = self.accepted_steps, self.linear_iterations
        forward, reverse = _CompensatedSum(), _CompensatedSum()
        receipts = np.zeros(connections[2].size) if record_exchange else None
        try:
            while self.current_time < final_time:
                end = min(final_time, self.current_time + self.maximum_time_step)
                if end <= self.current_time:
                    raise RuntimeError(
                        "Coupled timestep is below representable clock resolution."
                    )
                step = self._assemble(
                    prepared, external, connections, self.current_time, end
                )
                metrics = self.backend.trial(step, self.linear_options)
                self._check_trial(metrics, step.water_end)
                if receipts is not None:
                    receipts += (
                        self.backend.sample_flux(step.exchange_faces)
                        * step.exchange_signs
                    )
                self.backend.accept()
                self._water = step.water_end.copy()
                self.current_time = end
                self.accepted_steps += 1
                self.linear_iterations += metrics["linear_iterations"]
                self._scale = max(self._scale, metrics["maximum"])
                for key, accumulator in self._ledger.items():
                    accumulator.add(float(metrics[key]))
                forward.add(metrics["exchange_forward"])
                reverse.add(metrics["exchange_reverse"])
                self.last_budget = _make_budget(
                    self._initial_mass,
                    metrics["mass_after"],
                    {key: value.total for key, value in self._ledger.items()},
                )
            grouped = None
            if receipts is not None:
                stops = np.cumsum([links.volumes.size for links in exchanges])
                grouped = (
                    tuple(
                        _readonly(values) for values in np.split(receipts, stops[:-1])
                    )
                    if exchanges
                    else ()
                )
            report = CoupledAdvanceReport(
                self.last_budget,
                self.accepted_steps - initial_count,
                self.linear_iterations - initial_iterations,
                forward.total,
                reverse.total,
                grouped,
            )
            self.last_report = report
            return report
        except BaseException:
            self.restore(checkpoint)
            raise
