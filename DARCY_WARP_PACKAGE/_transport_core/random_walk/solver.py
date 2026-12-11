"""Atomic forward mass-carrying random walks on accepted hydraulic intervals."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..mesh.structured3d import StructuredGrid3D
from ..particles.geometry import (
    LayeredParticleGrid,
    ParticleCellGeometry,
    particle_geometry,
)
from ..particles.tracking import ParticleTracker
from ..transport.flow import FlowInterval
from ..transport.model import _field
from ..transport.solver import _CompensatedSum, _make_budget
from .cpu_backend import NumpyRandomWalkBackend
from .dispersion import prepare_dispersion
from .flow import RandomWalkFlowInterval, _PreparedRandomWalkFlowInterval
from .model import (
    INT32_FIELDS,
    INT64_FIELDS,
    STATE_FIELDS,
    RandomWalkAdvanceReport,
    RandomWalkResult,
    RandomWalkSnapshot,
    WalkPacket,
)
from .rng import uniform

SIDES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def _integer(value, name, minimum=1):
    if (
        isinstance(value, (bool, np.bool_))
        or int(value) != value
        or not minimum <= value <= np.iinfo(np.int32).max
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, int32 maximum].")
    return int(value)


class RandomWalkTransportSolver:
    """Conservative advection plus Metropolised random-walk dispersion.

    Each particle carries physical solute mass. Diffusion uses the prescribed
    physical water capacity as its reversible density, preserving uniform
    aqueous concentration in expectation even at discontinuous soil layers.
    Dynamics have finite-step error; timestep refinement remains necessary.

    :param grid: Physical structured or layer-following particle geometry, copied on construction.
    :param backend: ``numpy`` or ``warp``.
    :param device: Warp device; NumPy requires ``cpu``.
    :param maximum_time_step: Positive finite upper stochastic timestep, seconds.
    :param diffusion_cfl: Maximum diffusive RMS step divided by smallest cell width.
    :param advection_cfl: Hydraulic throughput fraction used for the step cap.
    :param seed: Nonnegative integer random seed within int32 range.
    :param particles_per_source: Stratified weighted births per source cell/face/interval.
    :param max_particles: Maximum total parcels, including exported parcels.
    :param max_crossings: Per-particle geometric traversal limit per stochastic step.
    :param boundary_modes: Physical side mapping to ``reflect`` or ``absorb`` for diffusion.
    :param use_cuda_graphs: Enable reusable graph launches on CUDA.
    :param mass_absolute_tolerance: Absolute cumulative mass-error bound, kg.
    :param mass_relative_tolerance: Relative cumulative mass-error bound.
    :param water_balance_atol: Absolute hydraulic rate tolerance, m3/s.
    :param water_balance_rtol: Relative hydraulic tolerance.
    """

    def __init__(
        self,
        grid,
        *,
        backend="numpy",
        device="cpu",
        maximum_time_step=1.0,
        diffusion_cfl=0.25,
        advection_cfl=0.5,
        seed=0,
        particles_per_source=16,
        max_particles=1_000_000,
        max_crossings=10000,
        boundary_modes=None,
        use_cuda_graphs=True,
        mass_absolute_tolerance=1e-12,
        mass_relative_tolerance=1e-11,
        water_balance_atol=1e-12,
        water_balance_rtol=1e-10,
    ):
        self._geometry = ParticleTracker(
            grid,
            water_balance_atol=water_balance_atol,
            water_balance_rtol=water_balance_rtol,
        )
        self.grid = self._geometry.grid
        logical_faces = (
            np.arange(self.grid.nz + 1, dtype=np.float64)
            if isinstance(self.grid, LayeredParticleGrid)
            else self.grid.z_faces
        )
        self._logical_grid = StructuredGrid3D(
            self.grid.nx,
            self.grid.ny,
            self.grid.nz,
            x_faces=self.grid.x_faces,
            y_faces=self.grid.y_faces,
            z_faces=logical_faces,
            active=self.grid.active,
        )
        self._logical_lower, self._logical_width, _ = particle_geometry(
            self._logical_grid
        )
        self._physical_lower = self._geometry._lower.copy()
        self._physical_width = self._geometry._width.copy()
        if backend not in ("numpy", "warp") or (
            backend == "numpy" and str(device) != "cpu"
        ):
            raise ValueError("Choose numpy/cpu or an available Warp device.")
        for name, value in (
            ("maximum_time_step", maximum_time_step),
            ("diffusion_cfl", diffusion_cfl),
            ("advection_cfl", advection_cfl),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and strictly positive.")
        for name, value in (
            ("mass_absolute_tolerance", mass_absolute_tolerance),
            ("mass_relative_tolerance", mass_relative_tolerance),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        self.backend_name, self.device = backend, str(device)
        self.maximum_time_step = float(maximum_time_step)
        self.diffusion_cfl, self.advection_cfl = (
            float(diffusion_cfl),
            float(advection_cfl),
        )
        self.seed = _integer(seed, "seed", 0)
        self.particles_per_source = _integer(
            particles_per_source, "particles_per_source"
        )
        self.max_particles = _integer(max_particles, "max_particles")
        self.max_crossings = _integer(max_crossings, "max_crossings")
        self.boundary_modes = np.zeros(6, dtype=np.int32)
        for side, mode in (boundary_modes or {}).items():
            if side not in SIDES or mode not in ("reflect", "absorb"):
                raise ValueError(
                    "boundary_modes maps physical sides to reflect or absorb."
                )
            self.boundary_modes[SIDES.index(side)] = int(mode == "absorb")
        self.mass_absolute_tolerance = float(mass_absolute_tolerance)
        self.mass_relative_tolerance = float(mass_relative_tolerance)
        self.water_balance_atol, self.water_balance_rtol = (
            water_balance_atol,
            water_balance_rtol,
        )
        self.use_cuda_graphs = bool(use_cuda_graphs)
        if backend == "numpy":
            self._backend = NumpyRandomWalkBackend(self._logical_grid)
        else:
            from .warp_backend import WarpRandomWalkBackend

            self._backend = WarpRandomWalkBackend(
                self._logical_grid, device=device, use_cuda_graphs=use_cuda_graphs
            )
        self._identity = object()
        self.current_time = None
        self._water = None
        self._next_id = 0
        self.accepted_steps = 0
        self.last_budget = None
        self.last_report = None

    @property
    def water_volume(self):
        """Copy the accepted physical water volume."""
        self._require_state()
        return self._water.reshape(self.grid.shape).copy()

    def _require_state(self):
        if self.current_time is None:
            raise RuntimeError(
                "reset() must initialise the mass-carrying particle solver."
            )

    def _cells(self, positions, cell_indices=None):
        cells = self._geometry._release_cells(positions, cell_indices)
        if np.any(~self.grid.active.reshape(-1)[cells]):
            raise ValueError("Particles cannot be released in inactive cells.")
        return cells

    def _mapping(self, geometry):
        if geometry is None:
            return self._geometry._lower.copy(), self._geometry._width.copy()
        if not isinstance(geometry, ParticleCellGeometry):
            raise TypeError("geometry must be ParticleCellGeometry.")
        return geometry.prepare(self.grid)

    def _to_logical(self, points, cells, lower, width):
        if np.any(points < lower[cells]) or np.any(
            points > lower[cells] + width[cells]
        ):
            raise ValueError(
                "Release positions lie outside their supplied saturated geometry."
            )
        if np.array_equal(lower, self._logical_lower) and np.array_equal(
            width, self._logical_width
        ):
            return points.copy()
        fractions = np.full(points.shape, 0.5, dtype=np.float64)
        np.divide(
            points - lower[cells], width[cells], out=fractions, where=width[cells] > 0
        )
        return self._logical_lower[cells] + self._logical_width[cells] * fractions

    def _to_physical(self, points, cells, lower, width):
        if np.array_equal(lower, self._logical_lower) and np.array_equal(
            width, self._logical_width
        ):
            return points.copy()
        fractions = (points - self._logical_lower[cells]) / self._logical_width[cells]
        return lower[cells] + width[cells] * fractions

    def _state(
        self,
        positions,
        masses,
        births,
        source_ids,
        cells,
        ids,
        water,
        logical_positions,
    ):
        count = len(masses)
        state = {}
        for name in STATE_FIELDS:
            dtype = np.float64
            if name in INT32_FIELDS:
                dtype = np.int32
            elif name in INT64_FIELDS:
                dtype = np.int64
            state[name] = np.zeros(
                (count, 3) if name in ("positions", "logical_positions") else count,
                dtype=dtype,
            )
        state.update(
            positions=positions.copy(),
            logical_positions=logical_positions.copy(),
            masses=masses.copy(),
            cells=cells.copy(),
            release_times=births.copy(),
            activation_times=births.copy(),
            times=births.copy(),
            source_ids=source_ids.copy(),
            particle_ids=ids.copy(),
        )
        state["status"] = np.where(water[cells] > 0, 0, 2).astype(np.int32)
        state["exit_faces"][:] = -1
        return state

    def reset(
        self,
        positions,
        masses,
        *,
        water_volume,
        start_time=0.0,
        source_ids=None,
        retained_mass=0.0,
        geometry=None,
        cell_indices=None,
    ):
        """Start a physical mass-parcel session.

        :param positions: Release positions shaped (n,3), metres.
        :param masses: Nonnegative particle masses, kg, scalar or (n,).
        :param water_volume: Physical cell water volumes, m3.
        :param start_time: Finite release time, seconds.
        :param source_ids: Optional integer source labels, shape (n,).
        :param retained_mass: Additional kg per initially dry cell.
        :param geometry: Actual saturated bounds at release; defaults to full cell bounds.
        :param cell_indices: Optional explicit flat cell ownership at faces or overlapping layers.
        """
        if not np.isfinite(start_time):
            raise ValueError("start_time must be finite.")
        water = _field(water_volume, self.grid.shape, "water_volume").reshape(-1)
        active = self.grid.active.reshape(-1)
        if np.any(water[~active] != 0):
            raise ValueError("Water volume must vanish in inactive cells.")
        points = np.asarray(positions, dtype=np.float64)
        if points.size == 0:
            points = points.reshape(0, 3)
        if points.ndim != 2 or points.shape[1] != 3 or np.any(~np.isfinite(points)):
            raise ValueError("positions must be finite and shaped (n,3).")
        count = len(points)
        amounts = np.broadcast_to(np.asarray(masses, dtype=np.float64), (count,)).copy()
        if np.any(~np.isfinite(amounts)) or np.any(amounts < 0):
            raise ValueError("masses must be finite and nonnegative.")
        physical_lower, physical_width = self._mapping(geometry)
        if np.any((water > 0) & (physical_width[:, 2] == 0)):
            raise ValueError(
                "Positive mobile water requires positive saturated thickness."
            )
        cells = self._cells(points, cell_indices)
        labels = (
            np.zeros(count, dtype=np.int64)
            if source_ids is None
            else np.asarray(source_ids)
        )
        if labels.shape != (count,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("source_ids must be an integer array shaped (n,).")
        labels = labels.astype(np.int64)
        residue = _field(retained_mass, self.grid.shape, "retained_mass").reshape(-1)
        if np.any(residue[~(active & (water == 0))] != 0):
            raise ValueError(
                "retained_mass is allowed only in active initially dry cells."
            )
        dry_cells = np.flatnonzero(residue > 0)
        if len(dry_cells):
            extra_points = physical_lower[dry_cells] + 0.5 * physical_width[dry_cells]
            points = np.concatenate((points, extra_points))
            cells = np.concatenate((cells, dry_cells.astype(np.int32)))
            amounts = np.concatenate((amounts, residue[dry_cells]))
            labels = np.concatenate(
                (labels, np.full(len(dry_cells), -1, dtype=np.int64))
            )
        if len(amounts) > self.max_particles:
            raise ValueError("Initial parcels exceed max_particles.")
        initial_mass = math.fsum(amounts)
        if not np.isfinite(initial_mass):
            raise ValueError("Initial total mass is not finite.")
        ids = np.arange(len(amounts), dtype=np.int64)
        births = np.full(len(amounts), float(start_time))
        logical = self._to_logical(points, cells, physical_lower, physical_width)
        state = self._state(points, amounts, births, labels, cells, ids, water, logical)
        previous = self.checkpoint() if self.current_time is not None else None
        try:
            self._backend.reset(state)
        except BaseException:
            if previous is not None:
                self.restore(previous)
            raise
        self._identity = object()
        self.current_time = float(start_time)
        self._water = water.copy()
        self._physical_lower = physical_lower.copy()
        self._physical_width = physical_width.copy()
        self._next_id = len(amounts)
        self._initial_mass = initial_mass
        self._external = {
            name: _CompensatedSum() for name in ("boundary_in", "injection", "loading")
        }
        self.accepted_steps = 0
        self.last_report = None
        self.last_budget = _make_budget(
            initial_mass,
            initial_mass,
            dict(
                boundary_in=0.0,
                boundary_out=0.0,
                injection=0.0,
                extraction=0.0,
                loading=0.0,
            ),
        )

    def reset_concentration(
        self,
        concentration,
        *,
        water_volume,
        particles_per_cell=16,
        start_time=0.0,
        retained_mass=0.0,
        geometry=None,
    ):
        """Seed a cell concentration with uniform within-cell mass parcels.

        :param concentration: Initial aqueous concentration, kg/m3.
        :param water_volume: Physical cell water volume, m3.
        :param particles_per_cell: Equal-weight parcels in each populated cell.
        :param start_time: Initial time, seconds.
        :param retained_mass: Additional kg per initially dry active cell.
        :param geometry: Physical saturated bounds used for concentration seeding.
        """
        number = _integer(particles_per_cell, "particles_per_cell")
        water = _field(water_volume, self.grid.shape, "water_volume").reshape(-1)
        concentration = _field(concentration, self.grid.shape, "concentration").reshape(
            -1
        )
        amounts = water * concentration
        amounts[~self.grid.active.reshape(-1)] = 0.0
        cells = np.repeat(np.flatnonzero(amounts > 0), number)
        if len(cells) > self.max_particles:
            raise ValueError("Initial concentration seeding exceeds max_particles.")
        points = np.empty((len(cells), 3))
        masses = np.empty(len(cells))
        lower, width = self._mapping(geometry)
        for index, cell in enumerate(cells):
            for axis in range(3):
                points[index, axis] = lower[cell, axis] + width[cell, axis] * uniform(
                    self.seed, index, 0, 10 + axis
                )
            masses[index] = amounts[cell] / number
            if index % number == number - 1:
                masses[index] = amounts[cell] - (number - 1) * (amounts[cell] / number)
        self.reset(
            points,
            masses,
            water_volume=water.reshape(self.grid.shape),
            start_time=start_time,
            source_ids=cells.astype(np.int64),
            retained_mass=retained_mass,
            geometry=geometry,
            cell_indices=cells,
        )

    def snapshot(self):
        """Copy accepted particles and reconstruct C from mobile mass / physical W."""
        self._require_state()
        state = self._backend.snapshot()
        fields = {}
        for name, status in (("mobile_mass", 0), ("retained_mass", 2)):
            selected = state["status"] == status
            fields[name] = np.bincount(
                state["cells"][selected],
                weights=state["masses"][selected],
                minlength=self.grid.size,
            ).reshape(self.grid.shape)
        water = self.water_volume
        concentration = np.zeros(self.grid.shape)
        np.divide(fields["mobile_mass"], water, out=concentration, where=water > 0)
        return RandomWalkSnapshot(
            time=self.current_time,
            **state,
            water_volume=water,
            concentration=concentration,
            **fields,
        )

    def checkpoint(self):
        """Capture same-session accepted state, IDs, clock, ledgers and random step."""
        self._require_state()
        return dict(
            owner=self._identity,
            backend=self._backend.checkpoint(),
            water=self._water.copy(),
            physical_lower=self._physical_lower.copy(),
            physical_width=self._physical_width.copy(),
            time=self.current_time,
            next_id=self._next_id,
            initial_mass=self._initial_mass,
            external={
                name: (value.total, value.compensation)
                for name, value in self._external.items()
            },
            steps=self.accepted_steps,
            budget=self.last_budget,
            report=self.last_report,
        )

    def restore(self, checkpoint):
        """Restore every accepted field of this session.

        :param checkpoint: In-memory checkpoint from this solver after its last reset.
        """
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("owner") is not self._identity
        ):
            raise ValueError("Checkpoint belongs to another random-walk session.")
        self._backend.restore(checkpoint["backend"])
        self._water = checkpoint["water"].copy()
        self._physical_lower = checkpoint["physical_lower"].copy()
        self._physical_width = checkpoint["physical_width"].copy()
        self.current_time, self._next_id = checkpoint["time"], checkpoint["next_id"]
        self._initial_mass = checkpoint["initial_mass"]
        for name, (total, compensation) in checkpoint["external"].items():
            self._external[name].total = total
            self._external[name].compensation = compensation
        self.accepted_steps = checkpoint["steps"]
        self.last_budget, self.last_report = checkpoint["budget"], checkpoint["report"]

    def _sources(self, prepared, packet):
        groups = []
        for kind, amounts in (
            ("injection", prepared.injection_volume * prepared.injection_concentration),
            ("loading", prepared.mass_loading),
        ):
            for cell in np.flatnonzero(amounts > 0):
                groups.append((kind, int(cell), -1, float(amounts[cell])))
        if isinstance(prepared, _PreparedRandomWalkFlowInterval):
            for cell, face, amount in prepared.boundary_inflows:
                groups.append(("boundary_in", cell, face, amount))
        else:
            problem = prepared._start_problem
            for side, faces in problem._side_face_indices.items():
                side_index = SIDES.index(side)
                for face in np.asarray(faces).reshape(-1):
                    rate = float(problem.face_flow[face])
                    incoming = rate > 0 if side_index % 2 == 0 else rate < 0
                    amount = abs(rate) * prepared.duration * float(problem.inflow[face])
                    if incoming and amount > 0:
                        cell = int(
                            problem.right[face]
                            if side_index % 2 == 0
                            else problem.left[face]
                        )
                        groups.append(("boundary_in", cell, side_index, amount))
        count = len(groups) * self.particles_per_source
        if self._backend.count + count > self.max_particles:
            raise RuntimeError(
                "Incoming source parcels would exceed max_particles; interval restored."
            )
        positions = np.empty((count, 3))
        masses = np.empty(count)
        births = np.empty(count)
        cells = np.empty(count, dtype=np.int32)
        labels = np.empty(count, dtype=np.int64)
        kinds = np.empty(count, dtype=np.int32)
        ids = np.arange(self._next_id, self._next_id + count, dtype=np.int64)
        names = ("injection", "loading", "boundary_in")
        for group_index, (kind, cell, face, amount) in enumerate(groups):
            if not np.isfinite(amount):
                raise ValueError("Incoming source mass is not finite.")
            number = self.particles_per_source
            for member in range(number):
                index = group_index * number + member
                particle_id = int(ids[index])
                for axis in range(3):
                    positions[index, axis] = self._logical_lower[
                        cell, axis
                    ] + self._logical_width[cell, axis] * uniform(
                        self.seed, particle_id, 0, 10 + axis
                    )
                if face >= 0:
                    axis = face // 2
                    positions[index, axis] = (
                        self._logical_lower[cell, axis]
                        + (face % 2) * self._logical_width[cell, axis]
                    )
                masses[index] = (
                    amount / number
                    if member < number - 1
                    else amount - (number - 1) * (amount / number)
                )
                births[index] = (
                    prepared.start_time + (member + 0.5) * prepared.duration / number
                )
                cells[index] = cell
                labels[index] = cell if face < 0 else -(face + 2)
                kinds[index] = names.index(kind)
        fraction = (births - prepared.start_time) / prepared.duration
        segment = packet.hydraulics
        birth_water = (1 - fraction) * segment.water_start[
            cells
        ] + fraction * segment.water_end[cells]
        physical = self._to_physical(
            positions, cells, packet.physical_lower, packet.physical_width
        )
        state = self._state(
            physical, masses, births, labels, cells, ids, segment.water_start, positions
        )
        state["status"] = np.where(birth_water > 0, 0, 2).astype(np.int32)
        self._next_id += count
        return state, kinds

    def _step_count(self, prepared, packet, tensor):
        cap = self.maximum_time_step
        widths = packet.hydraulics.cell_width
        rate = np.sum(np.diagonal(tensor, axis1=1, axis2=2) / widths**2, axis=1)
        maximum = float(np.max(rate[self.grid.active.reshape(-1)]))
        if maximum > 0:
            cap = min(cap, 0.5 * self.diffusion_cfl**2 / maximum)
        throughput = (
            np.sum(np.abs(packet.hydraulics.face_rates), axis=1)
            + packet.extraction_rate
        )
        start_water, end_water = (
            packet.hydraulics.water_start,
            packet.hydraulics.water_end,
        )
        capacity = np.maximum(start_water, end_water)
        both_wet = (start_water > 0) & (end_water > 0)
        capacity[both_wet] = np.minimum(start_water[both_wet], end_water[both_wet])
        selected = (throughput > 0) & (capacity > 0)
        if np.any(selected):
            cap = min(
                cap,
                self.advection_cfl
                * float(np.min(capacity[selected] / throughput[selected])),
            )
        if cap <= 0 or not np.isfinite(prepared.duration / cap):
            raise RuntimeError("The stochastic timestep is not representable.")
        return max(1, math.ceil(prepared.duration / cap))

    def _budget(self, statistics):
        transfers = {name: value.total for name, value in self._external.items()}
        transfers["boundary_out"] = statistics["exited_mass"]
        transfers["extraction"] = statistics["extracted_mass"]
        inventory = statistics["mobile_mass"] + statistics["retained_mass"]
        budget = _make_budget(self._initial_mass, inventory, transfers)
        scale = max(
            self._initial_mass,
            inventory,
            math.fsum(abs(value) for value in transfers.values()),
        )
        tolerance = self.mass_absolute_tolerance + self.mass_relative_tolerance * scale
        if (
            not np.isfinite(inventory)
            or not np.isfinite(budget.mass_error)
            or abs(budget.mass_error) > tolerance
        ):
            raise RuntimeError(
                f"Random-walk mass defect {budget.mass_error:.6g} exceeds {tolerance:.6g}."
            )
        return budget

    def advance(self, interval: FlowInterval | RandomWalkFlowInterval):
        """Advance one entire accepted hydraulic packet atomically.

        Births are stratified over this packet, independently of its stochastic
        subdivision. Nonzero prescribed dispersive concentration reservoirs
        require a separate injection algorithm and are rejected explicitly.

        :param interval: Strict FlowInterval or explicit RandomWalkFlowInterval mass forcing.
        """
        self._require_state()
        if not isinstance(interval, (FlowInterval, RandomWalkFlowInterval)):
            raise TypeError(
                "Random-walk forcing requires FlowInterval or RandomWalkFlowInterval."
            )
        if isinstance(self.grid, LayeredParticleGrid) and isinstance(
            interval, FlowInterval
        ):
            raise TypeError(
                "Layered random walks require explicit RandomWalkFlowInterval forcing."
            )
        if interval.start_time != self.current_time:
            raise ValueError(
                "Random-walk hydraulic intervals must be contiguous and chronological."
            )
        modes = self.boundary_modes.copy()
        for side, concentration in (interval.dispersion_boundaries or {}).items():
            if np.any(np.asarray(concentration) != 0):
                raise ValueError(
                    "Nonzero dispersive Dirichlet reservoirs are not supported by random walks."
                )
            if side not in SIDES:
                raise ValueError("Unknown dispersive boundary side.")
            modes[SIDES.index(side)] = 1
        prepared = interval.prepare(
            self.grid,
            water_balance_atol=self.water_balance_atol,
            water_balance_rtol=self.water_balance_rtol,
        )
        if not np.array_equal(prepared.water_start, self._water):
            raise ValueError(
                "Physical water storage is discontinuous between random-walk intervals."
            )
        hydraulic_interval = (
            interval.hydraulics
            if isinstance(interval, RandomWalkFlowInterval)
            else interval
        )
        physical_segment, _, _ = self._geometry._segment(hydraulic_interval)
        start_lower = physical_segment.geometry_start_lower
        start_width = physical_segment.geometry_start_width
        if start_lower is None:
            start_lower, start_width = (
                physical_segment.cell_lower,
                physical_segment.cell_width,
            )
        if not np.array_equal(start_lower, self._physical_lower) or not np.array_equal(
            start_width, self._physical_width
        ):
            raise ValueError(
                "Random-walk saturated geometry is discontinuous; reset geometry must match the first interval start."
            )
        lower, width = physical_segment.cell_lower, physical_segment.cell_width
        logical_map = not (
            np.array_equal(lower, self._logical_lower)
            and np.array_equal(width, self._logical_width)
        )
        tensor = prepared.dispersion.reshape(-1, 3, 3).copy()
        if logical_map:
            scale = np.ones((self.grid.size, 3), dtype=np.float64)
            np.divide(
                self._logical_width[:, 2],
                width[:, 2],
                out=scale[:, 2],
                where=width[:, 2] > 0,
            )
            scale[width[:, 2] == 0, 2] = 0
            with np.errstate(over="ignore", invalid="ignore"):
                tensor *= scale[:, :, None]
                tensor *= scale[:, None, :]
            tensor[width[:, 2] == 0] = 0
            if np.any(~np.isfinite(tensor)):
                raise ValueError(
                    "Logical dispersion tensor is not representable in FP64."
                )
        segment = replace(
            physical_segment,
            cell_lower=self._logical_lower,
            cell_width=self._logical_width,
            geometry_start_lower=None,
            geometry_start_width=None,
        )
        factors = prepare_dispersion(tensor, prepared.active)
        packet = WalkPacket(
            segment,
            self._logical_grid.cell_volumes.reshape(-1),
            prepared.extraction_volume / prepared.duration,
            *factors,
            modes,
            lower,
            width,
            logical_map,
        )
        steps = self._step_count(prepared, packet, tensor)
        checkpoint = self.checkpoint()
        try:
            sources, kinds = self._sources(prepared, packet)
            added = np.zeros(len(kinds), dtype=bool)
            for step in range(steps):
                start = interval.start_time + prepared.duration * step / steps
                end = (
                    interval.end_time
                    if step == steps - 1
                    else interval.start_time + prepared.duration * (step + 1) / steps
                )
                if end <= start:
                    raise RuntimeError(
                        "A stochastic timestep cannot advance the physical clock."
                    )
                selected = (~added) & (sources["release_times"] <= end)
                if np.any(selected):
                    self._backend.append(
                        {name: values[selected] for name, values in sources.items()}
                    )
                    for kind_index, name in enumerate(
                        ("injection", "loading", "boundary_in")
                    ):
                        amount = math.fsum(
                            sources["masses"][selected & (kinds == kind_index)]
                        )
                        self._external[name].add(amount)
                    added |= selected
                self._backend.advance(
                    packet,
                    start,
                    end,
                    self.seed,
                    self.accepted_steps,
                    self.max_crossings,
                )
                self.accepted_steps += 1
            self._water = prepared.water_end.copy()
            self._physical_lower = lower.copy()
            self._physical_width = width.copy()
            self.current_time = interval.end_time
            statistics = self._backend.statistics()
            self.last_budget = self._budget(statistics)
            self.last_report = RandomWalkAdvanceReport(
                interval.start_time,
                interval.end_time,
                steps,
                self._backend.count,
                statistics["mobile"],
                statistics["retained"],
                statistics["exited"],
                statistics["diffusion_attempts"],
                statistics["diffusion_rejections"],
                self.last_budget,
            )
            return self.last_report
        except BaseException:
            self.restore(checkpoint)
            raise

    def run(self, intervals, *, output_times=()):
        """Advance packets, retaining initial/final and selected accepted endpoints.

        :param intervals: Iterable of contiguous accepted water intervals.
        :param output_times: Requested existing packet endpoints; never changes steps.
        """
        history = list(intervals)
        if not history:
            raise ValueError("run requires at least one hydraulic interval.")
        starts = [packet.start_time for packet in history]
        ends = [packet.end_time for packet in history]
        if starts[0] != self.current_time or any(
            starts[i] != ends[i - 1] for i in range(1, len(history))
        ):
            raise ValueError(
                "Random-walk run packets must be contiguous and chronological."
            )
        requested = np.asarray(output_times, dtype=np.float64)
        if requested.ndim != 1 or np.any(~np.isfinite(requested)):
            raise ValueError("output_times must be a finite one-dimensional array.")
        available = {self.current_time, *ends}
        if any(float(value) not in available for value in requested):
            raise ValueError(
                "Random-walk output_times must be existing hydraulic packet endpoints."
            )
        selected = {float(value) for value in requested}
        selected.add(ends[-1])
        snapshots = [self.snapshot()]
        for interval in history:
            self.advance(interval)
            if interval.end_time in selected:
                snapshots.append(self.snapshot())
        return RandomWalkResult(
            snapshots,
            self.last_budget,
            self.backend_name,
            self.device,
            self.seed,
            self.accepted_steps,
        )
