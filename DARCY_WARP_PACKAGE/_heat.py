"""Conservative, one-temperature finite-volume heat transport in SI units.

The unknown in the implicit solve is a temperature *increment*. This keeps
small thermal changes resolvable even on short hydraulic substeps. Face heat
fluxes are oriented once and shared by the two neighbouring cells.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp

from ._heat_geometry import Conduction
from ._heat_tvd import ImplicitTVD
from ._transport_core.transport.warp_krylov import WarpFGMRESWorkspace


@dataclass(frozen=True)
class HeatProperties:
    """Cell fields except for the single fluid heat capacity.

    Porosity is total pore fraction. Solid and water volumetric heat capacities
    are J/(m³ K) of each phase. Conductivities are bulk W/(m K). Prescribe
    the isotropic thermal dispersion coefficient in m²/s.
    """

    porosity: object
    solid_capacity: object = 2.2e6
    dry_conductivity: object = 0.35
    saturated_conductivity: object = 2.2
    dispersion_m2_s: object = 0.0
    water_capacity: float = 4.18e6


@dataclass(frozen=True)
class HeatBudget:
    """Interval-average rates in W. Boundary and applied heat are positive in.

    Advective rates are measured relative to 0 °C. Outflow is a signed
    temperature times a positive withdrawal. For a transient step multiply
    any rate by duration_s to get joules. Iterations count all Krylov
    iterations in the step. nonlinear_iterations counts accepted Newton
    updates. residual_w is the final equation residual in the L2 norm.
    """

    duration_s: float | None
    storage_w: float
    advective_in_w: float
    advective_out_w: float
    boundary_w: float
    applied_w: float
    error_w: float
    iterations: int
    residual_w: float
    nonlinear_iterations: int = 0

    @property
    def error_j(self):
        return None if self.duration_s is None else self.duration_s * self.error_w


@wp.struct
class _Equation:
    active: wp.array(dtype=wp.int32)
    faces: wp.array2d(dtype=wp.int32)
    left: wp.array(dtype=wp.int32)
    right: wp.array(dtype=wp.int32)
    pointers: wp.array(dtype=wp.int32)
    indices: wp.array(dtype=wp.int32)
    coefficients: wp.array(dtype=wp.float64)
    offsets: wp.array(dtype=wp.float64)
    area: wp.array(dtype=wp.float64)
    volume: wp.array(dtype=wp.float64)
    solid: wp.array(dtype=wp.float64)
    cw: wp.float64
    inverse_dt: wp.float64
    start: wp.array(dtype=wp.float64)
    end: wp.array(dtype=wp.float64)
    flow: wp.array(dtype=wp.float64)
    injection: wp.array(dtype=wp.float64)
    extraction: wp.array(dtype=wp.float64)
    injected_t: wp.array(dtype=wp.float64)
    incoming_t: wp.array(dtype=wp.float64)
    heat_flux: wp.array(dtype=wp.float64)
    power: wp.array(dtype=wp.float64)


@wp.func
def _conduction(eq: _Equation, face: int, temperature: wp.array(dtype=wp.float64)):
    value = wp.float64(0.0)
    for pos in range(eq.pointers[face], eq.pointers[face + 1]):
        value += eq.coefficients[pos] * temperature[eq.indices[pos]]
    return value


@wp.func
def _storage(eq: _Equation, i: int):
    return (eq.solid[i] + eq.cw * eq.end[i]) * eq.inverse_dt


@wp.func
def _orientation(side: int):
    return wp.float64(2 * (side % 2) - 1)


@wp.kernel
def _assemble(
    eq: _Equation,
    old: wp.array(dtype=wp.float64),
    previous: wp.array(dtype=wp.float64),
    check_previous: int,
    atol: wp.float64,
    rtol: wp.float64,
    rhs: wp.array(dtype=wp.float64),
    diagonal: wp.array(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    rhs[i] = wp.float64(0.0)
    diagonal[i] = wp.float64(1.0)
    if eq.active[i] == 0:
        return
    zero = wp.float64(0.0)
    if check_previous != 0 and wp.abs(previous[i] - eq.start[i]) > wp.float64(
        1.0e-12
    ) * wp.max(wp.float64(1.0), previous[i]):
        wp.atomic_or(flags, 0, 1)
    if (
        eq.start[i] < zero
        or eq.end[i] < zero
        or eq.injection[i] < zero
        or eq.extraction[i] < zero
    ):
        wp.atomic_or(flags, 0, 2)
    added = zero
    if eq.injection[i] > zero:
        added = eq.injection[i] * eq.injected_t[i]
    change = (eq.end[i] - eq.start[i]) * eq.inverse_dt
    balance = change - eq.injection[i] + eq.extraction[i]
    scale = wp.abs(change) + eq.injection[i] + eq.extraction[i]
    b = eq.power[i] + eq.cw * (added - (eq.extraction[i] + change) * old[i])
    diag = _storage(eq, i) + eq.cw * eq.extraction[i]
    for side in range(6):
        face = eq.faces[i, side]
        sign = _orientation(side)
        q = sign * eq.flow[face]
        balance += q
        scale += wp.abs(q)
        donor = eq.left[face]
        if eq.flow[face] < zero:
            donor = eq.right[face]
        if q != zero:
            if donor < 0:
                b -= eq.cw * q * eq.incoming_t[face]
            else:
                b -= eq.cw * q * old[donor]
        diag += eq.cw * wp.max(q, zero)
        b -= sign * (_conduction(eq, face, old) + eq.offsets[face])
        b += eq.area[face] * eq.heat_flux[face]
        for pos in range(eq.pointers[face], eq.pointers[face + 1]):
            if eq.indices[pos] == i:
                diag += sign * eq.coefficients[pos]
    if wp.abs(balance) > atol + rtol * scale:
        wp.atomic_or(flags, 0, 4)
    if (
        not wp.isfinite(b)
        or not wp.isfinite(diag)
        or not wp.isfinite(balance)
        or diag <= zero
    ):
        wp.atomic_or(flags, 0, 8)
    rhs[i] = b
    diagonal[i] = diag


@wp.kernel
def _operator(
    eq: _Equation, x: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.float64)
):
    i = wp.tid()
    if eq.active[i] == 0:
        result[i] = x[i]
        return
    total = (_storage(eq, i) + eq.cw * eq.extraction[i]) * x[i]
    for side in range(6):
        face = eq.faces[i, side]
        sign = _orientation(side)
        donor = eq.left[face]
        if eq.flow[face] < wp.float64(0.0):
            donor = eq.right[face]
        if donor >= 0:
            total += sign * eq.cw * eq.flow[face] * x[donor]
        total += sign * _conduction(eq, face, x)
    result[i] = total


@wp.kernel
def _jacobi(
    diagonal: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    result[i] = x[i] / diagonal[i]


@wp.kernel
def _budget(
    eq: _Equation,
    old: wp.array(dtype=wp.float64),
    delta: wp.array(dtype=wp.float64),
    updated: wp.array(dtype=wp.float64),
    totals: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if eq.active[i] == 0:
        return
    # Use the solved increment to avoid subtracting large nearly equal energies.
    storage = (
        _storage(eq, i) * delta[i]
        + eq.cw * (eq.end[i] - eq.start[i]) * eq.inverse_dt * old[i]
    )
    incoming = wp.float64(0.0)
    if eq.injection[i] > wp.float64(0.0):
        incoming = eq.cw * eq.injection[i] * eq.injected_t[i]
    outgoing = eq.cw * eq.extraction[i] * updated[i]
    boundary = wp.float64(0.0)
    for side in range(6):
        f = eq.faces[i, side]
        if eq.left[f] < 0 or eq.right[f] < 0:
            sign = _orientation(side)
            q = sign * eq.flow[f]
            if q < wp.float64(0.0):
                incoming -= eq.cw * q * eq.incoming_t[f]
            else:
                outgoing += eq.cw * q * updated[i]
            boundary += eq.heat_flux[f] * eq.area[f] - sign * (
                _conduction(eq, f, updated) + eq.offsets[f]
            )
    wp.atomic_add(totals, 0, storage)
    wp.atomic_add(totals, 1, incoming)
    wp.atomic_add(totals, 2, outgoing)
    wp.atomic_add(totals, 3, boundary)
    wp.atomic_add(totals, 4, eq.power[i])
    wp.atomic_add(
        totals,
        5,
        wp.abs(storage)
        + wp.abs(incoming)
        + wp.abs(outgoing)
        + wp.abs(boundary)
        + wp.abs(eq.power[i]),
    )


@wp.kernel
def _side_data(
    indices: wp.array(dtype=wp.int32),
    data: wp.array(dtype=wp.float64),
    target: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    target[indices[i]] = data[i]


def _field(values, shape, name):
    field = np.broadcast_to(np.asarray(values, dtype=np.float64), shape)
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} must be finite")
    return field


class HeatSolver:
    """FP64 backward Euler / steady heat on a structured transport grid.

    Cell arrays are (z, y, x), increasing upwards. The conductive law uses
    physical saturation. The water-equivalent inventory enters storage only.
    Separate inflow temperatures are required wherever water enters.
    advection="tvd" uses an implicit van Leer face reconstruction. The
    "mf6_tvd" option selects the strongest incoming neighbour. The
    default "upwind" preserves the original linear scheme. All use the
    same energy storage, conductivity, sources and boundary fluxes.
    """

    def __init__(
        self,
        grid,
        properties,
        initial_temperature,
        *,
        device="cpu",
        start_time_s=0.0,
        advection="upwind",
        maximum_nonlinear_iterations=30,
        restart=24,
        maximum_iterations=500,
        water_atol=1.0e-12,
        water_rtol=1.0e-10,
    ):
        if advection not in ("upwind", "tvd", "mf6_tvd"):
            raise ValueError("advection must be 'upwind', 'tvd' or 'mf6_tvd'")
        self.grid = grid
        self.device = wp.get_device(device)
        self.time_s = float(start_time_s)
        self.maximum_iterations = int(maximum_iterations)
        self.water_atol, self.water_rtol = float(water_atol), float(water_rtol)
        if not np.isfinite(self.time_s) or self.maximum_iterations < 1:
            raise ValueError("Invalid time or maximum_iterations")
        for tolerance in (self.water_atol, self.water_rtol):
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("Invalid water tolerance")
        self.conduction = Conduction(grid, self.device)
        self.model = self.conduction.model
        eq = _Equation()
        self.eq = eq
        for name, source in (
            ("active", "active"),
            ("faces", "cell_faces"),
            ("left", "left"),
            ("right", "right"),
        ):
            setattr(eq, name, self._upload(getattr(self.model, source), wp.int32))
        eq.area = self.conduction.area
        eq.volume = self._upload(grid.cell_volumes.ravel())
        eq.cw = float(properties.water_capacity)
        if not np.isfinite(eq.cw) or eq.cw <= 0:
            raise ValueError("water_capacity must be positive")
        porosity = _field(properties.porosity, grid.shape, "porosity")
        solid = _field(properties.solid_capacity, grid.shape, "solid_capacity")
        dry = _field(properties.dry_conductivity, grid.shape, "dry_conductivity")
        wet = _field(
            properties.saturated_conductivity, grid.shape, "saturated_conductivity"
        )
        dispersion = _field(properties.dispersion_m2_s, grid.shape, "dispersion_m2_s")
        if np.any((porosity <= 0) | (porosity >= 1)) or np.any(solid <= 0):
            raise ValueError("Require 0 < porosity < 1 and positive solid capacity")
        if np.any(dry <= 0) or np.any(wet <= 0) or np.any(dispersion < 0):
            raise ValueError("Require positive conductivity and nonnegative dispersion")
        self.porosity = porosity.copy()
        self._saturated = self._upload(
            (porosity * grid.cell_volumes * grid.active).ravel()
        )
        eq.solid = self._upload(((1 - porosity) * solid * grid.cell_volumes).ravel())
        self._dry = self._upload(dry.ravel())
        self._slope = self._upload(
            ((wet - dry) / porosity + eq.cw * dispersion).ravel()
        )
        self._porosity = self._upload(porosity.ravel())
        self._temperature = self._cell(initial_temperature, "initial_temperature")
        self._zero = wp.zeros_like(self._temperature)
        self._rhs = wp.empty_like(self._zero)
        self._diagonal = wp.empty_like(self._zero)
        self._candidate = wp.empty_like(self._zero)
        self._flags = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._totals = wp.zeros(6, dtype=wp.float64, device=self.device)
        self._side_indices = {}
        self._boundary = wp.empty(
            self.model.n_faces, dtype=wp.float64, device=self.device
        )
        eq.incoming_t = wp.empty_like(self._boundary)
        eq.heat_flux = wp.empty_like(self._boundary)
        eq.injected_t = wp.empty_like(self._zero)
        eq.power = wp.empty_like(self._zero)
        self._water = None
        self.last_budget = None
        self._solver = WarpFGMRESWorkspace(
            size=grid.size,
            dtype=np.float64,
            active=eq.active,
            device=self.device,
            restart=min(int(restart), grid.size),
        )

        self._tvd = None
        if advection != "upwind":
            self._tvd = ImplicitTVD(
                eq,
                self.conduction.axis,
                self.conduction.widths,
                self._solver,
                maximum_nonlinear_iterations,
                mf6=advection == "mf6_tvd",
            )

    @property
    def advection(self):
        if self._tvd is None:
            return "upwind"
        return "mf6_tvd" if self._tvd.geometry.mf6 else "tvd"

    def _upload(self, field, dtype=wp.float64):
        return wp.array(
            np.ascontiguousarray(field), dtype=dtype, device=self.device, copy=True
        )

    def _cell(self, value, name):
        values = _field(value, self.grid.shape, name)
        return self._upload(np.where(self.grid.active, values, 0.0).ravel())

    def _fill_cells(self, target, value, name):
        # A scalar forcing change never uploads an entire volume field.
        if np.ndim(value) == 0:
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            target.fill_(float(value))
        else:
            values = _field(value, self.grid.shape, name)
            target.assign(np.ascontiguousarray(values.ravel()))

    def _sides(self, result, values, default):
        result.fill_(float(default))
        for side, value in values.items():
            if side not in self.model._side_face_indices:
                raise ValueError(f"Unknown thermal boundary {side}")
            faces = self.model._side_face_indices[side]
            if side not in self._side_indices:
                ids = self._upload(faces.ravel(), wp.int32)
                data = wp.empty(faces.size, dtype=wp.float64, device=self.device)
                self._side_indices[side] = ids, data
            indices, data = self._side_indices[side]
            if np.ndim(value) == 0:
                if not np.isfinite(value):
                    raise ValueError(f"{side} must be finite")
                data.fill_(float(value))
            else:
                data.assign(
                    np.ascontiguousarray(_field(value, faces.shape, side).ravel())
                )
            wp.launch(
                _side_data,
                faces.size,
                inputs=[indices, data, result],
                device=self.device,
            )

    @property
    def temperature(self):
        """Independent host snapshot in °C, including zeroes in masked cells."""
        return self._temperature.numpy().copy().reshape(self.grid.shape)

    def checkpoint(self):
        """Capture committed state on the current device."""
        return (
            self,
            wp.clone(self._temperature),
            self._water,
            self.time_s,
            self.last_budget,
        )

    def restore(self, saved):
        if saved[0] is not self:
            raise ValueError("Checkpoint belongs to a different heat solver")
        wp.copy(self._temperature, saved[1])
        self._water, self.time_s, self.last_budget = saved[2:]

    def _apply(self, source, destination):
        wp.launch(
            _operator,
            self.grid.size,
            inputs=[self.eq, source, destination],
            device=self.device,
        )

    def _precondition(self, source, destination):
        wp.launch(
            _jacobi,
            self.grid.size,
            inputs=[self._diagonal, source, destination],
            device=self.device,
        )

    def advance(
        self,
        duration_s,
        *,
        water_start=None,
        water_end=None,
        theta_end=None,
        qx=0.0,
        qy=0.0,
        qz=0.0,
        injection=0.0,
        extraction=0.0,
        **thermal,
    ):
        """Advance supplied flow in SI. None duration solves the steady equation.

        Positive face discharges (m³/s) point towards increasing indices.
        Gross cell injection and extraction rates are nonnegative m³/s.
        Water inventories are m³/cell. Omission selects saturated conditions
        initially, then the last committed water and constant storage.
        """
        start = (
            self._water
            if water_start is None
            else self._cell(water_start, "water_start")
        )
        if start is None:
            start = self._saturated
        end = start if water_end is None else self._cell(water_end, "water_end")
        if duration_s is None and water_end is not None:
            raise ValueError("Steady flow cannot specify a water change")
        parts = []
        for name, values in (("qx", qx), ("qy", qy), ("qz", qz)):
            parts.append(_field(values, getattr(self.model, name).shape, name).ravel())
        flow = np.concatenate(parts)
        if np.any(flow[~self.model._open_face] != 0):
            raise ValueError("Flow through a masked face")
        injected = _field(injection, self.grid.shape, "injection")
        extracted = _field(extraction, self.grid.shape, "extraction")
        if np.any(injected[~self.grid.active]) or np.any(extracted[~self.grid.active]):
            raise ValueError("Source in a masked cell")
        if duration_s is None:
            self._check_steady(
                flow, injected, thermal.get("temperature_boundaries") or {}
            )
        theta = None if theta_end is None else self._cell(theta_end, "theta_end")
        return self._step(
            duration_s,
            start,
            end,
            theta,
            self._upload(flow),
            self._upload(injected.ravel()),
            self._upload(extracted.ravel()),
            **thermal,
        )

    def _check_steady(self, flow, injection, prescribed):
        # Each conducting component needs an absolute thermal reference.
        anchor = injection.ravel() > 0
        for side, faces in self.model._side_face_indices.items():
            cells = np.maximum(self.model.left[faces], self.model.right[faces])
            sign = 1.0 if side.endswith("min") else -1.0
            fixed = self.model._open_face[faces] & (
                (sign * flow[faces] > 0) | (side in prescribed)
            )
            anchor[cells[fixed]] = True
        seen = anchor.copy()
        stack = list(np.flatnonzero(anchor))
        while stack:
            for neighbour in self.model.neighbours[stack.pop()]:
                if neighbour >= 0 and not seen[neighbour]:
                    seen[neighbour] = True
                    stack.append(neighbour)
        if np.any(self.model.active & ~seen):
            raise ValueError(
                "Every steady component needs a temperature boundary or water inflow"
            )

    def _step(
        self,
        duration_s,
        start,
        end,
        theta,
        flow,
        injection,
        extraction,
        *,
        injection_temperature=None,
        inflow_temperatures=None,
        temperature_boundaries=None,
        heat_flux=None,
        power_w=0.0,
    ):
        """Heat flux is inward W/m². Power is signed W per cell."""
        if duration_s is not None and (
            not np.isfinite(duration_s)
            or duration_s <= 0
            or not np.isfinite(self.time_s + duration_s)
            or self.time_s + duration_s <= self.time_s
        ):
            raise ValueError("duration_s must be finite and positive")
        fixed, flux = temperature_boundaries or {}, heat_flux or {}
        if fixed.keys() & flux.keys():
            raise ValueError(
                "Cannot prescribe both temperature and heat flux on a side"
            )
        eq = self.eq
        eq.inverse_dt = 0.0 if duration_s is None else 1.0 / duration_s
        eq.start, eq.end, eq.flow = start, end, flow
        eq.injection, eq.extraction = injection, extraction
        self._fill_cells(eq.power, power_w, "power_w")
        if injection_temperature is None:
            eq.injected_t.fill_(float("nan"))
        else:
            self._fill_cells(
                eq.injected_t, injection_temperature, "injection_temperature"
            )
        self._sides(eq.incoming_t, inflow_temperatures or {}, np.nan)
        self._sides(eq.heat_flux, flux, 0.0)
        self._sides(self._boundary, fixed, np.nan)
        self._flags.zero_()
        self.conduction.prepare(
            eq,
            self._boundary,
            theta,
            self._porosity,
            self._dry,
            self._slope,
            self._flags,
        )
        wp.launch(
            _assemble,
            self.grid.size,
            inputs=[
                eq,
                self._temperature,
                self._water if self._water is not None else self._zero,
                int(self._water is not None),
                self.water_atol,
                self.water_rtol,
                self._rhs,
                self._diagonal,
                self._flags,
            ],
            device=self.device,
        )
        flags = int(self._flags.numpy()[0])
        if flags & 1:
            raise ValueError("Water inventory discontinuity between heat steps")
        if flags & 2:
            raise ValueError("Invalid water inventory, saturation or source rate")
        if flags & 4:
            raise ValueError("Water transfers do not balance storage")
        if flags:
            raise ValueError(
                "Invalid coefficients or missing inflow / injection temperature"
            )
        if self._tvd is not None:
            delta, iterations, residual, updates = self._tvd.solve(self)
        else:
            solve = self._solver.solve(
                rhs=self._rhs,
                initial=self._zero,
                apply_operator=self._apply,
                apply_preconditioner=self._precondition,
                relative_tolerance=1.0e-11,
                absolute_tolerance=1.0e-11,
                maximum_iterations=self.maximum_iterations,
            )
            if not solve.converged:
                raise RuntimeError(
                    f"Heat solve failed at {solve.iterations} iterations, residual {solve.residual} W"
                )
            delta = self._solver.solution
            iterations, residual, updates = solve.iterations, solve.residual, 0
        self._solver.vectors.linear_combination(
            self._temperature, 1.0, delta, 1.0, self._candidate
        )
        self._totals.zero_()
        wp.launch(
            _budget,
            self.grid.size,
            inputs=[eq, self._temperature, delta, self._candidate, self._totals],
            device=self.device,
        )
        storage, incoming, outgoing, boundary_w, applied, scale = self._totals.numpy()
        error = storage - (incoming - outgoing + boundary_w + applied)
        if not np.isfinite(error) or abs(error) > 1.0e-8 + 1.0e-9 * scale:
            raise RuntimeError(f"Heat balance failed by {error} W")
        budget = HeatBudget(
            duration_s,
            float(storage),
            float(incoming),
            float(outgoing),
            float(boundary_w),
            float(applied),
            float(error),
            iterations,
            residual,
            updates,
        )
        # Each caller owns the input inventory until this commit. Cloning avoids
        # retaining a mutable hydraulic workspace in a later checkpoint.
        self._water = wp.clone(end)
        self._temperature, self._candidate = self._candidate, self._temperature
        if duration_s is not None:
            self.time_s += duration_s
        self.last_budget = budget
        return budget
