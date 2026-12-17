# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native-order scalar transport on accepted DIS and rectangular DISV flows."""

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ._heat import HeatBudget, _field
from ._transport_core.transport.dispersion import hydrodynamic_dispersion
from ._transport_core.transport.result import TransportBudget
from .local_water import LocalWaterReceipt, Plan
from .physics.inputs_3d import positive_integer
from .solvers.local_faces import LeafFaces
from .solvers.refined_flux import FluxLimiter, Reconstruction, tensor_field
from .solvers.transport_faces import ScalarEquation
from .transport_receipts import AcceptedWaterReceipt


def _dis_plan(water):
    """Keep native increasing row, column and layer signs for all DIS face rates."""
    _, ny, nx = water.shape
    dx = np.broadcast_to(water.dx, (nx,))
    dy = np.broadcast_to(water.dy, (ny,))
    ids = np.arange(nx * ny).reshape(ny, nx)
    x, y = ids[:, :-1].ravel(), ids[:-1].ravel()
    widths = np.column_stack((np.tile(dx, ny), np.repeat(dy, nx)))
    # DIS row zero is the north side in the refinement builder.
    centres = np.column_stack(
        (np.tile(np.cumsum(dx) - dx / 2, ny), np.repeat(dy / 2 - np.cumsum(dy), nx))
    )
    return Plan(
        nx * ny,
        widths,
        widths.prod(axis=1),
        centres,
        np.zeros(nx * ny, dtype=int),
        np.r_[x, y],
        np.r_[x + 1, y + nx],
        np.r_[np.zeros_like(x), np.ones_like(y)],
        np.r_[widths[x, 1], widths[y, 0]],
    )


class _Domain:
    def __init__(self, water):
        self.shape = water.shape
        self.active = np.asarray(water.active, dtype=bool)
        if isinstance(water, LocalWaterReceipt):
            self.mesh = water.mesh
            plan, dz, domain = self.mesh.plan, self.mesh.thickness, self.mesh.idomain
        elif isinstance(water, AcceptedWaterReceipt) and water.dimension == 3:
            if np.any(water.pass_through) or water.link_rate.size:
                raise ValueError("Structured transport requires adjacent layer connections")
            self.mesh = None
            self.geometry = (water.dx, water.dy, water.z_interfaces)
            plan = _dis_plan(water)
            dz = -np.diff(water.z_interfaces, axis=0).reshape(-1, plan.n)
            domain = self.active.reshape(dz.shape)
        else:
            raise TypeError("Supply an accepted 3D DIS or local water receipt")
        self.plan = plan
        self._sides = {}
        unit = np.ones_like(dz)
        self.faces = LeafFaces(plan, domain, dz, unit, unit, unit, unit_stencil=True)
        self.volume = (dz * plan.areas).reshape(self.shape)
        self.area = np.broadcast_to(plan.areas, dz.shape).reshape(self.shape)
        if not self.active.any() or np.any(self.volume[self.active] <= 0.0):
            raise ValueError("Require active cells with positive volume")
        if self.mesh is not None:
            for key in ("left", "right", "axis"):
                if not np.array_equal(getattr(self.mesh, key), getattr(self.faces, key)):
                    raise ValueError("Local water and transport faces differ")
        else:
            self.sources = []
            for axis in range(3):
                indices = np.flatnonzero(self.faces.axis == axis)
                cell = np.unravel_index(self.faces.left[indices], self.shape)
                self.sources.append((indices, cell))

    def side(self, name):
        """Return flat owners, face areas and normal widths on the exterior."""
        if name not in {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"}:
            raise ValueError(f"Unknown transport side {name}")
        if name not in self._sides:
            shape = (self.shape[0], self.plan.n)
            selected = self.active.reshape(shape).copy()
            axis = "xyz".index(name[0])
            if axis == 2:
                if name == "zmin":
                    selected[:-1] = False
                else:
                    selected[1:] = False
                width = self.volume / self.area
            else:
                widths = self.plan.widths[:, axis]
                origin = self.plan.centres[:, axis]
                if name.endswith("min"):
                    edge = origin - widths / 2
                    distance = edge - edge.min()
                else:
                    edge = origin + widths / 2
                    distance = edge.max() - edge
                selected[:, distance > 8 * np.spacing(max(1.0, abs(edge).max()))] = False
                width = np.broadcast_to(widths, shape)
            cells = np.flatnonzero(selected)
            normal = width.ravel()[cells]
            self._sides[name] = cells, self.volume.ravel()[cells] / normal, normal
        return self._sides[name]

    def rates(self, water):
        if self.mesh is not None:
            if getattr(water, "mesh", None) is not self.mesh:
                raise ValueError("Water receipt belongs to a different local mesh")
            return water.face_rate
        if (
            not isinstance(water, AcceptedWaterReceipt)
            or water.shape != self.shape
            or water.link_rate.size
            or np.any(water.pass_through)
            or not np.array_equal(self.active, water.active)
            or any(
                not np.array_equal(a, b)
                for a, b in zip(
                    self.geometry, (water.dx, water.dy, water.z_interfaces), strict=True
                )
            )
        ):
            raise ValueError("Structured groundwater geometry changed")
        rates = np.empty(self.faces.left.size)
        for (indices, cell), array in zip(
            self.sources,
            (water.qx_rate[..., 1:], water.qy_rate[:, 1:], water.qz_rate[1:]),
            strict=True,
        ):
            rates[indices] = array[cell]
        return rates


@dataclass(frozen=True)
class _Trial:
    state: np.ndarray
    water: np.ndarray
    rates: np.ndarray
    uptake: float
    injected: float
    extracted: float
    applied: float
    boundary_in: float
    boundary_out: float
    error: float
    residual: float
    iterations: int
    retained: np.ndarray
    linearization: tuple | None


def _stored_volume(water, pore_area, endpoint):
    # STO-SY uses the Newton saturation, including its interior slope.
    # Keep geometric saturation separate for conductivity and dispersion.
    depth = getattr(water, "hydraulic_thickness_" + endpoint, None)
    if depth is None:
        depth = getattr(water, "saturated_thickness_" + endpoint)
    return np.where(water.active, pore_area * depth, 0.0)


class _Replay:
    """Advance one accepted water interval and audit the actual face transfers."""

    def __init__(
        self,
        water,
        porosity,
        initial,
        *,
        time_unit_seconds,
        storage,
        device="cpu",
        start_time_s=0.0,
        water_atol=1.0e-12,
        water_rtol=1.0e-10,
        maximum_iterations=1000,
        restart=24,
        use_graph=True,
        matrix_layout="auto",
        advection="upwind",
        bounded=False,
        dispersion_tensor_m2_s=None,
        dispersivities_m=None,
    ):
        self.domain = _Domain(water)
        self.shape, self.active = self.domain.shape, self.domain.active
        self.unit = float(time_unit_seconds)
        self.time_s = float(start_time_s)
        self.water_atol, self.water_rtol = float(water_atol), float(water_rtol)
        if (
            not np.isfinite([self.time_s, self.unit, self.water_atol, self.water_rtol]).all()
            or self.unit <= 0
            or min(self.water_atol, self.water_rtol) < 0
        ):
            raise ValueError(
                "Require a positive time unit and finite, nonnegative water tolerances"
            )
        if storage not in ("mobile", "equilibrated", "mf6"):
            raise ValueError("storage must be mobile, equilibrated or mf6")
        if advection not in ("upwind", "muscl", "tvd"):
            raise ValueError("Choose upwind or muscl advection")
        self.bounded = bool(bounded or advection != "upwind")
        self.tensor = tensor_field(dispersion_tensor_m2_s, self.shape)
        self.dispersivities = None
        if dispersivities_m is not None:
            if len(dispersivities_m) != 2 or self.tensor is not None:
                raise ValueError(
                    "Choose a tensor or a pair of longitudinal and transverse dispersivities"
                )
            self.dispersivities = tuple(
                _field(a, self.shape, "dispersivity").copy() for a in dispersivities_m
            )
            if any((a < 0.0).any() for a in self.dispersivities):
                raise ValueError("Require nonnegative dispersivities")
        self.reconstruction = self.limiter = self._material = None
        self.advection = advection
        self.storage = storage
        self.porosity = _field(porosity, self.shape, "porosity").copy()
        if np.any((self.porosity <= 0.0) | (self.porosity > 1.0)):
            raise ValueError("Require 0 < porosity <= 1")
        self.maximum_iterations = positive_integer(
            value=maximum_iterations, name="maximum_iterations"
        )
        self._options = {
            "device": device,
            "matrix_layout": matrix_layout,
            "restart": restart,
            "use_graph": use_graph,
        }
        self.equation = ScalarEquation(
            self.domain.faces,
            self.active,
            device,
            matrix_layout=matrix_layout,
            restart=positive_integer(value=restart, name="restart"),
            use_graph=use_graph,
        )
        self.device = self.equation.device
        self.matrix_layout = self.equation.linear.layout
        self.solid = np.zeros(self.shape)
        self._retained = np.zeros(self.shape)
        self._state = np.where(self.active, _field(initial, self.shape, "initial"), 0.0)
        self._inventory = self._last_head = self.budget = None
        self.iterations = 0
        self.face_flux = None
        self._owner = object()
        self._linearization = None

    @property
    def graph_status(self):
        return self.equation.gmres.graph_status

    def checkpoint(self):
        return (
            self._owner,
            self.time_s,
            self._state.copy(),
            self._inventory,
            self._last_head,
            self.budget,
            self.iterations,
            self.face_flux,
            self._retained,
            self._linearization,
        )

    def restore(self, saved):
        if saved[0] is not self._owner:
            raise ValueError("Checkpoint belongs to another solver")
        (
            _,
            self.time_s,
            self._state,
            self._inventory,
            self._last_head,
            self.budget,
            self.iterations,
            self.face_flux,
            self._retained,
            self._linearization,
        ) = saved

    def pore_velocity(self, water):
        """Reconstruct cell-average x east, y north and z up seepage in m/s."""
        f = self.domain.faces
        q = self.domain.rates(water) / self.unit
        # Each side contributes one half of the centre velocity. Sum all
        # subfaces before averaging, with zero velocity at no-flow walls.
        if self.domain.mesh is None:
            q[f.axis == 1] *= -1.0
        q[f.axis == 2] *= -1.0
        rates = np.zeros((self.active.size, 3))
        for cells in (f.left, f.right):
            np.add.at(rates, (cells, f.axis), q)
        volume = (self.porosity * self.domain.area * water.saturated_thickness_end).ravel()
        rates = np.divide(
            rates, 2.0 * volume[:, None], out=np.zeros_like(rates), where=volume[:, None] > 0.0
        )
        rates[:, :2] *= np.tile(self.domain.plan.widths, (self.shape[0], 1))
        rates[:, 2] *= water.saturated_thickness_end.ravel()
        return rates.reshape((*self.shape, 3))

    def _dispersion_tensor(self, water):
        if self.dispersivities is not None:
            return hydrodynamic_dispersion(self.pore_velocity(water), *self.dispersivities)
        return self.tensor

    def _theta(self, water):
        thickness = self.domain.volume / self.domain.area
        return np.divide(
            self.porosity * water.saturated_thickness_end,
            thickness,
            where=self.active,
            out=np.zeros(self.shape),
        )

    def _duration(self, water, duration_s):
        if water.shape != self.shape:
            raise ValueError("Water receipt geometry changed")
        if water.dt is not None:
            if duration_s is not None:
                raise ValueError("Cannot override the accepted hydraulic timestep")
            duration_s = water.dt * self.unit
        if duration_s is not None and (
            not np.isfinite(self.time_s + duration_s) or self.time_s + duration_s <= self.time_s
        ):
            raise ValueError("Require a finite positive duration_s")
        return duration_s

    def _inflow(self, water, packages, mixed, *, signed):
        if packages is not None and mixed is not None:
            raise ValueError("Choose either mixed or per-package inflow values")
        if packages is None:
            if mixed is None and water.injection_rate.any():
                raise ValueError("Missing inflow value")
            packages = {"mixed": 0.0 if mixed is None else mixed}
            components = {"mixed": water.injection_rate}
        else:
            unknown = set(packages).difference(water.source_components)
            if unknown:
                raise ValueError(f"Unknown source packages {sorted(unknown)}")
            components = {k: v.injection_rate for k, v in water.source_components.items()}
        incoming = np.zeros(self.shape)
        for name, rates in components.items():
            if not rates.any():
                continue
            if name not in packages:
                raise ValueError(f"Missing inflow value for {name}")
            value = _field(packages[name], self.shape, name)
            if not signed and np.any(value < 0.0):
                raise ValueError("Require nonnegative injection concentrations")
            incoming += rates * value
        return incoming / self.unit

    def _boundaries(self, diffusivity, fixed, flux, factor):
        # Keep independent side records so corner inflow and outflow do
        # not cancel in the gross mass budget. Flux is positive inward.
        fixed, flux = fixed or {}, flux or {}
        if fixed.keys() & flux.keys():
            raise ValueError("Cannot specify both value and flux on a side")
        for name, value in fixed.items():
            cells, area, width = self.domain.side(name)
            external = _field(value, self.shape, name).ravel()[cells]
            if factor is None and np.any(external < 0.0):
                raise ValueError("Negative dispersive boundary concentration")
            axis = "xyz".index(name[0])
            normal = (
                diffusivity if diffusivity.ndim == len(self.shape) else diffusivity[..., axis, axis]
            )
            conductance = 2.0 * area * normal.ravel()[cells] / width
            yield cells, conductance, conductance * external
        for name, value in flux.items():
            cells, area, _ = self.domain.side(name)
            yield cells, 0.0, area * _field(value, self.shape, name).ravel()[cells] / factor

    def _operator(self, material):
        """Build the special face stencil once per change in wet material."""
        if self._material is None or not np.array_equal(self._material, material):
            if self.reconstruction is None:
                self.reconstruction = Reconstruction(self.domain)
            self._low, self._high = self.reconstruction.operator(material)
            f = copy(self.domain.faces)
            f.weights = (
                sparse.diags(self._low, shape=self._high.shape, format="csr")
                if self.bounded
                else self._high
            )
            f.weights.eliminate_zeros()
            self.equation = ScalarEquation(f, self.active, **self._options)
            if self.bounded:
                self.limiter = FluxLimiter(f, self.equation)
            self._material = material.copy()
        return self.equation.faces.weights

    def _step(
        self, water, seconds, incoming, loading, diffusivity, fixed=None, flux=None, factor=None
    ):
        faces = self.domain.faces
        q = self.domain.rates(water) / self.unit
        if (
            self._last_head is not None
            and water.dt is not None
            and not np.allclose(
                self._last_head[self.active], water.head_start[self.active], atol=1.0e-10, rtol=0.0
            )
        ):
            raise ValueError("Discontinuous hydraulic head history")
        storage = water.storage_uptake_rate / self.unit
        injection = water.injection_rate / self.unit
        extraction = water.extraction_rate / self.unit
        divergence = (faces.incidence.T @ q).reshape(self.shape)
        defect = injection - extraction - divergence - storage
        gross = (
            injection
            + extraction
            + abs(storage)
            + (abs(faces.incidence).T @ abs(q)).reshape(self.shape)
        )
        if (
            not np.isfinite(defect).all()
            or np.any(abs(defect) > self.water_atol + self.water_rtol * gross)
            or np.any(injection < 0.0)
            or np.any(extraction < 0.0)
        ):
            raise ValueError("Accepted water transfers do not balance")
        pore_area = self.porosity * self.domain.area
        mobile_start = _stored_volume(water, pore_area, "start")
        mobile_end = _stored_volume(water, pore_area, "end")
        start = mobile_start if self._inventory is None else self._inventory
        dt = 1.0 if seconds is None else seconds
        if self.storage == "mobile":
            if np.any(
                abs(start - mobile_start)
                > self.water_atol * dt + self.water_rtol * abs(mobile_start)
            ):
                raise ValueError("Discontinuous mobile water inventory")
            change = (mobile_end - start) / dt
            if np.any(
                abs(change - storage)
                > self.water_atol + self.water_rtol * np.maximum(abs(change), abs(storage))
            ):
                raise ValueError("Hydraulic storage differs from mobile pore-volume change")
            end = mobile_end
            storage = change
        elif self.storage == "mf6":
            # USGS 6.6.2 gwt-mst and gwe-est reconstruct the beginning
            # of each interval from its final saturation and STO terms.
            end = mobile_end
            start = end - dt * storage
            if np.any(start < -self.water_atol * dt):
                raise ValueError("MF6 starting pore volume would be negative")
        else:
            end = start + dt * storage
            roundoff = 32 * np.finfo(float).eps * np.maximum(start, np.abs(dt * storage))
            end = np.where(np.abs(end) <= roundoff, 0.0, end)
        if not np.isfinite(end).all() or np.any(end < 0.0):
            raise ValueError("Invalid water inventory")
        capacity = end + self.solid
        source = incoming + loading + self._retained / dt
        sink = extraction.copy()
        sides = list(self._boundaries(diffusivity, fixed, flux, factor))
        for cells, conductance, offset in sides:
            source.ravel()[cells] += offset
            sink.ravel()[cells] += conductance
        if seconds is None:
            graph = abs(faces.incidence).T @ abs(faces.incidence)
            _, labels = sparse.csgraph.connected_components(graph, directed=False)
            anchored = (injection > 0.0) | (sink > extraction)
            if not np.isin(labels[self.active.ravel()], labels[anchored.ravel()]).all():
                raise ValueError(
                    "Steady heat needs inflow or fixed temperature in each connected component"
                )
        inverse = 0.0 if seconds is None else 1.0 / dt
        # A dry cell with outflow still has a well-defined exit concentration.
        # Pin isolated, empty rows and park new loads until water returns.
        dry = self.active & (capacity == 0.0)
        retained = np.zeros(self.shape)
        if dry.any():
            outgoing = np.bincount(
                np.where(q >= 0.0, faces.left, faces.right), weights=abs(q), minlength=dry.size
            ).reshape(self.shape)
            parked = dry & (outgoing + sink == 0.0)
            retained[parked] = (start * self._state + dt * source)[parked]
            source = source - retained / dt
            # Identity for the increment only. The true mass balance below
            # still includes the parked inventory on both endpoints.
        else:
            parked = dry
        old = self._state.ravel()
        special = self.bounded or diffusivity.ndim != len(self.shape)
        if special:
            material = (
                diffusivity.ravel()
                if diffusivity.ndim == len(self.shape)
                else diffusivity.reshape(-1, 3, 3)
            )
            weights = self._operator(material)
            coefficient = np.ones_like(old)
        else:
            weights = faces.weights
            coefficient = diffusivity.ravel()
        diagonal = (capacity * inverse + sink + parked).ravel()
        delta, iterations = self.equation.increment(
            old,
            q,
            coefficient,
            source.ravel(),
            (sink + storage).ravel(),
            diagonal,
            self.maximum_iterations,
        )
        state = (old + delta).reshape(self.shape)

        # Independent endpoint audit using one signed flux on every connection.
        l, r = faces.left, faces.right
        a, b = coefficient[l], coefficient[r]
        p = faces.fraction
        k = np.divide(
            a * b, p * b + (1.0 - p) * a, out=np.zeros_like(a), where=(a > 0.0) & (b > 0.0)
        )
        flux = q * state.ravel()[np.where(q >= 0.0, l, r)] + k * (
            weights @ (faces.incidence @ state.ravel())
        )
        if self.bounded and seconds is not None:
            # Conservative predictor/corrector. Subtract precisely the rate
            # added to the other endpoint. Include implicit withdrawals and
            # boundary terms in the correction capacity, not just pore water.
            raw = self.reconstruction.correction(
                state.ravel(), q, self._high, self._low, self.advection != "upwind"
            )
            limited = self.limiter.limit(old, state.ravel(), diagonal, raw)
            flux += limited
            delta -= np.divide(
                faces.incidence.T @ limited, diagonal, out=np.zeros_like(old), where=diagonal > 0.0
            )
            state = (old + delta).reshape(self.shape)
        uptake = capacity * delta.reshape(self.shape) * inverse + storage * self._state
        removed = extraction * state
        uptake += (retained - self._retained) * inverse
        net = uptake + removed - incoming - loading
        boundary_in = boundary_out = 0.0
        for cells, conductance, offset in sides:
            inflow = offset - conductance * state.ravel()[cells]
            net.ravel()[cells] -= inflow
            boundary_in += float(np.maximum(inflow, 0.0).sum())
            boundary_out += float(np.maximum(-inflow, 0.0).sum())
        residual = net + (faces.incidence.T @ flux).reshape(self.shape)
        norm = float(np.linalg.norm(residual.ravel()))
        scale = np.linalg.norm(
            (abs(source) + abs(sink * state) + abs(uptake)).ravel()
        ) + np.linalg.norm(flux)
        error = float(net.sum())
        if not np.isfinite(norm) or max(norm, abs(error)) > 1.0e-10 * max(1.0e-13, scale) * np.sqrt(
            len(old)
        ):
            raise RuntimeError(
                f"Transport endpoint balance failed, residual {norm}, global error {error}"
            )
        return _Trial(
            state,
            end,
            flux,
            float(uptake.sum()),
            float(incoming.sum()),
            float(removed.sum()),
            float(loading.sum()),
            boundary_in,
            boundary_out,
            error,
            norm,
            iterations,
            retained,
            None
            if self.bounded or dry.any()
            else (diagonal, (start + self.solid).ravel() * inverse, q, k, weights),
        )

    def advance_many(self, receipt, *, steps, duration_s, **forcing):
        """Repeat constant forcing on steady water. Roll back the entire batch on failure."""
        from .solvers.resident_transport import repeat

        count = positive_integer(value=steps, name="steps")
        return repeat(self, receipt, count, duration_s, forcing)

    def adjoint(self, objective):
        """Return sensitivities of the most recently accepted implicit step."""
        from .refined_adjoint import scalar_adjoint

        return scalar_adjoint(self, objective)

    def _commit(self, water, seconds, trial, budget, scale):
        self._linearization = trial.linearization
        self._state = np.where((trial.water + self.solid) > 0.0, trial.state, 0.0)
        self._retained = trial.retained
        self._inventory = trial.water
        self._last_head = water.head_end
        self.iterations = trial.iterations
        self.time_s += seconds or 0.0
        self.face_flux = trial.rates * scale
        self.budget = budget
        return budget


class DarcyTransport(_Replay):
    """FP64 solute transport in native (layer, leaf) or (layer, row, column) order.

    Use isotropic dispersion, a physical tensor or dispersivities in m.
    The default mobile convention requires
    hydraulic uptake to match the mobile pore-volume change. Explicitly choose
    storage="equilibrated" to include accepted elastic storage in local mixing.
    """

    def __init__(
        self,
        receipt,
        effective_porosity,
        initial_concentration,
        *,
        time_unit_seconds,
        dispersion_m2_s=0.0,
        storage="mobile",
        **options,
    ):
        super().__init__(
            receipt,
            effective_porosity,
            initial_concentration,
            time_unit_seconds=time_unit_seconds,
            storage=storage,
            **options,
        )
        self.dispersion = _field(dispersion_m2_s, self.shape, "dispersion_m2_s").copy()
        if np.any(self.dispersion < 0.0) or np.any(self._state < 0.0):
            raise ValueError("Initial concentration and dispersion must be nonnegative")

    @property
    def retained_mass(self):
        """Undissolved mass in dry cells, released when mobile water returns."""
        return self._retained.copy()

    @property
    def concentration(self):
        return self._state.copy()

    def advance(
        self,
        receipt,
        *,
        duration_s=None,
        injection_concentration=None,
        package_concentrations=None,
        mass_loading=0.0,
        dispersion_boundaries=None,
    ):
        """Advance one interval and return its integrated mass budget.

        Supply a steady duration in seconds or use the accepted hydraulic dt.
        Direct loading is total solute mass added per cell over the interval.
        """
        seconds = self._duration(receipt, duration_s)
        if seconds is None:
            raise ValueError("Specify duration_s for steady groundwater")
        incoming = self._inflow(
            receipt, package_concentrations, injection_concentration, signed=False
        )
        loading = _field(mass_loading, self.shape, "mass_loading")
        if np.any(loading < 0.0) or np.any(loading[~self.active]):
            raise ValueError("Require nonnegative mass loading in active cells")
        theta = self._theta(receipt)
        k = theta * self.dispersion
        tensor = self._dispersion_tensor(receipt)
        if tensor is not None:
            k = k[..., None, None] * np.eye(3) + theta[..., None, None] * tensor
        trial = self._step(
            receipt,
            seconds,
            incoming,
            loading / seconds,
            k,
            fixed=dispersion_boundaries,
        )
        start = self._inventory
        if start is None:
            start = _stored_volume(receipt, self.porosity * self.domain.area, "start")
        if self.storage == "mf6":
            start = trial.water - seconds * receipt.storage_uptake_rate / self.unit
        initial = float(np.sum(start * self._state + self._retained))
        final = float(np.sum(trial.water * trial.state + trial.retained))
        injected, extracted = trial.injected * seconds, trial.extracted * seconds
        loaded = float(loading.sum())
        entering, leaving = trial.boundary_in * seconds, trial.boundary_out * seconds
        error = final - initial - injected + extracted - loaded - entering + leaving
        scale = max(initial + injected + loaded + entering, final + extracted + leaving)
        if not np.isfinite(error) or abs(error) > 1.0e-12 + 1.0e-9 * scale:
            raise RuntimeError(f"Solute mass balance failed by {error}")
        budget = TransportBudget(
            initial,
            final,
            boundary_in=entering,
            boundary_out=leaving,
            injection=injected,
            extraction=extracted,
            loading=loaded,
            mass_error=error,
            relative_mass_error=error / scale if scale else 0.0,
        )
        return self._commit(receipt, seconds, trial, budget, 1.0)


class LeafHeat(_Replay):
    """Local thermal balance with solid storage and pore-water heat advection."""

    def __init__(self, receipt, properties, initial, *, time_unit_seconds, **options):
        conductivity = options.pop("conductivity_tensor_w_m_k", None)
        super().__init__(
            receipt,
            properties.porosity,
            initial,
            time_unit_seconds=time_unit_seconds,
            storage=options.pop("storage", "equilibrated"),
            **options,
        )
        self.conductivity = tensor_field(conductivity, self.shape)
        self.cw = float(properties.water_capacity)
        solid = _field(properties.solid_capacity, self.shape, "solid_capacity")
        if (
            not np.isfinite(self.cw)
            or self.cw <= 0.0
            or np.any(solid <= 0.0)
            or np.any(self.porosity >= 1.0)
        ):
            raise ValueError("Require positive heat capacities and porosity below one")
        self.solid = (1.0 - self.porosity) * self.domain.volume * solid / self.cw
        dry = _field(properties.dry_conductivity, self.shape, "dry_conductivity")
        wet = _field(properties.saturated_conductivity, self.shape, "saturated_conductivity")
        dispersion = _field(properties.dispersion_m2_s, self.shape, "dispersion_m2_s")
        if np.any(dry <= 0.0) or np.any(wet <= 0.0) or np.any(dispersion < 0.0):
            raise ValueError("Require positive conductivity and nonnegative dispersion")
        self.dry = dry / self.cw
        self.slope = (wet - dry) / (self.cw * self.porosity) + dispersion

    @property
    def last_budget(self):
        return self.budget

    @property
    def temperature(self):
        return self._state.copy()

    def advance(
        self,
        receipt,
        *,
        duration_s=None,
        package_temperatures=None,
        injection_temperature=None,
        power_w=0.0,
        temperature_boundaries=None,
        heat_flux=None,
    ):
        seconds = self._duration(receipt, duration_s)
        incoming = self._inflow(receipt, package_temperatures, injection_temperature, signed=True)
        power = _field(power_w, self.shape, "power_w")
        theta = self._theta(receipt)
        k = self.dry + self.slope * theta
        tensor = self._dispersion_tensor(receipt)
        if tensor is not None or self.conductivity is not None:
            k = k[..., None, None] * np.eye(3)
            if tensor is not None:
                k += theta[..., None, None] * tensor
            if self.conductivity is not None:
                k += self.conductivity / self.cw
        trial = self._step(
            receipt,
            seconds,
            incoming,
            np.where(self.active, power / self.cw, 0.0),
            k,
            fixed=temperature_boundaries,
            flux=heat_flux,
            factor=self.cw,
        )
        scale = (
            abs(trial.uptake)
            + abs(trial.injected)
            + abs(trial.extracted)
            + trial.boundary_in
            + trial.boundary_out
            + abs(trial.applied)
        )
        if abs(trial.error * self.cw) > 1.0e-8 + 1.0e-9 * scale * self.cw:
            raise RuntimeError(f"Heat balance failed by {trial.error * self.cw} W")
        budget = HeatBudget(
            seconds,
            trial.uptake * self.cw,
            trial.injected * self.cw,
            trial.extracted * self.cw,
            (trial.boundary_in - trial.boundary_out) * self.cw,
            trial.applied * self.cw,
            trial.error * self.cw,
            trial.iterations,
            trial.residual * self.cw,
        )
        return self._commit(receipt, seconds, trial, budget, self.cw)
