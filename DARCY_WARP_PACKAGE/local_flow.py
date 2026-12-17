# SPDX-License-Identifier: AGPL-3.0-or-later
"""Layered groundwater on locally refined block and quadtree grids."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from .physics.inputs_3d import positive_integer
from .solvers.local_faces import LeafFaces


@dataclass
class LocalFlowResult:
    """Accepted step. All package rates are signed positive into groundwater."""

    head: np.ndarray
    face_flow: np.ndarray
    budget: dict[str, np.ndarray]
    residual: np.ndarray
    iterations: int
    outer_iterations: int
    sfr_results: tuple
    sfr_states: tuple
    water_receipt: object | None = None


def _field(values, shape, name):
    a = np.broadcast_to(np.asarray(values, dtype=float), shape)
    if not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name}")
    return a


def _saturation(h, bottom, dz, convertible):
    """NPF Newton quadratic smoothing at both ends of the saturated interval."""
    eps = 1.0e-6
    t = np.clip((h - bottom) / dz, 0.0, 1.0)
    edge = np.minimum(t, 1.0 - t)
    near = edge < eps
    fraction = np.where(near, edge**2 / (2 * eps), edge - eps / 2) / (1.0 - eps)
    s = np.where(t > 0.5, 1.0 - fraction, fraction)
    ds = np.minimum(1.0, edge / eps) / ((1.0 - eps) * dz)
    return np.where(convertible, s, 1.0), np.where(convertible, ds, 0.0)


class LocalFlowSolver:
    """Layered DISV/XT3D flow with axis-aligned conductivity and full vertical K.

    Arrays have shape (layer, leaf), with layer zero at the top. Specify
    z_interfaces as descending levels or an (nlay+1, ncpl) array. Scalars
    broadcast. Use (nlay, 1) for layer constants. IDOMAIN zero excludes a
    cell and negative entries pass vertical connections through it.
    matrix_layout="auto" selects CSR on CPU and a coalesced ELL/CSR
    layout on CUDA where the padding budget permits. Explicit "csr" or
    "hybrid" permits profiling the same storage scheme on either device.
    """

    def __init__(
        self,
        grid,
        *,
        z_interfaces,
        kx,
        ky=None,
        kz=None,
        fixed=False,
        idomain=1,
        cell_type=0,
        device="cpu",
        matrix_layout="auto",
    ):
        from .solvers.local_linear import LocalLinear
        from .solvers.local_step import LocalStep

        self.grid = grid
        self.device = device
        z = np.asarray(z_interfaces, dtype=float)
        if z.ndim == 1:
            z = z[:, None]
        if z.ndim != 2 or len(z) < 2:
            raise ValueError("Supply at least two layer interfaces")
        z = _field(z, (len(z), grid.n), "interfaces")
        self.shape = (len(z) - 1, grid.n)
        self.bottom = z[1:].flatten()
        dz = z[:-1] - z[1:]
        domain = _field(idomain, self.shape, "IDOMAIN")
        if np.any(domain != np.trunc(domain)):
            raise ValueError("IDOMAIN must be integral")
        self.active = domain > 0
        fixed = _field(fixed, self.shape, "prescribed mask")
        if not np.isin(fixed, [0, 1]).all():
            raise ValueError("Prescribed mask must be binary")
        self.fixed = fixed.astype(bool)
        self.free = (self.active & ~self.fixed).ravel()
        if not self.free.any() or (self.fixed & ~self.active).any():
            raise ValueError("Require free cells and active prescribed cells")
        types = _field(cell_type, self.shape, "cell_type")
        if not np.isin(types, [0, 1]).all():
            raise ValueError("cell_type must be zero (confined) or one (convertible)")
        self.convertible = (types != 0).ravel()
        kx = _field(kx, self.shape, "Kx")
        ky = kx if ky is None else _field(ky, self.shape, "Ky")
        kz = kx if kz is None else _field(kz, self.shape, "Kz")
        if not np.isfinite(dz).all() or np.any(dz < 0):
            raise ValueError("Interfaces must be descending")
        if any(np.any(v[self.active] <= 0) for v in (kx, ky, kz, dz)):
            raise ValueError("Require positive active thickness and K")
        self.dz = np.where(self.active, dz, 1.0).ravel()
        self._idomain = np.sign(domain).astype(np.int8)
        self._thickness = dz
        self._idomain.setflags(write=False)
        self._thickness.setflags(write=False)
        self._record_water_receipts = False
        self._water_mesh = None
        self._token = object()
        self._k = np.stack([a.ravel() for a in (kx, ky, kz)])
        self.faces = LeafFaces(grid, domain, dz, kx, ky, kz)
        self.linear = LocalLinear(
            self.faces, self.free, self.convertible, self.bottom, self.dz, device, matrix_layout
        )
        self.matrix_layout = self.linear.layout
        self._step = LocalStep(self.linear, self.free)
        self._labels = self._components(np.ones(len(self.faces.left), dtype=bool))

    def adjoint(self, result, objective):
        """Differentiate a scalar objective with the supplied native dJ/dhead."""
        from .refined_adjoint import flow_adjoint

        return flow_adjoint(self, result, objective)

    def enable_water_receipts(self, enabled=True):
        """Record accepted subface and package transfers for solute and heat."""
        from .transport_receipts import enable_water_receipts

        enable_water_receipts(model=self, enabled=enabled)

    def accepted_water_receipt(self, result):
        """Return the immutable receipt belonging to this accepted local solve."""
        water = result.water_receipt
        if water is None or water.mesh is not self._water_mesh:
            raise RuntimeError("No recorded water receipt belongs to this model and solve")
        if not np.array_equal(result.head, water.head_end):
            raise ValueError("Head differs from the accepted local solution")
        return water

    def _components(self, wet):
        f = self.faces
        n = self.free.size
        adjacency = sparse.csr_matrix(
            (np.ones(wet.sum()), (f.left[wet], f.right[wet])), shape=(n, n)
        )
        return sparse.csgraph.connected_components(adjacency, directed=False)[1]

    def _check_datum(self, tangent, scale):
        labels = self._labels
        if scale is not None and not np.all(scale > 0):
            labels = self._components(scale > 0)
        if not self._anchored(labels, tangent > 0):
            raise ValueError("Ungrounded local component. Supply a head boundary or active storage")

    def _anchored(self, labels, grounded):
        anchor = self.fixed.ravel() | grounded
        anchored = np.bincount(labels[anchor], minlength=len(labels)) > 0
        return anchored[labels[self.free]].all()

    def _entries(self, records, name, width):
        cells, values = [], []
        for cell, *fields in records:
            if len(fields) != width or not np.isfinite(fields).all():
                raise ValueError(f"Invalid {name} entry")
            index = np.ravel_multi_index(cell, self.shape)
            if not self.free[index]:
                raise ValueError(f"{name} requires a free cell")
            if name not in ("WEL", "RCH") and fields[0] < 0:
                raise ValueError(f"Negative {name} conductance")
            if name == "RIV" and fields[1] < fields[2]:
                raise ValueError("River stage below bottom")
            cells.append(index)
            values.append(fields)
        return np.asarray(cells, dtype=int), *np.asarray(values, dtype=float).reshape(-1, width).T

    def _prepare_streams(self, packages, states, dt):
        if states is None:
            states = (None,) * len(packages)
        streams = []
        for package, previous in zip(packages, states, strict=True):
            if package.storage_weight is not None:
                if previous is None:
                    previous = package.previous or package.initial_state()
                package = replace(package, previous=previous, timestep=dt)
            elif previous is not None:
                raise ValueError("Channel state requires a storage-enabled SFR package")
            mapping = package.network.groundwater_mapping(active=self.active, fixed=self.fixed)
            streams.append((package, mapping))
        return streams

    def _stream_budget(self, streams, tangent, budget):
        routed = tuple(self._step.stream_results(streams, self.shape))
        for (package, cells), result in zip(streams, routed, strict=True):
            budget["SFR"] += result.groundwater_rhs.ravel()
            selected = (cells >= 0) & (package.reach_status != 0)
            np.add.at(tangent, cells[selected], result.tangent[selected])
        return routed

    @staticmethod
    def _accepted_states(streams, routed):
        from .physics.sfr import ChannelState

        states = []
        for (package, _), result in zip(streams, routed):
            state = None
            if package.storage_weight is not None:
                upstream = package.previous.upstream
                if package.timestep is not None:
                    upstream = np.where(package.reach_status == 1, result.upstream, upstream)
                state = ChannelState(upstream, result.outflow, package.network.fingerprint)
            states.append(state)
        return tuple(states)

    def solve(
        self,
        *,
        prescribed=None,
        initial_head=None,
        head_prev=None,
        dt=None,
        ss=0.0,
        sy=0.0,
        source=0.0,
        recharge=0.0,
        wel_entries=(),
        ghb_entries=(),
        riv_entries=(),
        drn_entries=(),
        evt_entries=(),
        rch_entries=(),
        sfr_packages=(),
        sfr_states=None,
        _sfr2=None,
        atol=1.0e-9,
        max_outer=50,
        maxiter=5000,
    ):
        """Solve steady flow or take one backward-Euler step of length dt.

        Pass the last accepted head and channel states to advance time.
        Recharge [L/T] goes to the uppermost active cell of each column.
        Additional rch_entries are (cell, volume rate). Supply evt_entries
        as (cell, maximum volume rate, surface, extinction depth).
        Source and well rates [L³/T] are positive for injection. Use grid.line_entries
        for GHB, RIV and DRN. The tolerance is the free-cell residual
        Euclidean norm in volume per time.
        """
        max_outer = positive_integer(value=max_outer, name="max_outer")
        maxiter = positive_integer(value=maxiter, name="maxiter")
        if not (np.isfinite(atol) and atol > 0):
            raise ValueError("Invalid local solver controls")
        if self.fixed.any() and prescribed is None:
            raise ValueError("Supply prescribed heads")
        if (dt is None) != (head_prev is None) or (
            dt is not None and (not np.isfinite(dt) or dt <= 0)
        ):
            raise ValueError("A transient step requires head_prev and positive dt together")
        free, fixed = self.free, self.fixed.ravel()
        n = free.size
        dz, bottom = self.dz, self.bottom
        ss = _field(ss, self.shape, "specific storage").ravel()
        sy = _field(sy, self.shape, "specific yield").ravel()
        if (ss < 0).any() or (sy < 0).any() or (sy > 1).any():
            raise ValueError("Expected nonnegative specific storage and specific yield in [0, 1]")
        if dt is None and (ss.any() or sy.any()):
            raise ValueError("Storage requires a transient step")
        previous = _field(0.0 if dt is None else head_prev, self.shape, "head_prev").ravel()
        if initial_head is None:
            initial_head = (
                previous.reshape(self.shape)
                if dt is not None
                else (bottom + dz).reshape(self.shape)
            )
        head = _field(initial_head, self.shape, "initial head").flatten()
        head[~self.active.ravel()] = 0.0
        if fixed.any():
            head[fixed] = _field(prescribed, self.shape, "prescribed heads").ravel()[fixed]
        old, ds_old = _saturation(previous, bottom, dz, self.convertible)
        volume = np.tile(self.grid.areas, self.shape[0]) * dz
        capacity = np.where(free, volume / (dt or 1.0), 0.0)
        w, rates = self._entries(wel_entries, "WEL", 1)
        g, gc, stage = self._entries(ghb_entries, "GHB", 2)
        r, rc, river, bed = self._entries(riv_entries, "RIV", 3)
        d, dc, elev = self._entries(drn_entries, "DRN", 2)
        e, max_et, surface, extinction = self._entries(evt_entries, "EVT", 3)
        u, applied = self._entries(rch_entries, "RCH", 1)
        if np.any(extinction <= 0):
            raise ValueError("EVT extinction depth must be positive")
        sfr_packages = tuple(sfr_packages)
        streams = self._prepare_streams(sfr_packages, sfr_states, dt)
        top = self.active.argmax(axis=0) * self.grid.n + np.arange(self.grid.n)
        rch = _field(recharge, (self.grid.n,), "recharge") * self.grid.areas
        source = _field(source, self.shape, "source").flatten()
        if source[~free].any():
            raise ValueError("Volumetric source requires a free cell")
        wells = np.zeros(n)
        recharge_rate = np.zeros(n)
        np.add.at(wells, w, rates)
        recharge_rate[top] = np.where(free[top], rch, 0.0)

        np.add.at(recharge_rate, u, applied)

        # Bind forcing once. Static restraints are sufficient until a dry
        # face splits a component, at which point the device flags a recheck.
        forcing = np.column_stack(
            (
                (source + wells + recharge_rate)[free],
                previous[free],
                (capacity * ss)[free],
                (capacity * sy)[free],
            )
        )
        grounded = ~self.convertible & (ss > 0) & free
        grounded[g[gc > 0]] = True
        self._step.prepare_boundaries(
            (g, gc, stage), (r, rc, river, bed), (d, dc, elev), (e, max_et, surface, extinction)
        )
        self._step.prepare_streams(sfr_packages, streams, _sfr2)
        h, count, outer = self._step.solve(
            self, head, forcing, self._anchored(self._labels, grounded), atol, max_outer, maxiter
        )

        # Independently reconstruct the accepted physical budget in host
        # precision. No candidate transfers its cell arrays for this audit.
        sat, ds = _saturation(h, bottom, dz, self.convertible)
        flow, scale = self.faces.evaluate(h, sat)
        # Stable difference of Ss*V*s*(h-bottom-dz*s/2) between endpoints.
        change = sat - old
        elastic = (
            ss
            * capacity
            * (sat * (h - previous) + change * (previous - bottom - 0.5 * dz * (sat + old)))
        )
        gravity = sy * capacity * change
        tangent = capacity * (ss * (sat + ds * (h - bottom - dz * sat)) + sy * ds)
        budget = {
            "SOURCE": source,
            "WEL": wells,
            "RCH": recharge_rate,
            "STO-SS": -elastic,
            "STO-SY": -gravity,
            "GHB": np.zeros(n),
            "DRN": np.zeros(n),
            "RIV": np.zeros(n),
            "SFR": np.zeros(n),
        }
        ghb_rates = gc * (stage - h[g])
        river_rates = rc * (river - np.maximum(h[r], bed))
        drain_rates = -dc * np.maximum(h[d] - elev, 0.0)
        if len(e):
            budget["EVT"] = np.zeros(n)
            et_rates = -max_et * np.clip(1 + (h[e] - surface) / extinction, 0.0, 1.0)
            np.add.at(budget["EVT"], e, et_rates)
            np.add.at(
                tangent,
                e,
                (max_et / extinction) * ((h[e] > surface - extinction) & (h[e] < surface)),
            )
        np.add.at(budget["GHB"], g, ghb_rates)
        np.add.at(tangent, g, gc)
        np.add.at(budget["RIV"], r, river_rates)
        np.add.at(tangent, r, rc * (h[r] > bed))
        np.add.at(budget["DRN"], d, drain_rates)
        np.add.at(tangent, d, dc * (h[d] > elev))
        # The forward preconditioner adds a local channel slope. The
        # adjoint needs the downstream response as well, so retain the
        # pre-channel diagonal separately.
        base_tangent = tangent.copy() if streams else tangent
        routed = self._stream_budget(streams, tangent, budget)
        if _sfr2 is not None:
            _sfr2.add_budget(tangent, budget["SFR"], h)
        residual = sum(budget.values()) - self.faces.incidence.T @ flow
        budget["CHD"] = np.where(fixed, -residual, 0.0)
        residual[fixed] = 0.0
        norm = np.linalg.norm(residual[free])
        self._check_datum(tangent, scale)
        if not np.isfinite(norm) or norm > atol:
            raise RuntimeError(f"Local flow failed endpoint audit, free-cell residual {norm}")
        result = LocalFlowResult(
            h.reshape(self.shape),
            flow,
            {k: v.reshape(self.shape) for k, v in budget.items()},
            residual.reshape(self.shape),
            count,
            outer,
            routed,
            self._accepted_states(streams, routed),
        )

        result._owner = self._token
        result._tangent = base_tangent
        result._streams = tuple(streams)
        result._previous = capacity * (
            ss * (old + ds_old * (previous - bottom - dz * old)) + sy * ds_old
        )
        if self._record_water_receipts:
            from .local_water import record_water

            entries = {
                "wel": (w, rates),
                "ghb": (g, ghb_rates),
                "riv": (r, river_rates),
                "drn": (d, drain_rates),
            }
            if len(e):
                entries["evt"] = (e, et_rates)
            result.water_receipt = record_water(self, result, previous, dt, entries, streams, _sfr2)
        return result
