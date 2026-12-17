# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit reservoirs and LAK3 geometry for the coupled groundwater driver."""

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass(frozen=True)
class SFR2Lake:
    """One aquifer connection. Use zero-based DIS indices and native model units.

    Inflow is volumetric. Precipitation and evaporation are depths per time.
    The initial volume is area times the difference between stage and bottom.
    """

    cell: tuple[int, int, int]
    bottom: float
    stage: float
    area: float
    conductance: float = 0.0
    inflow: float = 0.0
    precipitation: float = 0.0
    evaporation: float = 0.0

    def __post_init__(self):
        rates = [self.conductance, self.inflow, self.precipitation, self.evaporation]
        if (
            not np.isfinite([self.bottom, self.stage, self.area, *rates]).all()
            or self.area <= 0
            or self.stage < self.bottom
            or min(rates) < 0
        ):
            raise ValueError("Invalid lake geometry, stage or forcing")


def insert_lakes(stream, data, lengths, inflows):
    """Insert one storage control volume at its topological position."""
    nodes = stream.order
    real = iter(zip(lengths, inflows, strict=True))
    counts, supply = zip(
        *(next(real) if s > 0 else (1, stream.lakes[-s].inflow) for s in nodes),
        strict=True,
    )
    lake = np.repeat(np.asarray(nodes) < 0, counts)
    result = {k: np.zeros((len(lake), *v.shape[1:]), dtype=v.dtype) for k, v in data.items()}
    for k, v in data.items():
        result[k][~lake] = v
    reach = np.zeros(len(lake), dtype=int)
    reach[~lake] = stream.reach
    stream.reach = reach
    for i, s in enumerate(np.repeat(nodes, counts)):
        if s >= 0:
            continue
        spec = stream.lakes[-s]
        origin = np.ravel_multi_index(spec.cell, stream.mapping.a.shape)
        result["cell"][i] = stream.mapping.well(origin)
        result["method"][i] = -1
        result["length"][i] = spec.area
        result["top"][i] = spec.bottom
        result["depth"][i] = spec.stage - spec.bottom
        result["bed_k"][i] = spec.conductance
        result["lateral"][i] = [
            0.0,
            spec.area * spec.precipitation,
            spec.area * spec.evaporation,
        ]
        result["soil"][i] = [0.0, 1.0, 2.0, 1.0]
    return result, np.asarray(counts), np.asarray(supply, dtype=float)


@dataclass(frozen=True)
class LakeBudget:
    """LAK3 states by lake number and signed exchange by groundwater contact."""

    stage: np.ndarray
    volume: np.ndarray
    area: np.ndarray
    withdrawal: np.ndarray
    cell: np.ndarray
    lake: np.ndarray
    leakage: np.ndarray
    to_soil: np.ndarray


def _bathymetry(model, lake, bottom, area, highest):
    table = model.lake_tables.get(lake)
    if table is None:
        # Hypsometry of the union of the vertical prisms. Count each
        # horizontal footprint exactly once, even in a multi-layer lake.
        z = np.linspace(bottom.min(), highest, 151)
        sizes = np.bincount(np.searchsorted(z, bottom), weights=area, minlength=len(z)).cumsum()
        unique, inv = np.unique(bottom, return_inverse=True)
        spans = np.bincount(inv, weights=area)
        volume = np.array([np.dot(spans, np.maximum(0.0, h - unique)) for h in z])
        table = np.column_stack((z, volume, sizes))
    if (
        table.shape != (151, 3)
        or not np.isfinite(table).all()
        or np.any(np.diff(table[:, 0]) <= 0)
        or np.any(np.diff(table[:, 1]) <= 0)
        or np.any(table[:, 2] < 0)
        or table[0, 1] != 0
    ):
        raise ValueError("LAK3 requires 151 ordered stage, volume and area rows starting at zero volume")
    return table


class LakePackage:
    """Build bounded side and bottom contacts once. Update stresses by period."""

    def __init__(self, model, mapping):
        self.package = package = model.lak
        self.count = n = int(package.nlakes)
        if n <= 0 or not 0 <= abs(package.theta) <= 1:
            raise ValueError("Invalid lake count or THETA")
        if any(package.sill_data.values()):
            raise NotImplementedError("LAK3 sublake coalescence requires sill routing")
        mask = package.lakarr.array
        bed = package.bdlknc.array
        if np.any(mask != mask[0]) or np.any(bed != bed[0]):
            raise NotImplementedError("Changing lake masks or bed leakance between periods")
        if np.any((mask < 0) | (mask > n)) or not np.isfinite(bed).all() or (bed < 0).any():
            raise ValueError("Invalid lake identifier or bed leakance")
        a = mapping.a
        ids = mask[0].ravel()
        if (a.active[ids != 0] != 0).any():
            raise ValueError("Lake cells must be inactive in BAS6")
        masks = ids[mapping.owners]
        if np.any((masks[1:] > 0) & (masks[1:] != masks[:-1])):
            raise ValueError("Lake columns must extend continuously from the surface")
        self.shore = masks[0]
        self.mask = masks
        leak = bed[0].ravel()[mapping.owners].astype(float)
        self.curves = []
        self.nodes = {}
        links = [[] for _ in range(n)]
        plan = mapping.plan
        # Each plan face is a leaf-to-leaf connection, including hanging
        # faces. Its actual length is used once for the horizontal resistance.
        for k, row in enumerate(masks):
            for u, v in ((plan.left, plan.right), (plan.right, plan.left)):
                for f in np.flatnonzero((row[u] > 0) & (row[v] == 0)):
                    left, right = u[f], v[f]
                    owner = mapping.owners[k, right]
                    if a.active[owner] <= 0:
                        continue
                    axis = plan.axis[f]
                    conductivity = (a.kx if axis == 0 else a.ky)[owner]
                    b = leak[k, left]
                    if b <= 0:
                        continue
                    c = plan.span[f] / (1 / b + 0.5 * plan.widths[right, axis] / conductivity)
                    z = a.bottom[owner]
                    links[row[left] - 1].append(
                        (
                            k * plan.n + right,
                            c,
                            z,
                            z + a.dz[owner],
                            1 if a.convertible[owner] else 2,
                        )
                    )
        deepest = (masks > 0).sum(axis=0) - 1
        for lake in range(1, n + 1):
            leaves = np.flatnonzero(self.shore == lake)
            if not len(leaves):
                raise ValueError("Missing lake footprint")
            cells = deepest[leaves]
            owners = mapping.owners[cells, leaves]
            levels = a.bottom[owners]
            upper = (a.bottom + a.dz)[mapping.owners[0, leaves]].max()
            areas = plan.areas[leaves]
            table = _bathymetry(model, lake, levels, areas, upper)
            self.curves.append(table)
            for col, k, area in zip(leaves, cells, areas, strict=True):
                if k + 1 >= len(masks) or leak[k, col] <= 0:
                    continue
                source = mapping.owners[k + 1, col]
                if a.active[source] <= 0 or a.kz[source] <= 0:
                    continue
                r = 1 / leak[k, col] + 0.5 * a.dz[source] / a.kz[source] + a.bed[mapping.owners[k, col]]
                z = a.bottom[source] + a.dz[source]
                links[lake - 1].append(((k + 1) * plan.n + col, area / r, z, z, 0))
            # The control row owns storage only. Its contacts each get a
            # separate row to preserve opposing fluxes for heat and solute.
            first = (
                links[lake - 1][0][0]
                if links[lake - 1]
                else np.flatnonzero(a.active[mapping.owners.ravel()] > 0)[0]
            )
            idx = np.unravel_index(mapping.owners.ravel()[first], a.shape)
            self.nodes[lake] = SFR2Lake(
                idx,
                float(table[0, 0]),
                float(package.stages[lake - 1]),
                float(areas.sum()),
            )
        faces = np.asarray([v for group in links for v in group], float).reshape(-1, 5)
        self.cells = faces[:, 0].astype(int)
        self.faces = faces[:, 1:].copy()
        self.sizes = np.array(list(map(len, links)))
        self.numbers = np.repeat(np.arange(1, n + 1), self.sizes)
        self.flux = None

    def bind(self, stream, offset):
        from .physics import lak

        lake = self.device = lak.Lakes()
        self.rows = np.array([stream.offsets[stream.order.index(-i)] for i in self.nodes])
        lake.number = stream.upload([-s - 1 if s < 0 else -1 for s in stream.order], wp.int32)
        lake.start = stream.upload(np.r_[0, self.sizes.cumsum()], wp.int32)
        lake.cell = stream.upload(self.cells, wp.int32)
        lake.face = stream.upload(self.faces, wp.vec4d)
        lake.curve = stream.upload(np.stack(self.curves), wp.vec3d)
        lake.stage = stream.upload([v.stage for v in self.nodes.values()])
        self.previous = wp.clone(lake.stage)
        lake.forcing = wp.empty(self.count, dtype=wp.vec4d, device=stream.device)
        theta = abs(self.package.theta)
        lake.theta = theta if theta >= 0.5 else 0.0
        lake.smooth = max(0.0, float(self.package.surfdep))
        lake.offset = offset
        lake.ramp = 1.0 if stream.mapping.a.upstream else 2.0
        self.outlets = {s: i for i, s in enumerate(stream.order) if s > 0 and stream.segments[s].iupseg < 0}
        self.update_outlets(stream, stream.segments)
        limits = np.full(len(self.cells), -1.0)
        u = stream.land
        self.soil = np.full(len(self.cells), -1, int)
        self.delayed = False
        if u is not None:
            index = {c: i for i, c in enumerate(u.cells)}
            maximum = u.trial.conductivity.numpy() * u.trial.area.numpy()
            for j in np.flatnonzero(self.faces[:, 3] == 0):
                c = self.cells[j]
                if c in index:
                    i = index[c]
                    self.soil[j] = i
                    limits[j] = maximum[i]
                    u.under[i] = offset + j
                    self.delayed = True
            u.land.lake_row.assign(u.under.astype(np.int32))
        lake.limit = stream.upload(limits)

    def update_outlets(self, stream, records):
        crest = np.zeros(len(stream.order))
        if self.outlets:
            sfr = stream.model.sfr
            if sfr.isfropt in (0, 4, 5):
                for s, i in self.outlets.items():
                    crest[i] = (records if sfr.isfropt == 0 else stream.segments)[s].elevup
            else:
                for row in sfr.reach_data:
                    if row.ireach == 1 and row.iseg in self.outlets:
                        crest[self.outlets[row.iseg]] = row.strtop + 0.5 * row.rchlen * row.slope
        self.device.crest = stream.upload(crest)

    def period(self, p):
        record = self.package.flux_data.get(p)
        if record is not None:
            self.flux = np.array([record[i][:4] for i in range(self.count)], dtype=float)
            if not np.isfinite(self.flux).all() or (self.flux[:, [0, 1, 3]] < 0).any():
                raise ValueError("Invalid LAK precipitation, evaporation or withdrawal")
            for i, r in enumerate(self.flux):
                if r[2] < 0:
                    r[2] *= -r[0] * self.nodes[i + 1].area
        if self.flux is None:
            raise ValueError("Missing initial LAK stresses")
        self.device.forcing.assign(self.flux)

    def route(self, stream, count, args):
        from .physics import lak

        wp.launch(lak.route, count, device=stream.device, inputs=[self.device, *args])

    def read(self, values):
        r = values[self.rows]
        return LakeBudget(
            r[:, 3] + np.array([t[0, 0] for t in self.curves]),
            r[:, 14],
            r[:, 4],
            r[:, 19],
            self.cells.copy(),
            self.numbers.copy(),
            values[self.device.offset :, 2].copy(),
            values[self.device.offset :, 2] - values[self.device.offset :, 10],
        )
