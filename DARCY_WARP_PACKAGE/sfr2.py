# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coupled legacy SFR2 driver. The MF6 SFR package uses a different formulation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp

from .physics import sfr2_routing as kernels
from .physics.sfr2_eight_point import eight_point_compartments
from .physics.sfr2_wave_routing import WaveColumn
from .sfr2_input import load_legacy, reach_data, segment_order, steps, table_rate
from .solvers.sfr2_groundwater import Groundwater


@dataclass(frozen=True)
class SFR2Step:
    """One accepted step. Period, step, segment and reach numbers are one-based."""

    period: int
    step: int
    time: float
    dt: float
    head: np.ndarray
    segment: np.ndarray
    reach: np.ndarray
    stage: np.ndarray
    budget: dict[str, np.ndarray]
    iterations: int
    groundwater_residual: float

    @property
    def stream_residual(self):
        b = self.budget
        return b["inflow"] + b["runoff"] + b["precipitation"] - b["evaporation"] - b["loss"] - b["outflow"]

    @property
    def routing_difference(self):
        """SFR2 channel loss minus the independently allocated infiltration rate."""
        return self.budget["loss"] - self.budget["infiltration"]

    @property
    def unsaturated_residual(self):
        b = self.budget
        return b["infiltration"] - b["recharge"] - b["storage_rate"]


class _Routing:
    def __init__(self, model, device):
        self.device = wp.get_device(device)
        levels, parents = segment_order(model.sfr.segment_data[0])
        self.order = [s for level in levels for s in level]
        self.levels = [len(level) for level in levels]
        self.model = model
        self.network = kernels.Network()
        self.connected = wp.zeros(1, dtype=wp.int32, device=device)
        self.r = kernels.Reaches()
        self.r.unsat = int(model.sfr.isfropt >= 2)
        self.r.tolerance = min(float(model.sfr.dleak), 1.0e-10)
        if self.r.tolerance <= 0.0:
            raise ValueError("DLEAK must be positive")
        self.period(0)
        n = len(self.cells)
        offsets = np.r_[0, self.lengths.cumsum()]
        last = dict(zip(self.order, offsets[1:] - 1))
        links = [last[t] for s in self.order for t in parents[s]]
        self.network.bounds = self.upload(np.stack((offsets[:-1], offsets[1:]), axis=1), wp.vec2i)
        self.network.starts = self.upload(
            np.r_[0, np.cumsum([len(parents[s]) for s in self.order])], wp.int32
        )
        self.network.tributaries = self.upload(links, wp.int32)
        self.network.supply = self.upload(self.inflow)
        self.segment = np.repeat(self.order, self.lengths)
        self.reach = np.arange(1, n + 1) - np.repeat(offsets[:-1], self.lengths)
        self.result = wp.zeros((n, len(kernels.FIELDS)), dtype=wp.float64, device=device)
        self.slots = 1
        if self.r.unsat:
            if model.dis.steady.array.any():
                raise NotImplementedError("Unsaturated SFR2 requires transient periods in this driver")
            self.r.trailing = int(model.sfr.nstrail)
            self.r.capacity = self.r.trailing * int(model.sfr.nsfrsets)
            if self.r.trailing < 2 or self.r.capacity <= 2 * self.r.trailing + 1:
                raise ValueError("Insufficient SFR2 trailing waves or wave capacity")
            if np.any(self.values["method"] == 2):
                self.slots = int(model.sfr.isuzn)
            self._init_waves()
        else:
            self.old = kernels.State()
            self.old.loss = wp.zeros(n, dtype=wp.float64, device=device)
            self.old.counts = wp.ones(n, dtype=wp.int32, device=device)
        self.counts = self.old.counts.reshape((n, self.slots))

    def upload(self, values, dtype=wp.float64):
        return wp.array(np.ascontiguousarray(values), dtype=dtype, device=self.device)

    def period(self, p):
        data, self.lengths, self.inflow = reach_data(self.model, self.order, p)
        if (
            p
            and self.r.unsat
            and any(
                not np.array_equal(data[k], self.values[k])
                for k in ("top", "thickness", "section", "width", "soil")
            )
        ):
            raise NotImplementedError("Cannot change the geometry of existing SFR2 wave columns")
        self.values = data
        self.cells = data["cell"]
        self.bottom = data["top"] - data["thickness"]
        types = {
            "cell": wp.int32,
            "method": wp.int32,
            "points": wp.int32,
            "manning": wp.vec2d,
            "section": wp.vec2d,
            "table": wp.vec3d,
            "power": wp.vec4d,
            "lateral": wp.vec3d,
            "soil": wp.vec4d,
        }
        for field, values in data.items():
            if field != "initial_water":
                setattr(self.r, field, self.upload(values, types.get(field, wp.float64)))
        if not self.r.unsat:
            self.r.max_area = self.upload(np.zeros(len(self.cells)))

    def _init_waves(self):
        v = self.values
        n = len(self.cells)
        slots = self.slots
        widths = np.zeros((n, slots))
        widths[:, 0] = v["width"]
        eight = v["method"] == 2
        if eight.any():
            widths[eight] = eight_point_compartments(
                stations=v["section"][eight, :, 0],
                elevations=v["section"][eight, :, 1],
                compartments=slots,
                device=self.device,
            )
        area = widths * v["length"][:, None]
        self.r.max_area = self.upload(area.sum(axis=1))
        shape = (n * slots, self.r.capacity + 3)
        initial = self.model.bas6.strt.array.ravel()[self.cells]
        depth = np.maximum(0.0, self.bottom - initial)
        residual, saturated, exponent, conductivity = v["soil"].T
        water = np.where(depth > 0.0, v["initial_water"] - residual, 0.0)
        waves = np.zeros((*shape, 4))
        waves[:, 1, 0] = np.repeat(residual, slots)
        waves[:, 1, 3] = np.repeat(depth, slots)
        waves[::slots, 1, 0] += water
        waves[::slots, 1, 1] = conductivity * (water / (saturated - residual)) ** exponent
        storage = np.zeros(n * slots)
        storage[::slots] = area[:, 0] * water * depth
        arrivals = wp.empty(shape, dtype=wp.float64, device=self.device)
        intercepts = wp.empty(shape, dtype=wp.int32, device=self.device)

        def state():
            s = kernels.State()
            col = WaveColumn()
            col.waves = self.upload(waves, wp.vec4d)
            col.flags = wp.zeros(shape, dtype=wp.vec2i, device=self.device)
            col.arrivals, col.intercepts = arrivals, intercepts
            s.columns = col
            s.storage = self.upload(storage)
            s.counts = wp.ones(n * slots, dtype=wp.int32, device=self.device)
            s.loss = wp.zeros(n, dtype=wp.float64, device=self.device)
            return s

        self.old, self.candidate = state(), state()
        self.trial = kernels.Trial()
        self.trial.area = self.upload(area.ravel())
        self.trial.conductivity = self.upload(np.repeat(conductivity, slots))
        self.trial.depth = wp.empty(n * slots, dtype=wp.float64, device=self.device)
        self.trial.flux = wp.empty_like(self.trial.depth)
        self.trial.budget = wp.empty(n * slots, dtype=wp.vec4d, device=self.device)

    def disconnected(self, head):
        if self.device.is_cpu:
            return np.all(head.numpy()[self.cells] < self.bottom)
        self.connected.zero_()
        wp.launch(
            kernels.check_connection,
            len(self.cells),
            device=self.device,
            inputs=[self.r, head, self.connected],
        )
        return self.connected.numpy()[0] == 0

    def route(self, head, dt, refresh):
        n = len(self.cells)
        if refresh:
            offset = 0
            for size in self.levels:
                wp.launch(
                    kernels.route_segments,
                    size,
                    device=self.device,
                    inputs=[self.r, self.network, offset, head, self.counts, self.old.loss, dt, self.result],
                )
                offset += size
        if self.r.unsat:
            wp.launch(
                kernels.infiltrate,
                n,
                device=self.device,
                inputs=[self.r, self.old, self.trial, head, self.slots, self.result],
            )
            wp.launch(
                kernels.advance,
                n * self.slots,
                device=self.device,
                inputs=[self.r, self.old, self.candidate, self.trial, self.slots, dt],
            )
            wp.launch(
                kernels.combine,
                n,
                device=self.device,
                inputs=[self.r, self.candidate, self.trial, self.slots, self.result],
            )

    def accept(self):
        values = self.result.numpy().copy()
        if not np.isfinite(values).all() or np.any(values[:, 0] < 0.0):
            raise RuntimeError("SFR2 rating solve or wave capacity failed")
        if self.r.unsat:
            self.old, self.candidate = self.candidate, self.old
            self.counts = self.old.counts.reshape((len(self.cells), self.slots))
        return dict(zip(kernels.FIELDS, values.T))


def _boundary(model, period):
    shape = model.bas6.ibound.array.shape
    rates = np.zeros((np.prod(shape), 3))
    for name in ("GHB", "WEL"):
        package = model.get_package(name)
        if package is None:
            continue
        rows = package.stress_period_data[period]
        if rows is None or not len(rows):
            continue
        cells = np.ravel_multi_index((rows.k, rows.i, rows.j), shape)
        if name == "GHB":
            np.add.at(rates[:, 0], cells, rows.cond.astype(float) * rows.bhead)
            np.add.at(rates[:, 1], cells, rows.cond)
        else:
            np.add.at(rates[:, 0], cells, np.maximum(rows.flux, 0.0))
            np.add.at(rates[:, 2], cells, np.minimum(rows.flux, 0.0))
    return rates


def run_sfr2(namefile: str | Path, *, device="cpu", atol=1.0e-8, maxiter=80):
    """Yield coupled SFR2 steps for a MODFLOW-2005 or NWT name file.

    Inputs use the native DIS units. Stream loss and recharge are positive
    toward groundwater, storage rate is positive for accumulation. See
    docs/SFR2.md for supported packages and the absolute L2 cell-flow tolerance.
    """
    if not 0.0 < atol < np.inf or maxiter < 1:
        raise ValueError("Require positive tolerance and iteration limit")
    model, smoothing, ramp, well_tables, stream_tables = load_legacy(namefile)
    stream = _Routing(model, device)
    grid = Groundwater(model, stream.cells, stream.bottom, smoothing, ramp, device)
    shape = model.bas6.strt.array.shape
    wells = [(np.ravel_multi_index(idx, shape), data) for idx, data in well_tables]
    inflows = [(stream.order.index(seg), data) for seg, data in stream_tables.items()]
    for p, k, end, dt in steps(model.dis):
        if k == 0:
            if p and p in model.sfr.segment_data:
                stream.period(p)
                grid.gather = (*grid.gather[:2], stream.upload(stream.bottom))
            base = _boundary(model, p)
        boundary = base.copy()
        for cell, data in wells:
            rate = table_rate(data, end, dt)
            boundary[cell, 2 if rate < 0.0 else 0] += rate
        grid.forcing.assign(boundary)
        supply = stream.inflow.copy()
        for index, data in inflows:
            supply[index] = table_rate(data, end, dt, stream=True)
        if np.any(supply < 0.0):
            raise ValueError("Negative SFR2 inflow")
        stream.network.supply.assign(supply)
        wp.copy(grid.previous, grid.head)
        invdt = 0.0 if model.dis.steady.array[p] else 1.0 / float(dt)
        disconnected = False
        for iteration in range(1, maxiter + 1):
            # A disconnected stream depends on the water table only through the waves.
            below = stream.disconnected(grid.head)
            stream.route(grid.head, float(dt), not (below and disconnected))
            disconnected = below
            norm = grid.residual(stream.result, invdt)
            if norm <= atol:
                break
            if not np.isfinite(norm):
                raise RuntimeError(f"Nonfinite SFR2 residual at period {p + 1}, step {k + 1}")
            grid.correct(norm)
        else:
            raise RuntimeError(f"SFR2 period {p + 1}, step {k + 1} did not converge, residual {norm:g}")
        budget = stream.accept()
        head = grid.head.numpy().copy().reshape(shape)
        if not grid.grid.upstream and np.any(
            (model.bas6.ibound.array > 0) & (head <= model.dis.botm.array[:1])
        ):
            raise RuntimeError("SFR2 LPF cell drying requires a wetting/drying solve")
        yield SFR2Step(
            p + 1,
            k + 1,
            float(end),
            float(dt),
            head,
            stream.segment.copy(),
            stream.reach.copy(),
            stream.values["top"] + budget["depth"],
            budget,
            iteration,
            float(norm),
        )
