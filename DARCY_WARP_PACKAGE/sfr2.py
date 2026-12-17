# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coupled legacy SFR2 driver. The MF6 SFR package uses a different formulation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp

from .physics import sfr2_routing as kernels
from .physics.sfr2_eight_point import eight_point_compartments
from .sfr2_boundaries import chd, stresses
from .sfr2_grid import Aquifer, Mapping
from .sfr2_input import load_legacy, reach_data, segment_order, steps, table_rate
from .sfr2_lakes import LakeBudget, LakePackage
from .solvers.sfr2_groundwater import Groundwater
from .uzf import UnsaturatedZone, UZFBudget, wave_states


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
    cell: np.ndarray
    length: np.ndarray
    water_receipt: object | None = None
    uzf: UZFBudget | None = None
    lake: LakeBudget | None = None

    @property
    def stream_residual(self):
        b = self.budget
        return (
            b["mean_inflow"]
            + b["runoff"]
            + b["precipitation"]
            - b["evaporation"]
            - b["loss"]
            - b["mean_outflow"]
            - b["channel_storage_rate"]
            - b["startup_reset_rate"]
        )

    @property
    def routing_difference(self):
        """SFR2 channel loss minus the independently allocated infiltration rate."""
        return self.budget["loss"] - self.budget["infiltration"]

    @property
    def unsaturated_residual(self):
        b = self.budget
        return b["infiltration"] - b["recharge"] - b["storage_rate"]


class _Routing:
    def __init__(self, model, device, mapping, lakes):
        self.mapping = mapping
        self.device = wp.get_device(device)
        self.lak = None
        self.lake = None
        if model.get_package("LAK") is not None:
            if lakes:
                raise ValueError("Specify either a LAK package or explicit lakes")
            self.lak = LakePackage(model, mapping)
            lakes = self.lak.nodes
        self.lakes = lakes or {}
        sfr = model.get_package("SFR")
        segments = sfr.segment_data[0] if sfr is not None else ()
        levels, parents, self.controls = segment_order(segments, self.lakes)
        self.order = [s for level in levels for s in level]
        # Sorted negative lake IDs precede stream segments in each DAG level.
        self.levels = [(sum(s < 0 for s in level), sum(s > 0 for s in level)) for level in levels]
        self.model = model
        self.network = kernels.Network()
        self.connected = wp.zeros(1, dtype=wp.int32, device=device)
        self.r = kernels.Reaches()
        self.r.unsat = int(sfr is not None and sfr.isfropt >= 2)
        self.r.tolerance = min(float(sfr.dleak), 1.0e-10) if sfr is not None else 1.0e-10
        if self.r.tolerance <= 0.0:
            raise ValueError("DLEAK must be positive")
        self.segments = {int(x.nseg): x for x in segments}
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
        self.segment = np.repeat(np.array(self.order, dtype=int), self.lengths)
        self.offsets = offsets
        positions = {s: i for i, s in enumerate(self.order)}
        targets = [positions[j] for s in self.order for j in self.controls[s]]
        self.network.split_start = self.upload(
            np.r_[0, np.cumsum([len(self.controls[s]) for s in self.order])], wp.int32
        )
        self.network.split_target = self.upload(targets, wp.int32)
        self.network.given = wp.zeros(len(self.order), dtype=wp.float64, device=device)
        self.network.volume = self.upload(self.values["depth"] * self.values["length"] if self.lakes else [])
        self.previous_volume = wp.clone(self.network.volume) if self.lakes else None
        uzf = model.get_package("UZF")
        self.land = UnsaturatedZone(self, uzf) if uzf is not None else None
        self.uzf = None
        self.extra = self.land.cells if self.land is not None else np.empty(0, dtype=int)
        if self.lak is not None:
            self.lak.bind(self, n + len(self.extra))
            self.extra = np.r_[self.extra, self.lak.cells]
        self.result = wp.zeros((n + len(self.extra), len(kernels.FIELDS)), dtype=wp.float64, device=device)
        self.transient = bool(sfr is not None and sfr.irtflg)
        self.previous_split = wp.zeros_like(self.network.given) if targets and self.transient else None
        self.network.channel = wp.zeros(n if self.transient else 0, dtype=wp.vec4d, device=device)
        if self.transient:
            self.previous_channel = wp.zeros_like(self.network.channel)
            self.network.weight = float(model.sfr.weight)
            self.network.flow_tolerance = float(model.sfr.flwtol)
            if (
                not 0.5 <= self.network.weight <= 1.0
                or model.sfr.numtim < 1
                or not self.network.flow_tolerance > 0
            ):
                raise ValueError("Invalid NUMTIM, WEIGHT or FLWTOL")
            if np.any(self.values["method"] == 0):
                raise ValueError("Kinematic routing needs a discharge rating, ICALC 1 to 4")
        self.slots = 1
        if self.r.unsat:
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
        from .sfr2_lakes import insert_lakes

        real = [s for s in self.order if s > 0]
        if real:
            data, lengths, inflow = reach_data(self.model, real, p)
            data, lengths = self.mapping.split(data, lengths, real)
            self.reach = self.mapping.reach
        else:
            lengths = self.reach = np.empty(0, dtype=int)
            inflow = np.empty(0)
            data = {name: np.empty(0) for name in ("length", "top", "thickness", "depth", "bed_k", "width")}
            data.update(
                cell=lengths,
                method=lengths,
                soil=np.empty((0, 4)),
                lateral=np.empty((0, 3)),
            )
        if self.lakes:
            data, lengths, inflow = insert_lakes(self, data, lengths, inflow)
        self.lengths, self.inflow = lengths, inflow
        records = {x.nseg: x for x in self.model.sfr.segment_data[p]} if real else {}
        self.priorities = np.array(
            [int(records[s].iprior) if s > 0 and records[s].iupseg else 1 for s in self.order]
        )
        if p and self.lak is not None and self.lak.outlets:
            self.lak.update_outlets(self, records)
        self.network.priority = self.upload(self.priorities, wp.int32)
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
        initial = self.mapping.a.initial[self.mapping.owners.ravel()[self.cells]]
        depth = np.maximum(0.0, self.bottom - initial)
        residual, saturated, exponent, conductivity = v["soil"].T
        water = np.where(depth > 0.0, v["initial_water"] - residual, 0.0)
        if self.model.dis.steady.array[0]:
            water.fill(0.0)
        waves = np.zeros((*shape, 4))
        waves[:, 1, 0] = np.repeat(residual, slots)
        waves[:, 1, 3] = np.repeat(depth, slots)
        waves[::slots, 1, 0] += water
        waves[::slots, 1, 1] = conductivity * (water / (saturated - residual)) ** exponent
        storage = np.zeros(n * slots)
        storage[::slots] = area[:, 0] * water * depth
        self.old, self.candidate = wave_states(self, waves, storage)
        self.trial = kernels.Trial()
        self.trial.area = self.upload(area.ravel())
        self.trial.conductivity = self.upload(np.repeat(conductivity, slots))
        self.trial.depth = wp.empty(n * slots, dtype=wp.float64, device=self.device)
        self.trial.flux = wp.empty_like(self.trial.depth)
        self.trial.budget = wp.empty(n * slots, dtype=wp.vec4d, device=self.device)

    @property
    def exchange_cells(self):
        return np.concatenate((self.cells, self.extra)) if self.extra.size else self.cells

    @property
    def exchange_bottom(self):
        return np.r_[self.bottom, np.full(self.extra.size, -np.inf)] if self.extra.size else self.bottom

    def disconnected(self, head):
        if self.extra.size or self.lak is not None:
            return False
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
        if self.land is not None:
            self.land.route(self, head)
        if refresh:
            self.network.steady = int(self.steady)
            if self.lak is not None:
                wp.copy(self.lak.device.stage, self.lak.previous)
            elif self.lakes:
                wp.copy(self.network.volume, self.previous_volume)
            if self.transient:
                wp.copy(self.network.channel, self.previous_channel)
                if self.previous_split is not None:
                    wp.copy(self.network.given, self.previous_split)
                self.network.substeps = 0 if self.steady else int(self.model.sfr.numtim)
            count = max(1, self.network.substeps)
            router = kernels.route_transient if self.network.substeps else kernels.route_segments
            for substep in range(count):
                if substep and self.reset_start:
                    # SFR7 sets Qa=Qb=0 when TOTIM==DELT, including every
                    # substep of the first groundwater interval.
                    self.network.channel.zero_()
                offset = 0
                for lakes, size in self.levels:
                    if lakes:
                        args = [
                            self.r,
                            self.network,
                            offset,
                            substep,
                            head,
                            dt / count,
                            self.result,
                        ]
                        if self.lak is not None:
                            self.lak.route(self, lakes, args)
                        else:
                            wp.launch(
                                kernels.route_lakes,
                                lakes,
                                device=self.device,
                                inputs=args,
                            )
                        offset += lakes
                    if size:
                        wp.launch(
                            router,
                            size,
                            device=self.device,
                            inputs=[
                                self.r,
                                self.network,
                                offset,
                                substep,
                                head,
                                self.counts,
                                self.old.loss,
                                dt / count,
                                self.result,
                            ],
                        )
                        offset += size
            if self.lak is not None and self.lak.delayed:
                self.land.route(self, head, under=True)
            if self.transient and self.steady:
                wp.launch(
                    kernels.initialise_channel,
                    n,
                    device=self.device,
                    inputs=[self.r, self.network, self.result],
                )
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
                inputs=[
                    self.r,
                    self.old,
                    self.candidate,
                    self.trial,
                    self.slots,
                    dt,
                    int(self.steady),
                ],
            )
            wp.launch(
                kernels.combine,
                n,
                device=self.device,
                inputs=[self.r, self.candidate, self.trial, self.slots, self.result],
            )

    def bind(self, reduced):
        cells = self.exchange_cells
        if np.any(reduced[cells] < 0):
            raise ValueError("Require free SFR2 host cells")
        keys, counts = np.unique(cells, return_counts=True)
        slots = np.full(len(reduced), -1, dtype=int)
        slots[keys] = np.arange(len(keys))
        self.gather = (
            self.upload(np.r_[0, counts.cumsum()], wp.int32),
            self.upload(np.argsort(cells, kind="stable"), wp.int32),
            self.upload(cells, wp.int32),
            self.upload(self.exchange_bottom),
        )
        return self.upload(slots, wp.int32), wp.empty(len(keys), dtype=wp.vec4d, device=self.device)

    def assemble(self, head, streams, flags):
        self.route(head, self.dt, True)
        wp.launch(
            kernels.local_exchange,
            streams.size,
            device=self.device,
            inputs=[*self.gather, head, self.result, streams, flags],
        )

    def add_budget(self, tangent, source, head):
        self.disconnected_cells = head[self.cells] < self.bottom
        self.endpoint = self.read()
        cells = self.exchange_cells
        np.add.at(source, cells, self.exchange[:, 10])
        np.add.at(
            tangent,
            cells,
            np.where(
                (head[cells] >= self.exchange_bottom) & (self.exchange[:, 1] > 0),
                self.exchange[:, 6],
                0.0,
            ),
        )

    def connections(self, b):
        first = dict(zip(self.order, self.offsets[:-1], strict=True))
        for pos, s in enumerate(self.order):
            start, end = self.offsets[pos : pos + 2]
            for i in range(start, end - 1):
                yield i, i + 1, b["mean_outflow"][i]
            remaining = b["mean_outflow"][end - 1]
            for target in self.controls[s]:
                take = b["diversion"][first[target]]
                yield end - 1, first[target], take
                remaining -= take
            if s > 0:
                yield end - 1, first.get(self.segments[s].outseg), max(0.0, remaining)

    def transfers(self):
        from .sfr2_transfers import transfers

        return transfers(self)

    def read(self):
        self.exchange = self.result.numpy().copy()
        if self.land is not None:
            self.uzf = self.land.read(self.exchange)
        if self.lak is not None:
            self.lake = self.lak.read(self.exchange)
        values = self.exchange[: len(self.cells)]
        if not np.isfinite(self.exchange).all() or np.any(values[:, 0] < 0.0):
            raise RuntimeError("SFR2 rating solve or wave capacity failed")
        b = dict(zip(kernels.FIELDS, values.T, strict=True))
        b["startup_reset_rate"] = np.zeros(len(values))
        if self.reset_start:
            channel = self.segment > 0
            actual = b["channel_storage"][channel] / self.dt
            b["startup_reset_rate"][channel] = b["channel_storage_rate"][channel] - actual
            b["channel_storage_rate"][channel] = actual
        return b

    def accept(self):
        budget = self.endpoint if hasattr(self, "endpoint") else self.read()
        if self.land is not None:
            self.land.accept()
        if self.r.unsat:
            self.old, self.candidate = self.candidate, self.old
            self.counts = self.old.counts.reshape((len(self.cells), self.slots))
        if self.lak is not None:
            self.lak.previous, self.lak.device.stage = (
                self.lak.device.stage,
                self.lak.previous,
            )
            budget["recharge"][self.lak.rows] = budget["loss"][self.lak.rows]
        elif self.lakes:
            self.previous_volume, self.network.volume = (
                self.network.volume,
                self.previous_volume,
            )
        if self.transient:
            self.previous_channel, self.network.channel = (
                self.network.channel,
                self.previous_channel,
            )
            if self.previous_split is not None:
                self.previous_split, self.network.given = (
                    self.network.given,
                    self.previous_split,
                )
        return budget


def run_sfr2(
    namefile: str | Path,
    *,
    device="cpu",
    atol=1.0e-8,
    maxiter=80,
    grid=None,
    reach_lines=None,
    well_points=None,
    groundwater="legacy",
    lakes=None,
    record_water=False,
    routing_start="conservative",
    uzf_runoff="continuous",
):
    """Yield coupled SFR2 steps for a MODFLOW-2005 or NWT name file.

    Use groundwater="local" for the shared 3D flow solver. Passing a nested
    grid selects it automatically. Reach lines use one-based (segment, reach)
    keys. Well points use zero-based (layer, row, column) keys. Local solves
    always return a water receipt. Use record_water=True to retain the same
    ledger for native LPF and UPW. The optional lakes mapping uses positive
    lake numbers and SFR2Lake values. Use routing_start="usgs" to reproduce
    repeated empty starts in the first interval of a subcycled SFR7 run.

    UZF and LAK can also run on their own. Set uzf_runoff="mf2005" to
    reproduce the 1.12 executable's one-step excess precipitation on a
    multi-step stress period. By default FINF is applied throughout.

    Inputs use the native DIS units. Stream loss and recharge are positive
    toward groundwater, storage rate is positive for accumulation. See
    docs/SFR2.md for supported packages and the absolute L2 cell-flow tolerance.
    """
    if not 0.0 < atol < np.inf or maxiter < 1:
        raise ValueError("Require positive tolerance and iteration limit")
    if routing_start not in ("conservative", "usgs"):
        raise ValueError("Choose conservative or usgs routing_start")
    if uzf_runoff not in ("continuous", "mf2005"):
        raise ValueError("Choose continuous or mf2005 uzf_runoff")
    model, smoothing, ramp, well_tables, stream_tables = load_legacy(namefile)
    aquifer = Aquifer(model)
    if groundwater not in ("legacy", "local"):
        raise ValueError("Choose legacy or local groundwater")
    mapping = Mapping(model, aquifer, grid, reach_lines, well_points)
    stream = _Routing(model, device, mapping, lakes)
    local = grid is not None or groundwater == "local"
    if local:
        solver = mapping.local_solver(device)
        solver.enable_water_receipts()
        ss = aquifer.ss[mapping.owners]
        sy = aquifer.sy[mapping.owners]
        head = aquifer.initial[mapping.owners]
    else:
        solver = Groundwater(
            aquifer,
            stream.exchange_cells,
            stream.exchange_bottom,
            smoothing,
            ramp,
            device,
            record_water,
        )
    inflows = [(stream.order.index(seg), data) for seg, data in stream_tables.items()]
    for p, k, end, dt in steps(model.dis):
        if k == 0 and p and stream.segments and p in model.sfr.segment_data:
            stream.period(p)
            if not local:
                solver.gather = (
                    *solver.gather[:2],
                    stream.upload(stream.exchange_bottom),
                )
        if k == 0 and stream.lak is not None:
            stream.lak.period(p)
        if k == 0 and stream.land is not None:
            stream.land.period(p, stream)
        if stream.land is not None:
            stream.land.land.clip_excess = int(uzf_runoff == "mf2005" and k > 0)
        stream.dt = float(dt)
        stream.steady = bool(model.dis.steady.array[p])
        stream.reset_start = (
            routing_start == "usgs"
            and p == k == 0
            and stream.transient
            and not stream.steady
            and model.sfr.numtim > 1
        )
        if k == 0 or well_tables:
            entries = stresses(model, mapping, p, well_tables, end, dt, None if local else solver.dry)
            if not local:
                solver.boundaries(entries, mapping.shape)
        supply = stream.inflow.copy()
        for index, data in inflows:
            supply[index] = table_rate(data, end, dt, stream=True)
        if np.any(supply < 0.0) or np.any((stream.priorities == -2) & (supply > 1.0)):
            raise ValueError("Invalid inflow or diversion fraction")
        if stream.order:
            stream.network.supply.assign(supply)
            if stream.land is not None and stream.land.base is not None:
                wp.copy(stream.land.base, stream.network.supply)
        water = None
        if aquifer.has_chd:
            fixed, values = chd(model, p, end, mapping)
        if local:
            prescribed = head.copy()
            if aquifer.has_chd:
                prescribed.ravel()[fixed] = values
            storage = (
                {}
                if stream.steady
                else {
                    "dt": stream.dt,
                    "head_prev": head,
                    "ss": ss,
                    "sy": sy,
                }
            )
            result = solver.solve(
                prescribed=prescribed,
                initial_head=head,
                _sfr2=stream,
                atol=atol,
                max_outer=maxiter,
                **entries,
                **storage,
            )
            head = result.head
            norm = np.linalg.norm(result.residual)
            iteration = result.outer_iterations
            water = result.water_receipt
        else:
            wp.copy(solver.previous, solver.head)
            if aquifer.has_chd:
                h = solver.head.numpy().copy()
                h[fixed] = values
                solver.head.assign(h)
            invdt = 0.0 if model.dis.steady.array[p] else 1.0 / float(dt)
            disconnected = False
            for iteration in range(1, maxiter + 1):
                # A disconnected stream depends on the water table only through the waves.
                if solver.update_wet(iteration, stream, k == 0 and iteration == 1):
                    disconnected = False
                    if entries["rch_entries"] or entries["evt_entries"]:
                        entries = stresses(model, mapping, p, well_tables, end, dt, solver.dry)
                        solver.boundaries(entries, mapping.shape)
                below = stream.disconnected(solver.head)
                stream.route(solver.head, float(dt), not (below and disconnected))
                disconnected = below
                norm = solver.residual(stream.result, invdt)
                if norm <= atol:
                    break
                if not np.isfinite(norm):
                    raise RuntimeError(f"Nonfinite SFR2 residual at period {p + 1}, step {k + 1}")
                solver.correct(norm)
            else:
                raise RuntimeError(f"SFR2 period {p + 1}, step {k + 1} did not converge, residual {norm:g}")
            head = solver.head.numpy().copy().reshape(aquifer.shape)
            if record_water:
                water = solver.receipt.read(solver, stream, entries, head)
            head.ravel()[solver.dry] = float(aquifer.prop.hdry)
            head.ravel()[aquifer.active == 0] = float(model.bas6.hnoflo)
        budget = stream.accept()
        if stream.lak is not None and not local:
            mask = stream.lak.mask.ravel()
            wet = mask > 0
            head.ravel()[wet] = stream.lake.stage[mask[wet] - 1]
        yield SFR2Step(
            p + 1,
            k + 1,
            float(end),
            float(dt),
            head.copy() if local else head,
            stream.segment.copy(),
            stream.reach.copy(),
            stream.values["top"] + budget["depth"],
            budget,
            iteration,
            float(norm),
            stream.cells.copy(),
            stream.values["length"].copy(),
            water,
            stream.uzf,
            stream.lake,
        )
